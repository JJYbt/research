import os
import argparse
import json
import re
from multiprocessing import Pool, cpu_count
from collections import Counter
from collections import defaultdict

from pycocotools.coco import COCO
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer


def _normalize_caption_whitespace(annotations):
    """Keep Java caption-evaluation line protocols intact."""
    normalized = []
    for annotation in annotations:
        item = dict(annotation)
        item["caption"] = " ".join(str(item.get("caption", "")).split())
        normalized.append(item)
    return normalized


def _load_caption_coco(annotation_file):
    """Load caption annotations across pycocotools versions.

    Some caption JSON files omit per-annotation ``category_id`` even though
    caption evaluation does not use categories. Newer pycocotools versions
    still require the field while building the index, so add it in memory.
    """
    dataset = load_json(annotation_file)
    default_category_id = 0
    categories = dataset.get("categories") or []
    if categories:
        default_category_id = categories[0].get("id", default_category_id)
    for annotation in dataset.get("annotations", []):
        annotation.setdefault("category_id", default_category_id)

    coco = COCO()
    coco.dataset = dataset
    coco.createIndex()
    return coco


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--annotation-file', type=str, default='./playground/Instructions_slim/VizWiz/val_new.json')
    parser.add_argument('--result-file', type=str, default='./results/CoIN_slim_new/VizWiz/Zero_shot/merge.jsonl')
    parser.add_argument('--output-dir', type=str)
    return parser.parse_args()

def create_coco_type(annotation_file, result_file, output_dir):
    results = [json.loads(line) for line in open(result_file)]

    pred_list = []
    total = len(results)
    right = 0
    coco_results = []
    image_id = 1
    for result in results:
        pred = result['text']

        coco_results.append({
            "image_id": int(image_id),
            "caption": pred
        })
        image_id += 1
    output_file = 'pred_coco_type.json'
    output_path = os.path.join(output_dir, output_file)
    with open(output_path, 'w') as f_out:
        json.dump(coco_results, f_out, indent=4)
    return output_path, total

def load_json(file_path):
    """Load a JSON file."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def merge_captions(pred_file, val_file, output_file):

    pred_data = load_json(pred_file)
    val_data = load_json(val_file)


    val_dict = defaultdict(list)
    for item in val_data['annotations']:
        val_dict[item['image_id']].append(item['caption'])


    merged_data = []
    for pred_item in pred_data:
        image_id = pred_item['image_id']
        pred_caption = pred_item['caption']


        gt_captions = val_dict.get(image_id, [])


        merged_data.append({
            "pred": pred_caption,
            "ground_truth": gt_captions
        })


    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, indent=4, ensure_ascii=False)

def eval_single(output_file, annotation_file, total, args):
    coco = _load_caption_coco(annotation_file)
    coco_res = coco.loadRes(output_file)  # Prediction JSON file

    metrics_to_print = ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr"]
    image_ids = coco_res.getImgIds()
    gts = {
        image_id: _normalize_caption_whitespace(coco.imgToAnns[image_id])
        for image_id in image_ids
    }
    res = {
        image_id: _normalize_caption_whitespace(coco_res.imgToAnns[image_id])
        for image_id in image_ids
    }
    tokenizer = PTBTokenizer()
    gts = tokenizer.tokenize(gts)
    res = tokenizer.tokenize(res)

    scorers = [
        (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
        (Meteor(), "METEOR"),
        (Rouge(), "ROUGE_L"),
        (Cider(), "CIDEr"),
    ]
    metrics = {}
    for scorer, names in scorers:
        metric_label = ", ".join(names) if isinstance(names, list) else names
        print(f"[caption-eval] Computing {metric_label}...", flush=True)
        try:
            score, _ = scorer.compute_score(gts, res)
        except Exception as exc:
            raise RuntimeError(
                f"Caption metric {metric_label} failed: {type(exc).__name__}: {exc}"
            ) from exc
        if isinstance(names, list):
            metrics.update(dict(zip(names, score)))
        else:
            metrics[names] = score

    results = []
    for metric in metrics_to_print:
        score_percentage = metrics[metric] * 100.
        print(f"{metric}: {score_percentage:.2f}")
        results.append(score_percentage)
        

    print('Samples: {}\nAverage: {:.2f}%\n'.format(total, sum(results) / len(results)))

    if args.output_dir is not None:
        output_file = os.path.join(args.output_dir, 'Result.text')
        with open(output_file, 'w') as f:
            f.write('Samples: {}\nBleu_1: {:.2f}\nBleu_2: {:.2f}\nBleu_3: {:.2f}\nBleu_4: {:.2f}\nMETEOR: {:.2f}\nROUGE_L: {:.2f}\nCIDEr: {:.2f}\nAverage: {:.2f}\n'.format(
                total, results[0], results[1], results[2], results[3], results[4], results[5], results[6], sum(results) / len(results)))
    

def process_batch(api_key, batch):
    """
    Score one batch and return per-sample scores from the LLM judge API.
    """

    client = OpenAI(api_key=api_key, base_url="https://platform.llmprovider.ai/v1")

    message = (
        "Below are the model's predictions and the ground truth answers for a task. "
        "For each case, provide a semantic similarity score between 0 and 10 in the format 'Score: X', "
        "where X is your score. Always use the format 'Score:' and do not explain anything."
        "\n\nResults:\n" +
        "\n".join([f"{i+1}. Pred: {item['pred']}, Ground Truth: {item['ground_truth']}" for i, item in enumerate(batch)])
    )

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "system", "content": "You are an AI assistant evaluating a model's prediction quality"}, {"role": "user", "content": message}],
        stream=False
    )

    evaluation_text = response.choices[0].message.content


    scores = []
    for line in evaluation_text.splitlines():
        score = float(line.split(":")[1].strip())
        scores.append(score)
    return scores

def deepseek_chat_final(api_key, path, batch_size=10):
    """
    Multi-process LLM judge scoring; returns aggregate accuracy-style stats.
    """

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)


    batches = [data[i:i + batch_size] for i in range(0, len(data), batch_size)]
    num_batches = len(batches)

    print(f"Total data: {len(data)}, Total batches: {num_batches}, Batch size: {batch_size}")


    total_score = 0
    total_samples = 0
    with Pool(cpu_count()) as pool:
        results = pool.starmap(
            process_batch, [(api_key, batch) for batch in batches]
        )


        for batch_scores in results:
            total_score += sum(batch_scores)
            total_samples += len(batch_scores)


    overall_average_score = total_score / total_samples if total_samples > 0 else 0
    return overall_average_score
    



if __name__ == "__main__":
    args = get_args()

    if args.result_file is not None:
        output_file, total = create_coco_type(args.annotation_file, args.result_file, args.output_dir)
        ans_gt_file = os.path.join(args.output_dir, 'ans_gt.json')
        merge_captions(output_file, args.annotation_file, ans_gt_file)
        eval_single(output_file, args.annotation_file, total)

        # Set OPENAI_API_KEY in the environment.

        # batch_size = 8 
        # overall_accuracy = deepseek_chat_final(api_key, ans_gt_file, batch_size=batch_size)
        # print(f"Overall Accuracy: {overall_accuracy*10:.2f}")
        # if args.output_dir is not None:
        #     output_file = os.path.join(args.output_dir, 'Result_api.text')
        #     with open(output_file, 'w') as f:
        #         f.write('Accuracy: {:.2f}%\n'.format(overall_accuracy*10))
