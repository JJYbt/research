"""Prompt and scoring semantics transcribed from the official MLLM-CL scripts.

Source: bjzhb666/MLLM-CL, llava/eval/CoIN/model_{ai2d,pvqa,fin}.py and
eval_{ai2d,pvqa,sci,finvis}.py. Deliberately preserve their punctuation rules.
"""


def question_text(sample, domain):
    question = sample["text"]
    if domain == "Med":
        return question + " Answer the question with a single word (or phrase)."
    if domain == "Fin":
        if sample["answer"] in ["Yes", "No"]:
            return question + " Only answer with yes or no directly."
        return question + " Answer with the given letter directly, e.g., A, B, C, D."
    return question


def score_one(annotation, result, domain):
    text = result["text"]
    if "Unanswerable" in text:
        return 0.0
    gt, pred = annotation["answer"].lower(), text.lower()
    if domain in ("RS", "AD"):
        if " " in gt:
            return float(gt in pred)
        gt = gt.replace(".", "")
        if " " in pred:
            return float(any(token in pred for token in (" " + gt, gt + " ", gt + ".", gt + ",")))
        return float(gt in pred)
    if domain == "Med":
        return float(gt in pred)
    if domain == "Fin":
        return float(pred.replace(" ", "").replace(".", "") == gt)
    if domain == "Sci":
        source = annotation["image"].split("/")[-1].split("_")[0]
        if source in ("AI2D", "TQA", "VQA", "SciVerse"):
            return float(gt == pred)
        if "Which states" in result["prompt"]:
            answers, predictions = gt.split(","), pred.split(",")
            return sum(answer in predictions for answer in answers) / len(answers)
        return float(gt in pred)
    raise ValueError(f"Unknown DCL domain: {domain}")
