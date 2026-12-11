"""MLLM-CL DCL evaluator with official per-domain scoring semantics."""
import json
from pathlib import Path

from .dcl_protocol import score_one
from .eval_default import BaseEvaluator, load_json, load_jsonl, write_text_result


class DCLEvaluator(BaseEvaluator):
    name = "mllm_cl_dcl"
    help_text = "Official MLLM-CL five-domain DCL scoring"

    def add_arguments(self, parser):
        parser.add_argument("--annotation-file", required=True)
        parser.add_argument("--result-file", required=True)
        parser.add_argument("--output-dir", required=True)
        parser.add_argument("--domain", choices=["RS", "Med", "AD", "Sci", "Fin"], required=True)

    def evaluate(self, args):
        annotations = load_json(args.annotation_file)
        # eval_ai2d.py casts IDs to str; the other released scorers use raw IDs.
        key = str if args.domain in ("RS", "AD") else lambda value: value
        lookup = {key(row["question_id"]): row for row in annotations}
        results = load_jsonl(args.result_file)
        if not results:
            raise ValueError("No DCL predictions")
        details = [dict(result, score=score_one(lookup[key(result["question_id"])], result, args.domain))
                   for result in results]
        accuracy = 100.0 * sum(row["score"] for row in details) / len(results)
        summary = f"Samples: {len(results)}\nAccuracy: {accuracy:.2f}%\n"
        print(summary)
        write_text_result(args.output_dir, summary)
        Path(args.output_dir, "Result.json").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in details), encoding="utf-8")
        value = {"samples": len(results), "accuracy": accuracy, "domain": args.domain,
                 "protocol": "official_MLLM_CL_DCL"}
        Path(args.output_dir, "metrics.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        return value
