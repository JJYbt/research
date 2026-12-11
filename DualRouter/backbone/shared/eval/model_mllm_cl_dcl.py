"""DCL-specific prompts; share the repaired inference engine and mask handling."""
from .dcl_protocol import question_text
from .inference_engine import InferenceEngine
from .model_unified import DefaultMethod
from .task_adapters import DefaultTaskAdapter


class DCLTaskAdapter(DefaultTaskAdapter):
    def __init__(self, domain):
        super().__init__(recursive_image_search=False)
        self.domain = domain

    def infer_batch(self, samples, context):
        prompted = [dict(sample, text=question_text(sample, self.domain)) for sample in samples]
        outputs = super().infer_batch(prompted, context)
        # The original writers save the unmodified question for the Sci MapQA scorer.
        for sample, output in zip(samples, outputs):
            output["prompt"] = sample["text"]
        return outputs


class DCLMethod(DefaultMethod):
    name = "mllm_cl_dcl"
    help_text = "MLLM-CL DCL author prompts"

    def add_arguments(self, parser):
        super().add_arguments(parser)
        parser.add_argument("--dcl-domain", choices=["RS", "Med", "AD", "Sci", "Fin"], required=True)

    def prepare_args(self, args):
        super().prepare_args(args)
        from config import run_config
        run_config.INFER_PRECISION = "fp16"  # Official released DCL inference uses model.half().
        if args.batch_size != 1 or args.temperature != 0 or args.conv_mode != "vicuna_v1":
            raise ValueError("Official DCL inference requires batch 1, temperature 0, vicuna_v1")
        if args.load_4bit or args.load_8bit:
            raise ValueError("Quantization is outside this DCL evaluation protocol")

    def build_engine(self, args):
        return InferenceEngine(adapter=DCLTaskAdapter(args.dcl_domain))
