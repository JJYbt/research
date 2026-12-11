"""Shared core-ablation generation worker with bounded vocabulary projection."""
from contextlib import contextmanager


@contextmanager
def last_token_head(model):
    # Greedy generation consumes only logits[:, -1, :]. Keep the transformer,
    # whole batch, shared routers and KV cache unchanged; skip unused prefill
    # vocabulary logits. This context is never installed on training workers.
    from transformers import LlamaForCausalLM
    candidates = [m for m in model.modules() if isinstance(m, LlamaForCausalLM)]
    if len(candidates) != 1 or candidates[0].pretraining_tp != 1 or candidates[0].training:
        raise RuntimeError('Last-token projection requires one eval-mode Llama with tp=1')
    head = candidates[0].lm_head
    handle = head.register_forward_pre_hook(lambda module, args: (args[0][:, -1:, :],))
    try:
        yield
    finally:
        handle.remove()


def main():
    from . import cache_budget_model as budget
    original = budget.adapter_compute_context

    @contextmanager
    def context(context):
        with original(context), last_token_head(context.model):
            yield

    budget.adapter_compute_context = context
    budget.main()


if __name__ == '__main__':
    main()
