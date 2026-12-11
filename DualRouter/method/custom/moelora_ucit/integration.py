"""Use the original MoELoRA integration without TSST components or expert protection."""
from method.custom.moelora.integration import MoeloraIntegration
from method.factory import CLMethodFactory


@CLMethodFactory.register('moelora_ucit')
class Moelora_ucitIntegration(MoeloraIntegration):
    pass
