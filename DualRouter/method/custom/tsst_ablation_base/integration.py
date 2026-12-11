from method.custom.tsst_corrected_cumulative import CorrectedBaseIntegration
from method.factory import CLMethodFactory

@CLMethodFactory.register("tsst_ablation_base")
class Tsst_ablation_baseIntegration(CorrectedBaseIntegration):
    pass
