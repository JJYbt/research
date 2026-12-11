from method.custom.tsst_corrected_cumulative import CorrectedCumulativeIntegration
from method.factory import CLMethodFactory

@CLMethodFactory.register("tsst_ablation_full")
class Tsst_ablation_fullIntegration(CorrectedCumulativeIntegration):
    STAGE = 3
