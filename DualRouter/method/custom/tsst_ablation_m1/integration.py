from method.custom.tsst_corrected_cumulative import CorrectedCumulativeIntegration
from method.factory import CLMethodFactory

@CLMethodFactory.register("tsst_ablation_m1")
class Tsst_ablation_m1Integration(CorrectedCumulativeIntegration):
    STAGE = 1
