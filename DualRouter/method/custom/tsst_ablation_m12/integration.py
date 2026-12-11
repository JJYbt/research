from method.custom.tsst_corrected_cumulative import CorrectedCumulativeIntegration
from method.factory import CLMethodFactory

@CLMethodFactory.register("tsst_ablation_m12")
class Tsst_ablation_m12Integration(CorrectedCumulativeIntegration):
    STAGE = 2
