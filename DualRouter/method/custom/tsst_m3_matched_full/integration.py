from method.custom.tsst_m3_components import M3ComponentIntegration
from method.factory import CLMethodFactory

@CLMethodFactory.register('tsst_m3_matched_full')
class Tsst_m3_matched_fullIntegration(M3ComponentIntegration):
    VARIANT='full'
