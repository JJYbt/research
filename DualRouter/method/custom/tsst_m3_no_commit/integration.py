from method.custom.tsst_m3_components import M3ComponentIntegration
from method.factory import CLMethodFactory

@CLMethodFactory.register('tsst_m3_no_commit')
class Tsst_m3_no_commitIntegration(M3ComponentIntegration):
    VARIANT='no_commit'
