from method.custom.tsst_m3_components import M3ComponentIntegration
from method.factory import CLMethodFactory

@CLMethodFactory.register('tsst_m3_fifo')
class Tsst_m3_fifoIntegration(M3ComponentIntegration):
    VARIANT='fifo'
