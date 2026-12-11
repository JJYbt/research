from method.custom.tsst_moelora_cumulative import TSSTMoELoRACumulativeIntegration
from method.factory import CLMethodFactory

@CLMethodFactory.register('moelora_tsst_m1')
class Moelora_tsst_m1Integration(TSSTMoELoRACumulativeIntegration):
    stage = 1
