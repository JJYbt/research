from method.custom.tsst_moelora_cumulative import TSSTMoELoRACumulativeIntegration
from method.factory import CLMethodFactory

@CLMethodFactory.register('moelora_tsst_m123')
class Moelora_tsst_m123Integration(TSSTMoELoRACumulativeIntegration):
    stage = 3
