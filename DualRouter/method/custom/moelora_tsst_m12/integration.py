from method.custom.tsst_moelora_cumulative import TSSTMoELoRACumulativeIntegration
from method.factory import CLMethodFactory

@CLMethodFactory.register('moelora_tsst_m12')
class Moelora_tsst_m12Integration(TSSTMoELoRACumulativeIntegration):
    stage = 2
