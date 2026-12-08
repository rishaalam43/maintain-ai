"""maintain-ai: sensor condition monitoring and failure-risk ranking for predictive maintenance."""
from .failcast import build_dataset, fit, predict, rank, roc_auc, slope, split_assets
from .sensorwatch import cusum_chart, ewma_chart, monitor, monitor_series, read_long

__version__ = "0.1.0"
__all__ = ["build_dataset", "fit", "predict", "rank", "roc_auc", "slope", "split_assets",
           "cusum_chart", "ewma_chart", "monitor", "monitor_series", "read_long"]
