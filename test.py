import math

import torch

from src.metrics.NISQA import NISQAMetric
from src.metrics.UTMOS import UTMOSMetric
from src.metrics.WVMOS import WVMOSMetric

batch = {
    "fake_audio": torch.randn(2, 1, 22050 * 2),
    "audio": torch.randn(2, 1, 22050 * 2),
}
for m in [UTMOSMetric(), WVMOSMetric(), NISQAMetric()]:
    val = m(**batch)
    assert isinstance(val, float) and math.isfinite(val), f"{m.name}: {val}"
