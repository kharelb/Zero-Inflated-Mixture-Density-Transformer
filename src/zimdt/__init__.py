"""ZI-MDT: a Zero-Inflated Mixture-Density Transformer for FRB scattering timescales.

Typical use
-----------
    from zimdt.predict import load_pretrained
    model, ckpt = load_pretrained("fiducial")      # or "full" for the two-stream model

Command-line entry points: `python -m zimdt.train`, `zimdt.predict`, `zimdt.diagnose`
and `zimdt.ablations`.
"""

from .config import DataConfig, TrainConfig, model_config
from .dataset import OnTheFlyFRBDataset, band_profile, metadata_row, normalize_dynspec
from .model import ABLATIONS, FRBScatteringNet, MultiTaskLoss, pad_batch
from .simulator import FRBSimulator, NoiseModel

__version__ = "1.0.0"
