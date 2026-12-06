"""Small transforms used inside the saved model pipeline (must be importable for unpickling)."""

import numpy as np


def log1p_clip(X):
    """log(1 + x) on non-negative values; tames heavy-tailed counts like stars and followers."""
    return np.log1p(np.clip(X, 0, None))
