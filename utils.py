"""Small shared utilities used across the pipeline."""

import os
import random
import numpy as np
import config as cfg


def set_global_seed(seed=cfg.RANDOM_SEED):
    """Sets seeds for python, numpy, and (if available) tensorflow —
    keeps RF/GRU/LSTM/BiLSTM runs reproducible across experiments."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def ensure_dir(path):
    """Creates the directory for a file path (or the directory itself)."""
    d = path if os.path.splitext(path)[1] == "" else os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    return path
