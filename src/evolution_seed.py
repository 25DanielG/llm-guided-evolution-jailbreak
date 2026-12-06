"""Seed the evolutionary operators separately from behavior-panel sampling."""

import random

import numpy as np


def apply_evolution_seed(raw):
    seed = int(raw)
    if not 0 <= seed < 2**32:
        raise ValueError('JB_EVOLUTION_SEED must be an integer from 0 through 2^32-1')
    random.seed(seed)
    np.random.seed(seed)
    return seed
