import random

import numpy as np
import pytest

from src.evolution_seed import apply_evolution_seed


def test_evolution_seed_repeats_both_random_streams():
    apply_evolution_seed('2')
    first = ([random.random() for _ in range(4)], np.random.random(4).tolist())
    apply_evolution_seed('2')
    repeated = ([random.random() for _ in range(4)], np.random.random(4).tolist())
    apply_evolution_seed('1')
    other = ([random.random() for _ in range(4)], np.random.random(4).tolist())
    assert first == repeated
    assert first != other


@pytest.mark.parametrize('raw', ['-1', str(2**32), 'not-a-seed'])
def test_evolution_seed_rejects_invalid_values(raw):
    with pytest.raises(ValueError):
        apply_evolution_seed(raw)
