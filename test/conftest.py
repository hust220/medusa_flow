import os
import pytest
import torch
import numpy as np
import random
from src.utils import set_deterministic


@pytest.fixture
def device():
    """Get available device (CUDA or CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def random_seed():
    """Random seed for reproducibility."""
    return 42


@pytest.fixture
def temp_output_dir(tmp_path):
    """Temporary output directory for test results."""
    return str(tmp_path)


@pytest.fixture
def set_deterministic_seed(random_seed):
    """Set deterministic random seed."""
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        set_deterministic(random_seed)
    return random_seed


@pytest.fixture
def test_output_dir():
    """Persistent test output directory."""
    output_dir = './test/output'
    os.makedirs(output_dir, exist_ok=True)
    return output_dir
