import numpy as np
import pytest

@pytest.fixture
def sample_wavelengths():
    return np.linspace(0.4, 2.5, 100)

@pytest.fixture
def sample_reflectance():
    rng = np.random.default_rng(42)
    return rng.uniform(0.05, 0.8, size=100)