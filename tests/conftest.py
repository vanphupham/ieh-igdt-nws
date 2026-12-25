import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ieh import ForecastData, IEHConfig  # noqa: E402


@pytest.fixture(scope="session")
def data():
    """Artificial profiles, unrelated to the data used in the paper."""
    h = np.arange(12)
    return ForecastData(
        load=100 + 20 * np.sin(h),
        price=0.05 + 0.02 * np.cos(h / 2),
        h2_demand=1 + 0.5 * np.sin(h / 3),
        pv=60 * np.clip(np.sin(np.pi * h / 11), 0, None),
        wt=90 + 30 * np.cos(h),
    )


@pytest.fixture(scope="session")
def config():
    return IEHConfig.paper_tables()
