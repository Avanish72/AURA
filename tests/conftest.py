import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 200
    x = rng.normal(50, 10, n)
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "x": x,
            "y": 2 * x + rng.normal(0, 1, n),  # strongly correlated with x
            "category": rng.choice(["a", "b", "c"], n),
            "const": 1,
            "with_missing": np.where(rng.random(n) < 0.1, np.nan, rng.normal(0, 1, n)),
        }
    )
    df.loc[0, "x"] = 500.0  # planted outlier
    return pd.concat([df, df.iloc[[5, 6]]], ignore_index=True)  # 2 planted duplicates
