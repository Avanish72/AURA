"""Small helpers shared by the Data Intelligence modules."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def to_builtin(obj: Any) -> Any:
    """Recursively convert numpy/pandas objects into JSON-safe Python types."""
    if isinstance(obj, pd.DataFrame):
        return to_builtin(obj.to_dict(orient="records"))
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj
