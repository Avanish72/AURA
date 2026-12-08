"""Synthetic churn-style dataset with KNOWN ground truth, so discoveries can be scored honestly."""
import numpy as np
import pandas as pd

# Pairs that truly have a (direct or indirect) dependency in the generator below.
TRUE_PAIRS = {frozenset(p) for p in [("support_calls", "churn"), ("tenure", "churn"), ("plan", "churn"),
                                      ("age", "income"), ("plan", "income"), ("income", "churn")]}


def make_dataset(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    age = r.normal(40, 10, n)
    plan = r.choice(["basic", "plus", "pro"], n)
    income = 20000 + 800 * age + np.select([plan == "plus", plan == "pro"], [8000, 20000], 0) + r.normal(0, 8000, n)
    tenure = r.exponential(24, n)
    calls = r.poisson(2, n).astype(float) + r.normal(0, 0.2, n)
    logit = -0.5 - 0.04 * tenure + 0.45 * calls + np.select([plan == "plus", plan == "pro"], [-0.4, -0.9], 0.0)
    churn = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({"customer_id": np.arange(n), "age": age, "income": income, "tenure": tenure,
                       "support_calls": calls, "plan": plan, "region": r.choice(list("NSEW"), n), "churn": churn})
    for i in range(1, 6):
        df[f"noise{i}"] = r.normal(0, 1, n)
    df["noise_cat"] = r.choice(["x", "y", "z"], n)
    df.loc[r.random(n) < 0.03, "income"] = np.nan
    return df
