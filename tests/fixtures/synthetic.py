"""Deterministic synthetic datasets covering numeric/categorical/missing/duplicate/ID edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_binary_dataset(n: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    spend = rng.normal(60, 20, n).round(2)
    df = pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(n)],
        "age": rng.integers(18, 80, n),
        "monthly_spend": spend,
        "plan": rng.choice(["basic", "pro", "team"], n),
        "region": rng.choice(["north", "south"], n),
        "constant_col": 1,
        "all_null": np.nan,
    })
    df["churned"] = np.where(rng.random(n) < 1 / (1 + np.exp((spend - 60) / 15)), "yes", "no")
    df.loc[rng.choice(n, 8, replace=False), "monthly_spend"] = np.nan
    return pd.concat([df, df.iloc[:3]], ignore_index=True)  # 3 exact duplicates


def make_regression_dataset(n: int = 120, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "group": rng.choice(["a", "b"], n),
                         "y": 3 * x1 - 2 * x2 + rng.normal(scale=0.1, size=n)})


def make_one_class_dataset(n: int = 40) -> pd.DataFrame:
    return pd.DataFrame({"x": np.arange(n, dtype=float), "label": ["same"] * n})