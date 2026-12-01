"""Average the two chains of each candidate into one backtest file."""
import pandas as pd
import vintage as V
for name in ["final", "nost"]:
    a, b = [pd.read_csv(V.ROOT / "output" / f"backtest_{name}_{s}.csv") for s in "ab"]
    for c in ["qoq", "yoy", "qoq_lo", "qoq_hi", "yoy_lo", "yoy_hi"]:
        a[c] = (a[c] + b[c]) / 2
    a.to_csv(V.ROOT / "output" / f"backtest_{name}.csv", index=False)
