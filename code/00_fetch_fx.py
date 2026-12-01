"""Daily official USD/KZT from the National Bank, sampled to keep requests few:
every day from August 2026, and the last working day of each month before that."""
import re, subprocess, time
from pathlib import Path
import pandas as pd
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
def rate(d):
    x = subprocess.run(["curl", "-s", "-m", "20", "-A", "Mozilla/5.0",
        f"https://nationalbank.kz/rss/get_rates.cfm?fdate={d:%d.%m.%Y}"], capture_output=True, text=True).stdout
    m = re.search(r"<title>USD</title>\s*<description>([\d.]+)", x)
    time.sleep(0.15)
    return float(m.group(1)) if m else None
out = {}
for d in pd.date_range("2026-08-01", "2026-11-07"):
    out[d] = rate(d)
for me in pd.date_range("2009-12-31", "2026-07-31", freq="BME"):
    out[me] = rate(me)
# The rates service has no records for 28 Jul - 2 Aug 2023. This is the July close from the National Bank's message of 1 Aug 2023.
out[pd.Timestamp("2023-07-31")] = 445.89
s = pd.Series(out).dropna().sort_index()
s.index.name = "date"
s.to_csv(RAW / "nbk_usdkzt.csv", header=["usdkzt"])
print(len(s), s.tail(3).to_dict())
