# Data

`processed/` holds the model-ready panels built by `code/01_build_data.py` and `code/01b_build_flows.py`. The estimation scripts (`02`–`06`) only need these files plus `raw/nbk_usdkzt.csv`.

`raw/` holds the original downloads, kept as published:

| Files | Source |
|---|---|
| `bns_*.bin` | Bureau of National Statistics (stat.gov.kz): GDP, industrial production, retail trade, pipeline freight, CPI, short-term economic indicator |
| `nbk_bai_series.bin` | National Bank of Kazakhstan, business activity index |
| `nbk_usdkzt.csv` | National Bank official USD/KZT rate (`code/00_fetch_fx.py`) |
| `nbk_flows/`, `nbk_rates/` | National Bank: interventions, National Fund operations, non-resident bond holdings, government securities, base rate decisions (`code/00c_fetch_flows.sh`, `code/00b_fetch_fx_messages.py`) |
| `wb_*.json` | World Bank Global Economic Monitor: industrial production (KZ, RU, CN), USD/KZT |
| `eia_brent.xls` | US EIA, Brent spot price |

Yahoo Finance series (US 3-month and 10-year yields, VIX, dollar index, USD/RUB, USD/CNY, EMB) are not redistributed. Run `code/00d_fetch_yahoo.sh` to download them before rebuilding the panel.
