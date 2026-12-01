"""Monthly official flow data for the USD/KZT model. Writes data/processed/flows.csv.

Sources, all National Bank of Kazakhstan:
  bonds_nonres.json   non-resident holdings of tenge Ministry of Finance bonds, from 2020-01
  fxint_*.html        net interventions 1996-2026, gold mirroring sales from 2025 in USD
  nf_*.html           National Fund operations table, 2024-2026
  fx_messages.jsonl   monthly FX market messages: National Fund market sales, next month's
                      plan, mirroring in tenge, pension fund purchases, exchange turnover

Units: USD bn for flows, per cent for the non-resident share. The month a message
describes is the month before its date.
"""
import html
import json
import re

import numpy as np
import pandas as pd

import vintage as V

RAW = V.ROOT / "data" / "raw" / "nbk_flows"
MONTHS = ["январ", "феврал", "март", "апрел", "ма", "июн", "июл", "август", "сентябр", "октябр", "ноябр", "декабр"]


def page_text(name):
    t = open(RAW / name, errors="ignore").read()
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
    m = re.search(r"<main.*?</main>", t, re.S)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", m.group(0) if m else t)).split())


def num(s):
    return float(s.replace("\xa0", "").replace(" ", "").replace(",", "."))


def to_bn(value, unit):
    return value / 1000 if unit.startswith("млн") else value


def nonres():
    d = pd.DataFrame(json.load(open(RAW / "bonds_nonres.json")))
    d.index = pd.to_datetime(d.reporting_date).dt.to_period("M")
    return d[["volume_nonresidents", "volume_total", "share"]].sort_index()


def interventions():
    """Net market interventions, USD bn, + is a net purchase."""
    t = page_text("fxint_1990.html")
    t = t[t.index("декабрь 1996") + len("декабрь "):]
    t = t[: t.index("«+»")].replace("*", "")
    t = re.sub(r"\(включая [\d,]+\)", "", t)
    t = re.sub(r"- (\d) (\d{3})", r"-\1\2", t)
    out, year, i = {}, None, 0
    for tok in t.split():
        if re.fullmatch(r"(19|20)\d\d", tok) and (year is None or int(tok) == year + 1):
            year, i = int(tok), 0
            continue
        i += 1
        out[pd.Period(f"{year}-{i:02d}", "M")] = num(tok) / 1000
    s = pd.Series(out).sort_index()
    # July 2024 nets a 984.8 mln off-market purchase from the National Fund (Kazatomprom deal)
    # against 115 mln sold on the market. Only the market sale is a flow into the FX market.
    s[pd.Period("2024-07", "M")] = -0.115
    return s


def nf_table():
    """National Fund table, total sold in USD bn. From June 2026 it includes sales to the NBK."""
    out = {}
    for f in ("nf_2197.html", "nf_2304.html", "nf_2547.html"):
        t = page_text(f).replace("*", "")
        i = t.index("Операции Национального фонда", t.index("Объем продажи") - 200)
        t = t[i: t.index("Финансовые инструменты", i)]
        rows = re.findall(r"([А-Я][а-я]+) (20\d\d) ([\d ]+?)(?= [А-Я]|$| в рамках| порядка)", t)
        for name, y, nums in rows:
            k = [n for n, m in enumerate(MONTHS) if name.lower().startswith(m)]
            toks = nums.split()
            if not k or len(toks) < 2:
                continue
            usd = toks[-2]
            if len(toks) >= 3 and toks[-3] == "1" and len(toks[-2]) == 3:
                usd = toks[-3] + toks[-2]
            out[pd.Period(f"{y}-{k[0] + 1:02d}", "M")] = float(usd) / 1000
    return pd.Series(out).sort_index()


def mirror_table():
    out = {}
    for f in ("fxint_2307.html", "fxint_2572.html"):
        t = page_text(f)
        i = t.index("монетарной нейтральности")
        j = t.find("Операции с активами", i)
        seg = t[i: j if j > 0 else None]
        for name, y, usd, kzt in re.findall(r"([а-я]+) (20\d\d) ([\d, ]+?) ([\d,]+)(?= |$)", seg):
            k = [n for n, m in enumerate(MONTHS) if name.startswith(m)]
            if k:
                out[pd.Period(f"{y}-{k[0] + 1:02d}", "M")] = num(usd) / 1000
    return pd.Series(out).sort_index()


def base_rate():
    """Base rate at each month-end, per cent, from the decision tables (policy rate since September 2015)."""
    out = {}
    for f in (V.ROOT / "data" / "raw" / "nbk_rates").glob("base_*.html"):
        t = open(f, errors="ignore").read()
        t = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
        m = re.search(r"<main.*?</main>", t, re.S)
        x = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", m.group(0) if m else t)).split())
        for d, mon, y, v in re.findall(r"(\d\d)\.(\d\d)\s*\.(\d{4})\*?\s+(\d+[.,]\d+)", x):
            out[pd.Timestamp(f"{y}-{mon}-{d}")] = float(v.replace(",", "."))
    s = pd.Series(out).sort_index()
    return s.groupby(s.index.to_period("M")).last().reindex(pd.period_range("2015-09", "2026-10", freq="M")).ffill()


def us_rate(name):
    r = json.load(open(V.ROOT / "data" / "raw" / name))["chart"]["result"][0]
    t = pd.to_datetime(r["timestamp"], unit="s").to_period("M")
    c = pd.Series(r["indicators"]["quote"][0]["close"], index=t, dtype=float)
    return c[~c.index.duplicated(keep="first")].sort_index()


def bond_market():
    """Monthly government bond turnover and Ministry of Finance placements, tenge bn. National Bank notes are excluded."""
    sec = pd.DataFrame(json.load(open(RAW / "secondary.json")))
    sec.index = pd.to_datetime(sec.reporting_date).dt.to_period("M")
    turn = (sec.total_gs - sec.nsc_sheet_music.fillna(0)) / 1000
    pri = pd.DataFrame(json.load(open(RAW / "primary.json")))
    pri.index = pd.to_datetime(pri.reporting_date).dt.to_period("M")
    cols = [c for c in pri.columns if re.match(r"(me|mu|maok)\w*_\d+$", c)]
    placed = pri[cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1) / 1000
    return turn.sort_index(), placed.sort_index()


def sentences(t):
    t = re.sub(r"долл\. ?США", "долларов США", t).replace("т.г.", "тг")
    return re.split(r"(?<=[а-яА-Я\d\)»%])\.\s+(?=[А-ЯA-Z«])", t)


NUM = r"(\d[\d ]*(?:,\d+)?)"
UNIT = r"(млн|млрд)"
NF = r"национальн\w+ фонд"


def parse_message(t):
    r = {}
    for s in sentences(t):
        low = s.lower()
        if re.search(NF, low):
            m = re.search(rf"от {NUM}(?: (млн|млрд))? до {NUM} {UNIT}", s)
            if m and re.search(r"ожидает|составит|планир", low) and re.search(r"продаж", low):
                if "nf_plan" not in r:
                    lo = to_bn(num(m.group(1)), m.group(2) or m.group(4))
                    hi = to_bn(num(m.group(3)), m.group(4))
                    r["nf_plan"] = (lo + hi) / 2
                continue
            if re.search(r"не проводил\w* продажи валюты для обеспечения трансфертов", low):
                r["nf_sales"] = 0.0
                continue
            if re.search(r"всего в \d{4}|доля продаж|приобр\s*[её]\s*л|планир|ожидает", low):
                continue
            m = re.search(rf"(?:составил[аи]?|продан[оы])\s+(?:порядка |около )?{NUM} {UNIT}", s)
            if m and re.search(r"продаж|продан[оы]", low) and "nf_sales" not in r:
                r["nf_sales"] = to_bn(num(m.group(1)), m.group(2))
                continue
        if "зеркалирован" in low and "стерилизовано" in low:
            m = re.search(rf"стерилизовано (?:порядка |около )?{NUM} (млрд|трлн)", s)
            if m:
                r["mirror_kzt"] = num(m.group(1)) * (1000 if m.group(2) == "трлн" else 1)
        if "енпф" in low and "enpf_buy" not in r and not re.search(r"ожидает|планир|приостанов|не осуществля|не проводил", low):
            m = re.search(rf"(?:составил[аи]?|куплено)\s+(?:порядка |около )?{NUM} {UNIT}", s)
            if m:
                r["enpf_buy"] = to_bn(num(m.group(1)), m.group(2))
        m = re.search(rf"[Оо]бщий объем торгов составил {NUM} {UNIT}", s)
        if m:
            r["turnover"] = to_bn(num(m.group(1)), m.group(2))
    return r


def messages():
    rows, texts = {}, {}
    for line in open(RAW / "fx_messages.jsonl"):
        x = json.loads(line)
        if not re.search(r"Информационное сообщение.*валютному рынку", x["title"]):
            continue
        t = x["text"]
        d = re.search(r"(\d\d)\.(\d\d)\.(\d{4})", t)
        if not d:
            continue
        date = pd.Timestamp(f"{d.group(3)}-{d.group(2)}-{d.group(1)}")
        # Only the regular message sent in the first days of a month describes the previous month.
        if date.day > 12 or not re.search(r"По итогам", t):
            continue
        month = date.to_period("M") - 1
        r = parse_message(t)
        r["published"] = str(date.date())
        rows[month] = r
        texts[month] = t
    return pd.DataFrame(rows).T.sort_index(), texts


def main():
    spot = pd.read_csv(V.ROOT / "data" / "raw" / "nbk_usdkzt.csv", index_col=0, parse_dates=True)["usdkzt"]
    eom = spot.groupby(spot.index.to_period("M")).last()
    panel, _ = V.load()
    avg = panel["usdkzt"]

    nr = nonres()
    msg, texts = messages()
    tab = nf_table()
    mir = mirror_table()
    iv = interventions()

    idx = pd.period_range("2016-01", "2026-12", freq="M")
    out = pd.DataFrame(index=idx)
    out["nr_kzt"] = nr["volume_nonresidents"]
    out["nr_total"] = nr["volume_total"]
    out["nr_share"] = nr["share"]
    out["nr_flow_usd"] = nr["volume_nonresidents"].diff() / eom.reindex(nr.index)  # bn tenge / tenge per USD = USD bn
    out["interv"] = iv
    # The table runs to August 2026. The September and October messages say there were none.
    out.loc["2026-09":"2026-10", "interv"] = 0.0
    for c in ("nf_sales", "enpf_buy", "turnover", "mirror_kzt", "published"):
        out[c] = msg[c] if c in msg else np.nan
    # Plan from the message on month t is for month t+1.
    out["nf_sales_plan"] = pd.to_numeric(msg["nf_plan"], errors="coerce").shift(1, freq="M").reindex(idx) if "nf_plan" in msg else np.nan
    out["nf_table_usd"] = tab
    out["mirror"] = mir
    kzt = pd.to_numeric(out["mirror_kzt"], errors="coerce")
    out["mirror"] = out["mirror"].fillna(kzt / avg.reindex(idx))
    # Gold mirroring began in January 2025.
    out.loc["2022-01":"2024-12", "mirror"] = 0.0
    for c in ("nf_sales", "enpf_buy", "turnover", "mirror_kzt"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    # Official net supply of dollars: National Fund, gold mirroring, net intervention sales, less pension fund buying.
    has = out["nf_sales"].notna()
    out["nbk_sales"] = (out["nf_sales"] + out["mirror"].fillna(0) - out["interv"].fillna(0) - out["enpf_buy"].fillna(0)).where(has)
    # Relative rates: no monthly market yield on Kazakh bonds was found, so the policy rate stands in.
    out["base_rate"] = base_rate()
    us3 = us_rate("yh_%5EIRX.json")
    us10 = us_rate("yh_%5ETNX.json")
    out["us3m"], out["us10y_pct"] = us3, us10
    out["spread_short"] = out.base_rate - us3.reindex(idx)
    out["spread_long"] = out.base_rate - us10.reindex(idx)
    # Bond supply and trading.
    out["gs_stock"] = nr["volume_total"]
    turn, placed = bond_market()
    out["gs_turn"], out["gs_placed"] = turn, placed
    out.index.name = "month"
    out.to_csv(V.PROC / "flows.csv")
    return out, msg, texts


if __name__ == "__main__":
    out, msg, texts = main()
    pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_columns", 30)
    print(out.loc["2021-06":, ["nr_share", "nr_flow_usd", "interv", "nf_sales", "nf_sales_plan", "nf_table_usd", "mirror", "enpf_buy", "turnover", "nbk_sales", "published"]].round(3).to_string())
