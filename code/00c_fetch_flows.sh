#!/bin/bash
# Official flow data from the National Bank. Then run 00b_fetch_fx_messages.py and 01b_build_flows.py.
cd "$(dirname "$0")/../data/raw/nbk_flows" || exit 1
B=https://nationalbank.kz/ru
get() { curl -sS -L -A "Mozilla/5.0" -m 25 -H "X-Requested-With: XMLHttpRequest" -o "$1" "$2" </dev/null; }
get bonds_nonres.json "$B/bondsnonresidents/bonds-non-residents/records"
get secondary.json "$B/secondarygovernment/vtorichnyy-rynok-cennyh-bumag/records"
get reserves.json "$B/international-reserve-and-asset/mezhdunarodnye-rezervy-i-aktivy-nacionalnogo-fonda-rk/records"
for r in 1990 2572 2307 2208 1991; do get "fxint_$r.html" "$B/news/foreign-exchange-market-interventions/rubrics/$r"; done
for r in 2197 2304 2547; do get "nf_$r.html" "$B/news/operations-NF/rubrics/$r"; done
get primary.json "$B/primarygovernmentmarket/pervichnyy-rynok-cennyh-bumag/records"
mkdir -p ../nbk_rates
for r in 2365 2237 2098 1843 1698 1581 1543 1544 1545 1546 1547 1548; do get "../nbk_rates/base_$r.html" "$B/news/grafik-prinyatiya-resheniy-po-bazovoy-stavke/rubrics/$r"; done
curl -sS -A "Mozilla/5.0" -m 20 -o "../yh_%5EIRX.json" "https://query2.finance.yahoo.com/v8/finance/chart/%5EIRX?range=20y&interval=1mo" </dev/null
