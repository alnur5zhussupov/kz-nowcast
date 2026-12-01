#!/bin/bash
# Monthly market series from Yahoo Finance (20 years). Not redistributed in this repository.
cd "$(dirname "$0")/../data/raw" || exit 1
for s in %5EIRX %5ETNX %5EVIX CNY%3DX DX-Y.NYB EMB RUB%3DX; do
  curl -sS -A "Mozilla/5.0" -m 20 -o "yh_$s.json" "https://query2.finance.yahoo.com/v8/finance/chart/$s?range=20y&interval=1mo" </dev/null
  sleep 1
done
