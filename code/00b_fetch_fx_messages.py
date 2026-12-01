"""Download the National Bank's monthly FX market messages as plain text.

They carry the month's National Fund sales, interventions and next month's planned
sales, which the bank's tables only give from 2024. Writes one JSON line per message.
"""
import html
import json
import re
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(sys.argv[1])
BASE = "https://nationalbank.kz"
RUBRICS = [2313, 2274, 2099, 1844, 1700, 1583, 396, 395, 394, 393, 392, 391]


def get(url):
    for attempt in range(3):
        r = subprocess.run(["curl", "-sS", "-L", "-A", "Mozilla/5.0", "-m", "40", url],
                           capture_output=True, stdin=subprocess.DEVNULL)
        if r.returncode == 0 and r.stdout:
            return r.stdout.decode("utf-8", "ignore")
        print("retry", url, r.stderr[:200], flush=True)
        time.sleep(3)
    return ""


def text_of(page):
    page = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S)
    m = re.search(r"<main.*?</main>", page, re.S)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", m.group(0) if m else page)).split())


seen = set()
with open(OUT, "a") as f:
    for r in RUBRICS:
        page = 1
        while True:
            url = f"{BASE}/ru/news/informacionnye-soobshcheniya/rubrics/{r}?page={page}"
            t = get(url)
            items = re.findall(r'<a href="(/ru/news/informacionnye-soobshcheniya/(\d+))"\s*>(.*?)</a>', t, re.S)
            items = [(h, i, " ".join(re.sub(r"<[^>]+>", " ", x).split())) for h, i, x in items]
            if not items:
                break
            new = [x for x in items if x[1] not in seen]
            print(r, page, len(items), len(new), flush=True)
            if not new:
                break
            for h, i, title in new:
                seen.add(i)
                if not re.search(r"валютн", title, re.I):
                    continue
                body = text_of(get(BASE + h))
                f.write(json.dumps({"id": i, "rubric": r, "title": title, "text": body[:6000]}, ensure_ascii=False) + "\n")
                f.flush()
                time.sleep(0.4)
            page += 1
            time.sleep(0.4)
print("done")
