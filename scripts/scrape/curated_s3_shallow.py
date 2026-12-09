"""Source 3: Shallow Review editions from LW GraphQL -> arXiv IDs. Also scans recent LW posts for a 2026 edition."""
import json, re, time, sys
from curated_lw import gql

from field_overview.data import need

need()

OUT = "data/raw/arxiv_curated/dl/shallow_ids.json"
POSTS = {"2023": "zaaGsFBeDTpCsYHef", "2024": "fAW6RXLKTLHC3WXkS", "2025": "Wti4Wr7Cf5ma3FGWa"}
ID = re.compile(r'arxiv\.org/(?:abs|pdf|html)/([a-z\-]+(?:\.[A-Za-z]{2})?/\d{7}|\d{4}\.\d{4,5})', re.I)
res = {}
# 2026 existence check: scan titles since 2026-06
found = []
import datetime
months = [(2026, m) for m in range(1, 13)]
for y, m in months:
    a = "%d-%02d-01" % (y, m); b = "%d-%02d-01" % (y + (m == 12), m % 12 + 1)
    q = '{posts(input:{terms:{view:"new",limit:500,after:"%s",before:"%s"}}){results{_id title postedAt}}}' % (a, b)
    resp = gql(q); time.sleep(1.5)
    r = ((resp.get("data") or {}).get("posts") or {}).get("results") or []
    if not r: print("no/err", a, str(resp)[:200])
    found += [(p["_id"], p["title"], p["postedAt"][:10]) for p in r if re.search(r'shallow review|technical AI safety', p["title"], re.I)]
print("2026 scan hits:", found)
for yr, pid in POSTS.items():
    q = '{post(input:{selector:{_id:"%s"}}){result{title contents{markdown}}}}' % pid
    p = gql(q)["data"]["post"]["result"]; time.sleep(1.5)
    md = p["contents"]["markdown"]
    ids = sorted({re.sub(r'v\d+$', '', m) for m in ID.findall(md)})
    print(yr, p["title"], len(md), len(ids))
    res[yr] = ids
json.dump({"editions": res, "scan2026": found}, open(OUT, "w"))
