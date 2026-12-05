"""DeepMind Safety Research on Medium, full archive via the Internet Archive.

Medium's own pages sit behind a Cloudflare challenge, and its RSS feed has only the ~10 latest posts. The Wayback
Machine has archived copies of the other posts, so: list every archived post URL (CDX API), fetch the newest archived
copy of each (raw `id_` snapshot), and parse title, date, author and body from the page. RSS records already in
data/raw/blogs/deepmind_safety_medium.jsonl are kept; archive copies fill in the rest (deduped by post id).
Usage (from field-overview-2026/): uv run --with beautifulsoup4 --with lxml --with requests python scripts/scrape/blogs_medium_wayback.py
"""
import json
import re
import sys
import time

import requests
from bs4 import BeautifulSoup

from blogs_common import finalize, html_to_text, norm_date, record  # noqa: E402

ORG = "deepmind_safety_medium"
HOST = "deepmindsafetyresearch.medium.com"
S = requests.Session()
S.headers["User-Agent"] = "field-overview-2026 research scraper (Wayback reader)"


def post_id(u):
    """Medium post id = trailing hex of a slugged post URL; skips /list/ pages, profiles and bare-UUID links."""
    if "/list/" in u or re.search(r"/[0-9a-f]{8}-[0-9a-f]{4}-", u):
        return None
    m = re.search(r"/[a-z0-9-]*[a-z][a-z0-9-]*-([0-9a-f]{10,12})$", u)
    return m.group(1) if m else None


def cdx():
    r = S.get("https://web.archive.org/cdx/search/cdx", timeout=120, params=dict(
        url=f"{HOST}/*", output="json", fl="original,timestamp", filter="statuscode:200"))
    snaps = {}
    for orig, ts in r.json()[1:]:
        u = re.sub(r"[?#].*", "", orig).replace("http://", "https://").rstrip("/")
        pid = post_id(u)
        if pid:
            snaps.setdefault(pid, []).append((ts, u))
    return {pid: sorted(set(v), reverse=True) for pid, v in snaps.items()}  # newest snapshot first


def parse(html, url):
    soup = BeautifulSoup(html, "lxml")
    meta = lambda p: (soup.find("meta", property=p) or soup.find("meta", attrs={"name": p}) or {}).get("content")
    title = meta("og:title") or (soup.title.text if soup.title else "")
    title = re.sub(r"\s*\|\s*by .*$|\s*[-|]\s*Medium$", "", title).strip()
    date = meta("article:published_time")
    if not date:
        for s in soup.find_all("script", type="application/ld+json"):
            m = re.search(r'"datePublished"\s*:\s*"([^"]+)"', s.text or "")
            if m:
                date = m.group(1)
                break
    author = meta("author")
    art = soup.find("article") or soup.body
    for t in art.find_all(["script", "style", "noscript", "button", "svg"]):
        t.decompose()
    text = html_to_text(art)
    return title, norm_date(date), [author] if author else ["DeepMind Safety Research"], text


def main():
    path = f"data/raw/blogs/{ORG}.jsonl"
    old = [json.loads(l) for l in open(path)]
    have = {post_id(r["url"].rstrip("/")) for r in old}
    best = cdx()
    print(f"{len(best)} archived posts; {len(have & set(best))} already from RSS")
    recs, fail = list(old), []
    for pid, snaps in sorted(best.items()):
        if pid in have:
            continue
        got, why = None, ""
        for ts, u in snaps[:6]:  # newest first; Medium sometimes served a placeholder page to the archiver
            time.sleep(1.5)
            try:
                r = S.get(f"https://web.archive.org/web/{ts}id_/{u}", timeout=90)
                r.raise_for_status()
                title, date, authors, text = parse(r.text, u)
            except Exception as e:  # noqa: BLE001
                why = repr(e)[:120]
                continue
            if title and title != "Medium" and date and len(text) >= 300:
                got = (u, title, date, authors, text)
                break
            why = f"placeholder/short page ({title!r}, {len(text)} chars)"
        if not got:
            fail.append((snaps[0][1], why))
            continue
        u, title, date, authors, text = got
        recs.append(record(ORG, u, title, date, authors, text, False))
        have.add(pid)
        print(f"  {date} {title[:70]} ({len(text)} chars)", flush=True)
    finalize(ORG, recs, "rss + wayback archive",
             note=f"RSS (latest posts) plus Internet Archive copies of {len(recs) - len(old)} older posts; "
                  f"{len(fail)} archived URLs unusable.")
    print(f"total {len(recs)} posts ({len(recs) - len(old)} new); failed {len(fail)}")
    for f in fail:
        print("  FAIL", *f)


if __name__ == "__main__":
    main()
