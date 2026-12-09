"""Source 5, second pass: lab publication pages found through each site's sitemap instead of a link crawl.

The first pass (curated_s5_labs.py) crawled links from an index page with a 150-page cap. OpenAI and DeepMind build their
index pages with JavaScript, so it found no papers there, and the Anthropic and Redwood crawls stopped at the cap.
Here every research/publication page listed in the sitemap is fetched (robots.txt respected, >= 1.2 s between requests
to a host) and its arXiv IDs are extracted with the same regex as the first pass.
The IDs are merged into dl/labs_raw.json under the same org keys, so curated_build.py picks them up unchanged.
Usage: python3 scripts/scrape/curated_s5_labs_sitemaps.py
"""
import json
import re
import time
import urllib.error
import urllib.request
import urllib.robotparser
from urllib.parse import urljoin, urlparse

from field_overview.data import need

need()

UA = "field-overview-2026 research scraper"
L = "data/raw/arxiv_curated/dl/"
ID = re.compile(r'arxiv\.org(?:/|\\/)(?:abs|pdf|html)(?:/|\\/)((?:[a-z\-]+(?:\.[A-Za-z]{2})?(?:/|\\/)\d{7})|\d{4}\.\d{4,5})', re.I)

# org -> (sitemaps, regex a page URL must match)
SITES = {
    "anthropic": (["https://www.anthropic.com/sitemap.xml"], r"^https://www\.anthropic\.com/research/[^/]+/?$"),
    # no sitemap: "index:" = take the post links from the index page itself
    "anthropic_alignment": (["index:https://alignment.anthropic.com/"], r"^https://alignment\.anthropic\.com/20\d\d/"),
    "openai": ([f"https://openai.com/sitemap.xml/{s}/" for s in
                ("publication", "research", "safety", "safety-and-alignment", "science", "milestone")],
               r"^https://openai\.com/"),
    "deepmind": (["https://deepmind.google/sitemap.xml"], r"^https://deepmind\.google/(research/publications|discover/blog|blog)/[^/]+/?$"),
    "redwood": (["https://blog.redwoodresearch.org/sitemap.xml"], r"^https://blog\.redwoodresearch\.org/p/"),
}
LAST = {}
RP = {}


def fetch(url):
    host = urlparse(url).netloc
    if host not in RP:
        # read robots.txt with our own UA: several hosts 403 Python's default UA, which RobotFileParser.read()
        # would turn into "disallow everything"
        rp = urllib.robotparser.RobotFileParser()
        try:
            req = urllib.request.Request(f"https://{host}/robots.txt", headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                rp.parse(r.read().decode("utf-8", "replace").splitlines())
        except urllib.error.HTTPError as e:
            rp = None if e.code == 404 else rp
            if rp is not None:
                rp.disallow_all = True
        except Exception:  # noqa: BLE001
            rp = None
        RP[host] = rp
    if RP[host] is not None and not RP[host].can_fetch(UA, url):
        raise PermissionError("robots.txt")
    time.sleep(max(0, 1.2 - (time.time() - LAST.get(host, 0))))
    LAST[host] = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,application/xml"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return r.read(5_000_000).decode("utf-8", "replace")


def sitemap_urls(url, depth=0):
    xml = fetch(url)
    locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml)
    if "<sitemapindex" in xml and depth < 2:
        return [u for s in locs for u in sitemap_urls(s, depth + 1)]
    return locs


def main():
    import sys
    only = set(sys.argv[1:])
    raw = json.load(open(L + "labs_raw.json"))
    log = json.load(open(L + "labs_sitemaps_log.json")) if only else {}
    for org, (maps, pat) in SITES.items():
        if only and org not in only:
            continue
        pages, err = [], []
        for m in maps:
            try:
                if m.startswith("index:"):
                    base = m[6:]
                    found = [urljoin(base, h) for h in re.findall(r'href="([^"#]+)"', fetch(base))]
                else:
                    found = sitemap_urls(m)
                pages += [u for u in found if re.match(pat, u)]
            except Exception as e:  # noqa: BLE001
                err.append(f"sitemap {m}: {e!r}"[:200])
        pages = sorted(set(pages))
        ids = {}
        for i, u in enumerate(pages):
            try:
                for x in ID.findall(fetch(u)):
                    ids.setdefault(x.replace("\\/", "/").lower(), u)
            except Exception as e:  # noqa: BLE001
                err.append(f"{u}: {e!r}"[:200])
            if i % 50 == 0:
                print(f"{org}: {i}/{len(pages)} pages, {len(ids)} ids", flush=True)
        o = raw.setdefault(org, {"status": {"pages": 0, "blocked": None, "errors": 0, "requests": 0}, "ids": []})
        before = set(o["ids"])
        o["ids"] = sorted(before | set(ids))
        o["status"]["sitemap_pass"] = {"pages": len(pages), "ids_found": len(ids), "new_ids": len(set(ids) - before),
                                       "errors": len(err)}
        log[org] = {**o["status"]["sitemap_pass"], "first_errors": err[:5]}
        print(org, json.dumps(log[org]), flush=True)
        json.dump(raw, open(L + "labs_raw.json", "w"), indent=1)
    json.dump(log, open(L + "labs_sitemaps_log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
