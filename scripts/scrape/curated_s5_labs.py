"""Source 5: crawl lab / safety-org publication pages (shallow, polite) and extract arXiv IDs.
One thread per host (>=1.2 s between requests to a host). Stops a host on block signals (403/429/captcha) and records it."""
import json, re, time, threading, urllib.request, urllib.error, urllib.robotparser, html
from urllib.parse import urljoin, urlparse, urldefrag

from field_overview.data import need

need()

UA = "field-overview-2026 research scraper"
OUT = "data/raw/arxiv_curated/dl/labs_raw.json"
ORGS = {
 "anthropic": ["https://www.anthropic.com/research", "https://alignment.anthropic.com/"],
 "openai": ["https://openai.com/safety-alignment/", "https://openai.com/research/index/"],
 "deepmind": ["https://deepmind.google/research/publications/"],
 "deepmind_safety_medium": ["https://deepmindsafetyresearch.medium.com/"],
 "redwood": ["https://www.redwoodresearch.org/research"],
 "metr": ["https://metr.org/research"],
 "apollo": ["https://www.apolloresearch.ai/research"],
 "arc": ["https://www.alignment.org/blog/"],
 "farai": ["https://far.ai/research"],
 "miri": ["https://intelligence.org/research/"],
 "cais": ["https://safe.ai/research"],
 "aisi": ["https://www.aisi.gov.uk/research"],
}
MAXPAGES = 150
ID = re.compile(r'arxiv\.org(?:/|\\/)(?:abs|pdf|html)(?:/|\\/)((?:[a-z\-]+(?:\.[A-Za-z]{2})?(?:/|\\/)\d{7})|\d{4}\.\d{4,5})', re.I)
HINT = re.compile(r'/(research|blog|papers?|publications?|news|posts?|work|updates?|articles?|projects?|post|publication|science|safety|alignment|interpretability|evaluations?|reports?)(/|$|\?)', re.I)
JUNK = re.compile(r'\.(png|jpe?g|gif|svg|webp|pdf|mp4|css|js|ico|xml|zip)(\?|$)|/(careers?|jobs|legal|privacy|terms|cookie|login|signup|contact|tag|tags|author|feed|rss|cdn-cgi)(/|$)', re.I)
BLOCK = re.compile(r'captcha|just a moment|attention required|cf-chl|access denied|verify you are (a )?human', re.I)

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html"})
    with urllib.request.urlopen(req, timeout=40) as r:
        ct = r.headers.get("Content-Type", "")
        if "html" not in ct and "xml" not in ct and "text" not in ct: return None
        return r.read(3_000_000).decode("utf-8", "replace")

def crawl(org, seeds, res):
    host = urlparse(seeds[0]).netloc
    hosts = {urlparse(s).netloc.replace("www.", "") for s in seeds}
    rps = {}
    def robots(u):
        h = urlparse(u).netloc
        if h not in rps:
            rp = urllib.robotparser.RobotFileParser()
            try:
                rp.parse(fetch(f"https://{h}/robots.txt").splitlines()); time.sleep(1.2)
            except urllib.error.HTTPError as e:
                rp.parse([] if e.code == 404 else ["User-agent: *", "Disallow: /"])
            except Exception: rp.parse([])
            rps[h] = rp
        return rps[h]
    rp = None
    delay = max(1.2, float(robots(seeds[0]).crawl_delay("*") or 0))
    queue = [(s, 0) for s in seeds]; seen = set(seeds); n = 0
    ids = {}; status = {"pages": 0, "blocked": None, "errors": 0}
    while queue and n < MAXPAGES:
        url, depth = queue.pop(0)
        if not robots(url).can_fetch(UA, url): status['robots_skipped'] = status.get('robots_skipped', 0) + 1; continue
        time.sleep(delay); n += 1
        try:
            body = fetch(url)
        except urllib.error.HTTPError as e:
            if e.code in (403, 429, 401, 503) and depth == 0 and status["pages"] == 0:
                status["blocked"] = f"HTTP {e.code} on {url}"; break
            if e.code in (403, 429):
                status["blocked"] = f"HTTP {e.code} on {url} (after {status['pages']} pages)"; break
            status["errors"] += 1; continue
        except Exception: status["errors"] += 1; continue
        if body is None: continue
        if len(body) < 30000 and BLOCK.search(body) and not ID.search(body):
            status["blocked"] = f"bot-check page at {url}"; break
        status["pages"] += 1
        for m in ID.findall(body.replace("\\u002F", "/")):
            i = re.sub(r'v\d+$', '', m.replace("\\/", "/"))
            ids.setdefault(i, []).append(url)
        if depth < 2:
            for h in re.findall(r'href=["\']([^"\'#]+)', body):
                u = urldefrag(urljoin(url, html.unescape(h)))[0]
                p = urlparse(u)
                if p.scheme not in ("http", "https") or p.netloc.replace("www.", "") not in hosts: continue
                if u in seen or JUNK.search(u) or not HINT.search(p.path + ("?" + p.query if p.query else "")): continue
                seen.add(u); queue.append((u, depth + 1))
    status["requests"] = n; status["ids"] = len(ids)
    res[org] = {"status": status, "ids": {k: sorted(set(v))[:3] for k, v in ids.items()}}
    print(org, status, flush=True)

res = {}
ths = [threading.Thread(target=crawl, args=(o, s, res)) for o, s in ORGS.items()]
[t.start() for t in ths]; [t.join() for t in ths]
json.dump(res, open(OUT, "w"))
