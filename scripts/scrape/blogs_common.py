"""Shared helpers for the blogs_* scrapers.

Run with: uv run python scripts/scrape/blogs_<x>.py
Polite fetching (>=1 s per host, robots.txt respected, no circumvention of blocks),
HTML -> markdown-ish text extraction, JSONL output, resumable.
"""
import json, os, re, sys, time, gzip, urllib.robotparser
from urllib.parse import urlparse, urljoin
from datetime import datetime, timezone
import requests
from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{ROOT}/data/raw/blogs"
UA = "field-overview-2026 research scraper"
CUTOFF = "2026-12-02"
os.makedirs(OUT, exist_ok=True)

_last = {}
_robots = {}
_delays = {}
_sess = requests.Session()
_sess.headers["User-Agent"] = UA
_sess.headers["Accept"] = "text/html,application/xhtml+xml,application/xml,application/json;q=0.9,*/*;q=0.8"


class Blocked(Exception):
    pass


def _robots_ok(url):
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            wait(base)
            r = _sess.get(base + "/robots.txt", timeout=20)
            if r.status_code == 200:
                rp.parse(r.text.splitlines())
            else:
                rp.parse([])
        except Exception:
            rp.parse([])
        _robots[base] = rp
        try:
            cd = rp.crawl_delay(UA) or rp.crawl_delay("*")
            if cd:
                _delays[urlparse(base).netloc] = float(cd) + 0.5
        except Exception:
            pass
    return _robots[base].can_fetch(UA, url)


def wait(url, delay=1.1):
    host = urlparse(url).netloc
    delay = max(delay, _delays.get(host, 0))
    dt = time.time() - _last.get(host, 0)
    if dt < delay:
        time.sleep(delay - dt)
    _last[host] = time.time()


BLOCK_MARKERS = ["just a moment", "cf-chl", "challenge-platform", "captcha", "attention required",
                 "access denied", "verify you are human", "vercel security checkpoint", "are you a robot"]


def get(url, retries=2, json_=False, allow_robots_skip=False, **kw):
    """GET with politeness. Raises Blocked on 403/429/challenge, returns Response otherwise (None on 404)."""
    if not _robots_ok(url):
        raise Blocked(f"robots.txt disallows {url}")
    for i in range(retries + 1):
        wait(url)
        try:
            r = _sess.get(url, timeout=40, **kw)
        except requests.RequestException as e:
            if i == retries:
                raise
            time.sleep(3)
            continue
        if r.status_code in (403, 429, 503) :
            head = r.text[:3000].lower()
            if r.status_code in (403, 429) or any(m in head for m in BLOCK_MARKERS):
                raise Blocked(f"HTTP {r.status_code} at {url}")
            if i < retries:
                time.sleep(5)
                continue
        if r.status_code == 404 or r.status_code == 410:
            return None
        if r.status_code >= 500 and i < retries:
            time.sleep(4)
            continue
        r.raise_for_status()
        if not json_ and "text/html" in r.headers.get("content-type", ""):
            head = r.text[:4000].lower()
            if ("just a moment" in head and "cloudflare" in r.text[:20000].lower()) or "cf-chl" in head or "vercel security checkpoint" in head:
                raise Blocked(f"challenge page at {url}")
        return r
    return None


def sitemap_urls(url, depth=0):
    """Return list of (loc, lastmod) from a sitemap or sitemap index (recursive)."""
    r = get(url)
    if r is None:
        return []
    soup = BeautifulSoup(r.content, "xml")
    out = []
    if soup.find("sitemapindex"):
        for sm in soup.find_all("sitemap"):
            out += sitemap_urls(sm.find("loc").text.strip(), depth + 1)
    else:
        for u in soup.find_all("url"):
            lm = u.find("lastmod")
            out.append((u.find("loc").text.strip(), lm.text.strip() if lm else None))
    return out


# ---------- text extraction ----------
DROP_TAGS = ["script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form", "button",
             "iframe", "template", "select", "dialog"]
BLOCK = {"p", "div", "section", "article", "ul", "ol", "li", "table", "tr", "blockquote", "pre", "figure",
         "figcaption", "h1", "h2", "h3", "h4", "h5", "h6", "dl", "dt", "dd", "br", "hr"}


def _walk(node, out):
    if isinstance(node, NavigableString):
        s = str(node)
        if s.strip() or (out and not out[-1].endswith("\n")):
            out.append(re.sub(r"\s+", " ", s))
        return
    if not isinstance(node, Tag):
        return
    n = node.name
    if n in DROP_TAGS:
        return
    if n in ("h1", "h2", "h3", "h4", "h5", "h6"):
        out.append("\n\n" + "#" * int(n[1]) + " ")
        for c in node.children:
            _walk(c, out)
        out.append("\n\n")
        return
    if n == "li":
        out.append("\n- ")
    elif n in BLOCK:
        out.append("\n\n" if n in ("p", "blockquote", "pre", "table", "ul", "ol") else "\n")
    if n == "img" and node.get("alt"):
        pass
    for c in node.children:
        _walk(c, out)
    if n in BLOCK and n != "li":
        out.append("\n" if n not in ("p", "blockquote", "pre") else "\n\n")


def html_to_text(node):
    out = []
    _walk(node, out)
    t = "".join(out)
    t = re.sub(r"[ \t ]+\n", "\n", t)
    t = re.sub(r"\n[ \t]+", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()


def extract_main(soup, selectors=None, min_len=300):
    """Pick the main content node; returns text."""
    cands = []
    for sel in (selectors or []) + ["article", "main", "[role=main]", ".post-content", ".entry-content", ".rich-text", "body"]:
        for el in soup.select(sel):
            # drop in-place junk first
            cands.append(el)
        if cands and len(html_to_text(cands[0])) >= min_len:
            break
    if not cands:
        return ""
    best = max(cands[:4], key=lambda e: len(e.get_text(" ", strip=True))) if len(cands) > 1 and not selectors else cands[0]
    return html_to_text(best)


def meta(soup, *names):
    for n in names:
        el = soup.find("meta", attrs={"property": n}) or soup.find("meta", attrs={"name": n})
        if el and el.get("content"):
            return el["content"].strip()
    return None


def jsonld(soup):
    out = []
    for s in soup.find_all("script", type="application/ld+json"):
        try:
            d = json.loads(s.string or "")
        except Exception:
            continue
        stack = [d]
        while stack:
            x = stack.pop()
            if isinstance(x, list):
                stack += x
            elif isinstance(x, dict):
                out.append(x)
                if "@graph" in x:
                    stack += x["@graph"]
    return out


def _names(a):
    if not a:
        return []
    if isinstance(a, str):
        return [a]
    if isinstance(a, dict):
        return [a["name"]] if a.get("name") else []
    r = []
    for x in a:
        r += _names(x)
    return r


def page_meta(soup):
    """title, date, authors from a page's metadata."""
    title = meta(soup, "og:title", "twitter:title") or (soup.title.string.strip() if soup.title and soup.title.string else None)
    h1 = soup.find("h1")
    paper_title = meta(soup, "citation_title")  # a paper's page (e.g. a link that redirects to arXiv): this is the title
    if paper_title:
        title = paper_title
    elif h1 and h1.get_text(strip=True) and h1.get_text(" ", strip=True) != meta(soup, "og:site_name"):
        # the first h1 is usually the title of the post, but on some sites it is the name of the site
        title = h1.get_text(" ", strip=True) if not title or len(h1.get_text(strip=True)) > 3 else title
    date = meta(soup, "article:published_time", "datePublished", "date", "og:article:published_time", "citation_publication_date", "citation_date", "dc.date")
    authors = []
    for j in jsonld(soup):
        if not date and j.get("datePublished"):
            date = j["datePublished"]
        if not authors and j.get("author"):
            authors = _names(j["author"])
    if not authors:
        a = meta(soup, "author", "article:author", "citation_author")
        if a:
            authors = [a]
        ca = [m["content"] for m in soup.find_all("meta", attrs={"name": "citation_author"}) if m.get("content")]
        if ca:
            authors = ca
    if not date:
        t = soup.find("time")
        if t:
            date = t.get("datetime") or t.get_text(strip=True)
    return title, norm_date(date), [a.strip() for a in authors if a and a.strip()]


MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def norm_date(s):
    """Return ISO date string (YYYY-MM-DD or full ISO) or None."""
    if not s:
        return None
    s = str(s).strip()
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}:\d{2}(?::\d{2})?)(.*))?$", s)
    if m:
        return s if m.group(4) else f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    from email.utils import parsedate_to_datetime
    try:
        return parsedate_to_datetime(s).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        pass
    m = re.search(r"([A-Za-z]{3,9})\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})", s)
    if m and m.group(1)[:3].lower() in MONTHS:
        return f"{m.group(3)}-{MONTHS[m.group(1)[:3].lower()]:02d}-{int(m.group(2)):02d}"
    m = re.search(r"(\d{1,2})(?:st|nd|rd|th)? ([A-Za-z]{3,9})\.?,? (\d{4})", s)
    if m and m.group(2)[:3].lower() in MONTHS:
        return f"{m.group(3)}-{MONTHS[m.group(2)[:3].lower()]:02d}-{int(m.group(1)):02d}"
    m = re.search(r"([A-Za-z]{3,9}) (\d{4})$", s)
    if m and m.group(1)[:3].lower() in MONTHS:
        return f"{m.group(2)}-{MONTHS[m.group(1)[:3].lower()]:02d}-01"
    m = re.match(r"(\d{4})-(\d{2})$", s)
    if m:
        return s + "-01"
    return None


DATE_RE = re.compile(r"(?:[A-Z][a-z]{2,8}\.? \d{1,2}(?:st|nd|rd|th)?,? \d{4})|(?:\d{1,2}(?:st|nd|rd|th)? [A-Z][a-z]{2,8}\.?,? \d{4})|(?:\b20\d\d-\d\d-\d\d\b)")


def date_from_page(soup):
    """Fallback: first date-looking string near the first h1 in the full page text (header included)."""
    body = soup.body or soup
    for t in body.find_all(["script", "style", "noscript"]):
        t.decompose()
    txt = body.get_text("\n", strip=True)
    h1 = soup.find("h1")
    pos = txt.find(h1.get_text(" ", strip=True)[:40]) if h1 and h1.get_text(strip=True) else 0
    pos = max(pos, 0)
    for chunk in (txt[pos:pos + 1200], txt[:1500]):
        for m in DATE_RE.finditer(chunk):
            d = norm_date(m.group(0))
            if d:
                return d
    return None


def authors_from_text(text):
    """Parse an 'Author(s):' block near the top of the text."""
    m = re.search(r"\bAuthors?:?\s*\n+((?:[^\n]{2,60}\n+){1,8})", text[:1500])
    if not m:
        return []
    out = []
    for l in m.group(1).split("\n"):
        l = l.strip()
        if not l or re.match(r"(related|read|view|share|published|date|tags?)\b", l, re.I):
            break
        out.append(l)
    return out


# ---------- topic heuristics ----------
KW = re.compile(r"\b(safety|safe|alignment|aligned|misalign\w*|interpretab\w*|mechanistic|circuits?|jailbreak\w*|red[- ]team\w*|"
                r"scheming|deceptiv\w*|sandbagging|oversight|control|catastroph\w*|existential|x-risk|risk|risks|"
                r"evaluations?|evals?|dangerous capabilit\w*|responsible scaling|preparedness|frontier safety|"
                r"governance|regulation|policy|policies|misuse|biosecurity|cyber\w*|monitor\w*|robustness|adversarial|"
                r"reward hacking|rlhf|superalignment|agi|superintelligen\w*|takeoff|threat|trustworth\w*|honest\w*|"
                r"sycophan\w*|welfare|persona|steering|probe|probes|sparse autoencoder\w*|sae|feature|features)\b", re.I)
STRONG_KW = re.compile(r"\b(safety|alignment|aligned|misalign\w*|interpretab\w*|jailbreak\w*|scheming|deceptiv\w*|sandbagging|"
                       r"oversight|catastroph\w*|existential|dangerous capabilit\w*|responsible scaling|preparedness|frontier safety|"
                       r"misuse|reward hacking|superalignment|superintelligen\w*|governance|regulat\w*|red[- ]team\w*|"
                       r"risk assessment|safeguards?|ai control|biosecurity|threat)\b", re.I)


def topic_score(title, text):
    t = (title or "") + "\n" + (text or "")[:6000]
    return len(STRONG_KW.findall(t)), len(KW.findall(t))


# ---------- output ----------
def load_existing(org):
    path = f"{OUT}/{org}.jsonl"
    seen = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                d = json.loads(line)
                seen[d["id"]] = d
            except Exception:
                pass
    return seen


def write_jsonl(org, recs):
    path = f"{OUT}/{org}.jsonl"
    recs = sorted(recs, key=lambda d: (d.get("date") or "", d["id"]))
    with open(path + ".tmp", "w") as f:
        for d in recs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)


def record(org, url, title, date, authors, text, maybe_offtopic=False):
    return {"id": url, "source": "blog", "org": org, "title": title, "url": url, "date": date,
            "authors": authors or [], "text": text, "maybe_offtopic": bool(maybe_offtopic)}


def update_meta(org, **info):
    path = f"{OUT}/meta.json"
    m = {}
    if os.path.exists(path):
        try:
            m = json.load(open(path))
        except Exception:
            m = {}
    cur = m.get(org, {})
    cur.update(info)
    m[org] = cur
    with open(path + ".tmp", "w") as f:
        json.dump(m, f, indent=1, ensure_ascii=False, sort_keys=True)
    os.replace(path + ".tmp", path)


def finalize(org, recs, method, skipped=False, reason=None, note=None):
    if recs:
        write_jsonl(org, recs)
    dates = sorted(d["date"][:10] for d in recs if d.get("date"))
    update_meta(org, posts=len(recs), date_min=dates[0] if dates else None, date_max=dates[-1] if dates else None,
                method=method, skipped=skipped, skip_reason=reason, note=note,
                maybe_offtopic=sum(1 for d in recs if d["maybe_offtopic"]),
                scraped_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    print(f"[{org}] {len(recs)} posts {dates[:1]}..{dates[-1:]} method={method} skipped={skipped} {reason or ''}", flush=True)


def scrape_pages(org, items, selectors=None, existing=None, filt=None, min_len=200, save_every=25, drop_short=True):
    """items: list of dicts {url, title?, date?, authors?, hint?}. Fetch each page, extract, return records.
    filt(rec_item, title, text) -> None to drop, or bool maybe_offtopic."""
    existing = existing if existing is not None else load_existing(org)
    recs = dict(existing)
    n = 0
    blocked = 0
    errs = []
    for it in items:
        url = it["url"]
        if url in recs:
            continue
        try:
            r = get(url)
        except Blocked as e:
            blocked += 1
            errs.append(str(e))
            if blocked >= 5:
                raise Blocked("; ".join(errs[:3]))
            continue
        except Exception as e:
            errs.append(f"{url}: {e}")
            continue
        if r is None:
            continue
        soup = BeautifulSoup(r.content, "lxml")
        title, date, authors = page_meta(soup)
        title = it.get("title") or title
        date = it.get("date") or date
        authors = it.get("authors") or authors
        text = extract_main(soup, selectors, min_len=min_len)
        text = re.sub(r"<[^>\n]{1,400}>", "", text)
        if not date:
            date = date_from_page(BeautifulSoup(r.content, "lxml"))
        if not date:
            date = it.get("fallback_date")
        if not authors:
            authors = authors_from_text(text)
        if drop_short and len(text) < min_len:
            continue
        verdict = False if filt is None else filt(it, title, text)
        if verdict is None:
            continue
        recs[url] = record(org, url, title, date, authors, text, verdict)
        n += 1
        if n % save_every == 0:
            write_jsonl(org, list(recs.values()))
            print(f"  [{org}] {n} fetched", flush=True)
    if errs:
        print(f"  [{org}] {len(errs)} errors, e.g. {errs[:2]}", flush=True)
    return list(recs.values())
