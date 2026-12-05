"""Frontier-lab blogs: Anthropic (research+news), alignment.anthropic.com, transformer-circuits.pub,
OpenAI, Google DeepMind (+ DeepMind Safety Research on Medium, RSS only).
Usage: blogs_labs.py <org> [<org> ...]   (orgs: anthropic anthropic_alignment transformer_circuits openai deepmind deepmind_safety_medium)
"""
import re, sys
from urllib.parse import urljoin
from blogs_common import *


def keyword_filter(strict_news=False):
    """Return filt(item,title,text): None = drop, True = maybe_offtopic, False = on-topic."""
    def f(it, title, text):
        strong, weak = topic_score(title, text)
        tstrong, _ = topic_score(title, "")
        if tstrong >= 1 or strong >= 5:
            return False
        if strict_news:
            return True if strong >= 2 else None
        return True if strong < 2 else False
    return f


# ---------------- Anthropic ----------------
def anthropic():
    org = "anthropic"
    urls = sitemap_urls("https://www.anthropic.com/sitemap.xml")
    items = []
    for u, lm in urls:
        m = re.match(r"https://www\.anthropic\.com/(research|news)/([^/]+)/?$", u)
        if m:
            items.append({"url": u.rstrip("/"), "kind": m.group(1)})
    print(f"[{org}] {len(items)} candidate urls", flush=True)
    base = keyword_filter()
    news = keyword_filter(strict_news=True)

    def filt(it, title, text):
        if it["kind"] == "research":
            r = base(it, title, text)
            return r
        r = news(it, title, text)
        return True if r is not None else None  # news is always flagged maybe_offtopic
    recs = scrape_pages(org, items, filt=filt, min_len=300)
    # authors default
    for d in recs:
        if not d["authors"]:
            d["authors"] = ["Anthropic"]
    finalize(org, recs, "sitemap", note="/research/* all kept; /news/* kept only if safety/policy keyword-dense (flagged maybe_offtopic)")


# ---------------- alignment.anthropic.com ----------------
def clean_authors(block):
    if block is None:
        return []
    for sup in block.find_all("sup"):
        sup.decompose()
    lines = []
    for el in block.find_all(["p", "div"]):
        if el.find(["p", "div"]):
            continue
        t = el.get_text(" ", strip=True)
        if re.search(r"correspondence|^\d{4}$|^[A-Z][a-z]+ \d{4}$", t, re.I) or not t:
            continue
        t = re.sub(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)( \d{1,2},?)? \d{4}$", "", t).strip()
        lines.append(t)
    names = []
    for l in lines:
        for n in re.split(r",|;| and |·", l):
            n = n.strip(" *†‡§")
            if n and len(n) < 60 and not n.lower().startswith(("correspondence", "to cite")):
                names.append(n)
    return names


def anthropic_alignment():
    org = "anthropic_alignment"
    base = "https://alignment.anthropic.com/"
    r = get(base)
    soup = BeautifulSoup(r.text, "lxml")
    items, cur = [], None
    for el in soup.find_all(["div", "a"]):
        if el.name == "div" and "date" in (el.get("class") or []):
            cur = norm_date(el.get_text(strip=True))
        elif el.name == "a" and el.get("href") and re.match(r"\d{4}/", el["href"]):
            h3 = el.find("h3")
            items.append({"url": urljoin(base, el["href"]), "title": h3.get_text(" ", strip=True) if h3 else None,
                          "date": cur})
    print(f"[{org}] {len(items)} posts on index", flush=True)
    existing = load_existing(org)
    recs = dict(existing)
    for it in items:
        if it["url"] in recs:
            continue
        r = get(it["url"])
        if r is None:
            continue
        s = BeautifulSoup(r.text, "lxml")
        title, date, _ = page_meta(s)
        art = s.find("d-article") or s.find("article") or s.body
        authors = clean_authors(s.select_one(".section-authors"))
        text = html_to_text(art)
        t = it["title"] or title
        h = s.select_one("d-title h1")
        if h:
            t = h.get_text(" ", strip=True)
        recs[it["url"]] = record(org, it["url"], t, it["date"] or date, authors, text, False)
    finalize(org, list(recs.values()), "crawl (index page)", note="dates are month-precision from index (YYYY-MM-01)")


# ---------------- transformer-circuits.pub ----------------
def transformer_circuits():
    org = "transformer_circuits"
    base = "https://transformer-circuits.pub/"
    r = get(base)
    soup = BeautifulSoup(r.text, "lxml")
    urls = []
    for a in soup.find_all("a", href=True):
        h = a["href"]
        if re.match(r"\d{4}/", h):
            u = urljoin(base, h)
            if u not in urls:
                urls.append(u)
    # the older (pre-2021) / pages linked relatively without year are not present; fine
    print(f"[{org}] {len(urls)} pages on index", flush=True)
    recs = dict(load_existing(org))
    for u in urls:
        if u in recs:
            continue
        r = get(u)
        if r is None:
            continue
        s = BeautifulSoup(r.text, "lxml")
        h1 = s.select_one("d-title h1") or s.find("h1")
        title = h1.get_text(" ", strip=True) if h1 else (s.title.string if s.title else None)
        authors = [a.get_text(" ", strip=True) for a in s.select(".d-byline .author")]
        pub = s.select_one(".d-byline .published div")
        date = norm_date(pub.get_text(" ", strip=True)) if pub else None
        if not date:
            m = re.search(r"/(\d{4})/", u)
            date = f"{m.group(1)}-01-01" if m else None
        art = s.find("d-article") or s.find("article") or s.body
        # remove the byline / TOC bits
        for sel in ["d-byline", ".d-byline-container", "d-contents", "d-appendix"]:
            for e in art.select(sel):
                e.decompose()
        text = html_to_text(art)
        recs[u] = record(org, u, title, date, authors, text, False)
    finalize(org, list(recs.values()), "crawl (index page)", note="date falls back to YYYY-01-01 when a page has no Published field")


# ---------------- OpenAI ----------------
def openai():
    org = "openai"
    cats = {}
    pub = {}
    r = get("https://openai.com/news/rss.xml")
    soup = BeautifulSoup(r.content, "xml")
    for it in soup.find_all("item"):
        u = it.find("link").text.strip().rstrip("/")
        c = it.find("category")
        cats[u] = c.text.strip() if c else ""
        d = it.find("pubDate")
        pub[u] = norm_date(d.text) if d else None
    rss_title = {it.find("link").text.strip().rstrip("/"): it.find("title").text.strip() for it in soup.find_all("item")}
    want_cats = ("Safety", "Research", "Publication", "Security", "Global Affairs")
    cand = {}
    for sec in ["safety", "safety-and-alignment", "research", "publication"]:
        for u, lm in sitemap_urls(f"https://openai.com/sitemap.xml/{sec}/"):
            u = u.rstrip("/")
            if "/index/" in u:
                cand.setdefault(u, set()).add(sec)
    for u, c in cats.items():
        if any(c.startswith(w) for w in want_cats):
            cand.setdefault(u, set()).add("rss:" + c)
    print(f"[{org}] {len(cand)} candidate urls", flush=True)
    items = [{"url": u, "title": rss_title.get(u), "date": pub.get(u), "secs": cand[u]} for u in cand]
    base = keyword_filter()

    def filt(it, title, text):
        secs = it["secs"]
        strong, _ = topic_score(title, text)
        safety = any(s in ("safety", "safety-and-alignment") or s.startswith("rss:Safety") for s in secs)
        if safety:
            return False
        r = base(it, title, text)
        return r
    recs = scrape_pages(org, items, filt=filt, min_len=200)
    finalize(org, recs, "rss + sitemap sections",
             note="candidates = sitemap sections safety/safety-and-alignment/research/publication + RSS categories Safety*/Research/Publication/Security/Global Affairs; non-safety-tagged ones flagged by keyword density. Text includes trailing related-post blurbs.")


# ---------------- DeepMind ----------------
def deepmind():
    org = "deepmind"
    pub = {}
    titles = {}
    try:
        r = get("https://deepmind.google/blog/rss.xml")
        soup = BeautifulSoup(r.content, "xml")
        for it in soup.find_all("item"):
            u = it.find("link").text.strip().rstrip("/")
            d = it.find("pubDate")
            pub[u] = norm_date(d.text) if d else None
            titles[u] = it.find("title").text.strip()
    except Exception as e:
        print("rss failed", e)
    items = []
    for u, lm in sitemap_urls("https://deepmind.google/sitemap.xml"):
        m = re.match(r"https://deepmind\.google/blog/([^/]+)/?$", u)
        if m:
            u = u.rstrip("/")
            items.append({"url": u, "title": titles.get(u), "date": pub.get(u)})
    print(f"[{org}] {len(items)} blog urls", flush=True)
    base = keyword_filter(strict_news=True)

    def filt(it, title, text):
        strong, _ = topic_score(title, text)
        if strong < 2:
            return None  # science / product posts
        return False if (topic_score(title, "")[0] >= 1 or strong >= 6) else True
    recs = scrape_pages(org, items, filt=filt, min_len=300)
    for d in recs:
        if not d["authors"]:
            d["authors"] = ["Google DeepMind"]
    finalize(org, recs, "sitemap + rss", note="blog posts kept only when safety/alignment/policy-keyword dense (>=2 strong hits); others dropped as science/product")


def deepmind_safety_medium():
    org = "deepmind_safety_medium"
    # HTML pages and archive are behind a Cloudflare challenge -> not fetched. The public RSS feed (full content, latest posts only) is served normally.
    r = get("https://deepmindsafetyresearch.medium.com/feed")
    soup = BeautifulSoup(r.content, "xml")
    recs = []
    for it in soup.find_all("item"):
        u = it.find("link").text.strip().split("?")[0]
        body = it.find("content:encoded")
        text = html_to_text(BeautifulSoup(body.text, "lxml")) if body else ""
        d = it.find("pubDate")
        a = it.find("dc:creator")
        recs.append(record(org, u, it.find("title").text.strip(), norm_date(d.text) if d else None,
                           [a.text.strip()] if a else ["DeepMind Safety Research"], text, False))
    finalize(org, recs, "rss (partial)",
             note="Medium site pages/archive return a Cloudflare challenge (403) so were not fetched; only the ~10 most recent posts available via the public RSS feed. Archive is INCOMPLETE.")


if __name__ == "__main__":
    for o in sys.argv[1:]:
        globals()[o]()
