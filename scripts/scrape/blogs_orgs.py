"""Safety-org and governance-org blogs.
Usage: blogs_orgs.py <org> [<org> ...]
"""
import re, sys, json
from urllib.parse import urljoin, urlparse
from blogs_common import *

SAFETY_RE = re.compile(r"\b(safety|alignment|aligned|misalign\w*|interpretab\w*|mechanistic|jailbreak\w*|scheming|deceptiv\w*|"
                       r"sandbagging|oversight|catastroph\w*|existential|dangerous capabilit\w*|responsible scaling|"
                       r"superintelligen\w*|misuse|reward hack\w*|ai control|red[- ]team\w*|frontier ai|risk|risks|"
                       r"governance|regulat\w*|evaluations?|evals?|steering|probes?|sparse autoencoder\w*|agentic|"
                       r"takeover|loss of control|monitor\w*|elk|eliciting latent)\b", re.I)


def kw_filter(min_hits=1, drop=False, strong_for_keep=4):
    """If drop: return None when fewer than min_hits strong hits; else flag maybe_offtopic."""
    def f(it, title, text):
        strong, weak = topic_score(title, text)
        hits = len(SAFETY_RE.findall((title or "") + "\n" + text[:6000]))
        ok = strong >= min_hits or hits >= 3
        if drop and not ok:
            return None
        return not (strong >= strong_for_keep or topic_score(title, "")[0] >= 1)
    return f


def sm_items(sitemap, patterns, exclude=None):
    out, seen = [], set()
    for u, lm in sitemap_urls(sitemap):
        for p in patterns:
            if re.match(p, u):
                if exclude and re.search(exclude, u):
                    break
                u2 = u.rstrip("/")
                if u2 not in seen:
                    seen.add(u2)
                    out.append({"url": u2, "lastmod": lm, "fallback_date": norm_date(lm)})
                break
    return out


def run_sitemap(org, sitemap, patterns, filt=None, selectors=None, min_len=300, note=None, exclude=None, items=None):
    items = items if items is not None else sm_items(sitemap, patterns, exclude)
    print(f"[{org}] {len(items)} candidate urls", flush=True)
    recs = scrape_pages(org, items, selectors=selectors, filt=filt, min_len=min_len)
    finalize(org, recs, "sitemap", note=note)


# ---------- Substack: Redwood ----------
def redwood():
    org = "redwood"
    base = "https://blog.redwoodresearch.org"
    # archive API rejects offset paging, so enumerate via sitemap (/p/<slug>) then fetch each post through the posts API
    posts = []
    for u, lm in sitemap_urls(base + "/sitemap.xml"):
        m = re.match(re.escape(base) + r"/p/([^/?#]+)/?$", u)
        if m:
            posts.append({"slug": m.group(1), "canonical_url": f"{base}/p/{m.group(1)}", "audience": None})
    print(f"[{org}] {len(posts)} posts in archive", flush=True)
    recs = dict(load_existing(org))
    skipped_paywall = 0
    for p in posts:
        url = p["canonical_url"].split("?")[0]
        if url in recs:
            continue
        if p.get("audience") not in (None, "everyone"):
            skipped_paywall += 1
            continue
        r = get(f"{base}/api/v1/posts/{p['slug']}", json_=True)
        if r is None:
            continue
        d = r.json()
        body = d.get("body_html")
        if not body:
            skipped_paywall += 1
            continue
        text = html_to_text(BeautifulSoup(body, "lxml"))
        authors = [b["name"] for b in d.get("publishedBylines", []) if b.get("name")]
        title = d.get("title")
        recs[url] = record(org, url, title, norm_date(d.get("post_date")), authors, text, False)
    finalize(org, list(recs.values()), "substack archive API", note=f"{skipped_paywall} paywalled/empty posts skipped; includes Redwood's Substack (Buck/Ryan etc. cross-posts)")


# ---------- METR ----------
def metr():
    org = "metr"
    r = get("https://metr.org/feed.xml")
    soup = BeautifulSoup(r.content, "xml")
    recs = {}
    for it in soup.find_all("item"):
        u = it.find("link").text.strip().rstrip("/")
        if u == "https://metr.org":
            continue
        c = it.find("content:encoded")
        text = html_to_text(BeautifulSoup(c.text, "lxml")) if c else ""
        d = it.find("pubDate")
        au = [a.text.strip() for a in it.find_all("dc:creator")] or [a.text.strip() for a in it.find_all("author")]
        recs[u] = record(org, u, it.find("title").text.strip(), norm_date(d.text) if d else None, au, text, False)
    print(f"[{org}] {len(recs)} from feed", flush=True)
    items = [i for i in sm_items("https://metr.org/sitemap.xml", [r"https://metr\.org/(blog|notes|research)/[^/]+/?$"]) if i["url"] not in recs]
    print(f"[{org}] {len(items)} more from sitemap", flush=True)
    more = scrape_pages(org, items, existing={}, min_len=300)
    for d in more:
        recs[d["url"]] = d
    finalize(org, list(recs.values()), "rss + sitemap", note="feed has full content (/blog, /notes); sitemap gaps fetched as pages")


# ---------- generic sitemap orgs ----------
def apollo():
    run_sitemap("apollo", "https://www.apolloresearch.ai/sitemap.xml",
                [r"https://www\.apolloresearch\.ai/(blog|science|governance|monitoring)/[^/]+/?$"],
                filt=kw_filter(), note="/blog + /science + /governance + /monitoring item pages")


def arc():
    run_sitemap("arc", "https://www.alignment.org/sitemap-posts.xml", [r"https://www\.alignment\.org/blog/[^/]+/?$"],
                note="Ghost blog (alignment.org)")


def far():
    run_sitemap("far", "https://www.far.ai/sitemap.xml",
                [r"https://www\.far\.ai/(blog|research|newsletters)/[^/]+/?$"],
                filt=kw_filter(), min_len=150,
                note="/blog + /research (paper abstract pages, short) + /newsletters; far.ai redirects to www.far.ai")


def cais():
    run_sitemap("cais", "https://safe.ai/sitemap.xml", [r"https://safe\.ai/(blog|news|newsletter)/[^/]+/?$"],
                filt=kw_filter(), min_len=150, note="/blog + /news + /newsletter; AI Safety Newsletter lives on Substack (newsletter.safe.ai), covered by the newsletters job")


def epoch():
    items = []
    for sm, pats in [("https://epoch.ai/sitemap-publications-0.xml", [r"https://epoch\.ai/publications/[^/]+/?$"]),
                     ("https://epoch.ai/sitemap-pages-0.xml", [r"https://epoch\.ai/(gradient-updates|epoch-after-hours)/[^/]+/?$"]),
                     ("https://epoch.ai/sitemap-data-insights-0.xml", [r"https://epoch\.ai/data-insights/[^/]+/?$"])]:
        items += sm_items(sm, pats)
    run_sitemap("epoch", None, None, items=items, filt=kw_filter(), min_len=300,
                note="publications + gradient-updates + data-insights (+podcast pages); mostly forecasting/compute, so many flagged maybe_offtopic")


def palisade():
    run_sitemap("palisade", "https://palisaderesearch.org/sitemap.xml", [r"https://palisaderesearch\.org/(blog|research)/[^/]+/?$"],
                filt=kw_filter(), note="/blog + /research")


def goodfire():
    run_sitemap("goodfire", "https://www.goodfire.com/sitemap-0.xml", [r"https://www\.goodfire\.com/(blog|research)/[^/]+/?$"],
                filt=kw_filter(), note="goodfire.ai redirects to goodfire.com; /blog + /research")


def eleuther():
    org = "eleuther"
    kw = re.compile(r"\b(safety|alignment|aligned|interpretab\w*|mechanistic|steering|probes?|probing|sparse autoencoder\w*|SAEs?|"
                    r"ELK|eliciting latent|circuits?|lens|superposition|features?|reward hack\w*|sycophan\w*|oversight|"
                    r"weak-to-strong|deceptive|misalign\w*|risk|unlearning|backdoor\w*|toxicity|jailbreak\w*|concept erasure|LEACE)\b", re.I)

    def filt(it, title, text):
        n = len(kw.findall((title or "") + " " + text[:6000]))
        if n < 4:
            return None
        return topic_score(title, text)[0] < 1
    run_sitemap(org, "https://blog.eleuther.ai/sitemap.xml", [r"https://blog\.eleuther\.ai/[^/]+/?$"], exclude=r"/(categories|tags|page)\b",
                filt=filt, note="safety/interpretability posts only (keyword filter, >=4 hits); other EleutherAI posts (model releases, scaling) dropped")


def apart():
    run_sitemap("apart", "https://apartresearch.com/sitemap.xml", [r"https://apartresearch\.com/news/[^/]+/?$"],
                filt=kw_filter(), note="/news posts only; /sprints (2100 hackathon project pages) not scraped")


def aisi():
    run_sitemap("aisi", "https://www.aisi.gov.uk/sitemap.xml",
                [r"https://www\.aisi\.gov\.uk/(blog|research)/[^/]+/?$", r"https://www\.aisi\.gov\.uk/(frontier-ai-trends-report|research-agenda)/?$"],
                filt=kw_filter(), min_len=200, note="/blog + /research + trends report + research agenda")


def iaps():
    run_sitemap("iaps", "https://www.iaps.ai/sitemap.xml", [r"https://www\.iaps\.ai/(research|news)/[^/]+/?$"],
                filt=kw_filter(), min_len=200, note="/research + /news (summary pages; full reports are PDFs, not downloaded)")


def forethought():
    run_sitemap("forethought", "https://www.forethought.org/sitemap.xml", [r"https://www\.forethought\.org/research/[^/]+/?$"],
                filt=kw_filter(), min_len=300, note="/research (includes podcast/newsletter/essay entries)")


def timaeus():
    org = "timaeus"
    base = "https://timaeus.co"
    items = []
    try:
        for u, lm in sitemap_urls(base + "/sitemap-index.xml"):
            if re.match(r"https://timaeus\.co/(research|blog|updates)/[^/]+/?$", u):
                items.append({"url": u.rstrip("/")})
    except Exception as e:
        print("sitemap failed", e)
    if not items:
        r = get(base + "/research")
        soup = BeautifulSoup(r.text, "lxml")
        seen = set()
        for a in soup.find_all("a", href=True):
            h = urljoin(base + "/", a["href"]).split("#")[0].rstrip("/")
            if re.match(r"https://timaeus\.co/research/[^/]+$", h) and h not in seen:
                seen.add(h)
                items.append({"url": h})
    run_sitemap(org, None, None, items=items, filt=kw_filter(), note="/research")


# ---------- WordPress via wp-json ----------
def wp_fetch(org, base, rtype="posts", filt=None, per_page=100, extra="", min_len=150):
    recs = dict(load_existing(org))
    page = 1
    while True:
        r = get(f"{base}/wp-json/wp/v2/{rtype}?per_page={per_page}&page={page}&_embed=author{extra}", json_=True)
        if r is None:
            break
        arr = r.json()
        if not isinstance(arr, list) or not arr:
            break
        for p in arr:
            url = p["link"].split("#")[0].rstrip("/")
            title = BeautifulSoup(p["title"]["rendered"], "lxml").get_text(" ", strip=True)
            text = html_to_text(BeautifulSoup(p["content"]["rendered"], "lxml"))
            if len(text) < min_len:
                continue
            au = [a.get("name") for a in p.get("_embedded", {}).get("author", []) if isinstance(a, dict) and a.get("name")]
            it = {"url": url}
            v = False if filt is None else filt(it, title, text)
            if v is None:
                continue
            recs[url] = record(org, url, title, norm_date(p.get("date_gmt") or p.get("date")), au, text, v)
        tp = int(r.headers.get("X-WP-TotalPages", 1))
        print(f"  [{org}] {rtype} page {page}/{tp}", flush=True)
        if page >= tp:
            break
        page += 1
    return recs


def miri():
    org = "miri"
    recs = wp_fetch(org, "https://intelligence.org", filt=lambda it, t, x: (True if re.search(r"newsletter", t, re.I) else kw_filter()(it, t, x)))
    finalize(org, list(recs.values()), "wp-json", note="WordPress REST API (crawl-delay 10 respected); newsletters/news flagged maybe_offtopic")


def aiimpacts():
    org = "aiimpacts"
    recs = wp_fetch(org, "https://aiimpacts.org", filt=kw_filter())
    finalize(org, list(recs.values()), "wp-json", note="blog posts only; the AI Impacts wiki (wiki.aiimpacts.org) is not included")


def cset():
    org = "cset"
    f = kw_filter(min_hits=3, drop=True, strong_for_keep=3)
    recs = {}
    for rtype in ["document", "posts"]:
        try:
            recs.update(wp_fetch(org, "https://cset.georgetown.edu", rtype=rtype, filt=f, min_len=300))
        except Exception as e:
            print("cset", rtype, "error", e)
    finalize(org, list(recs.values()), "wp-json", note="documents (publications/blog) + posts (articles), kept only if AI-safety/risk/governance keyword-dense (>=3 strong hits)")


# ---------- GovAI (Webflow, crawl) ----------
def governance():
    org = "govai"
    base = "https://www.governance.ai"
    items, seen = [], set()
    for listing, pat in [("/blog", r"^/post/"), ("/research", r"^/research-paper/"), ("/analysis", r"^/(analysis|post)/")]:
        page = 1
        while page <= 15:
            u = f"{base}{listing}" if page == 1 else f"{base}{listing}?2130c8d6_page={page}"
            r = get(u)
            if r is None:
                break
            soup = BeautifulSoup(r.text, "lxml")
            new = 0
            for a in soup.find_all("a", href=True):
                h = a["href"].split("#")[0].split("?")[0]
                if re.match(pat, h):
                    uu = urljoin(base, h).rstrip("/")
                    if uu not in seen:
                        seen.add(uu)
                        items.append({"url": uu})
                        new += 1
            pager = soup.find("a", href=re.compile(r"_page=%d" % (page + 1)))
            print(f"  [{org}] {listing} page {page}: +{new}", flush=True)
            if not pager or new == 0:
                break
            page += 1
    print(f"[{org}] {len(items)} candidate urls", flush=True)
    recs = scrape_pages(org, items, filt=kw_filter(), min_len=150)
    finalize(org, recs, "crawl (listing pagination)", note="/post (blog) + /research-paper + /analysis; research-paper pages are abstract-length")


if __name__ == "__main__":
    for o in sys.argv[1:]:
        globals()["governance" if o == "govai" else o]()
