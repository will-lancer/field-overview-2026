"""Scrape 80,000 Hours podcast episodes (with transcripts) and articles/profiles via sitemaps.
Run: uv run --python 3.12 --with beautifulsoup4 --with lxml nice -n 10 python3 -I scripts/scrape/eightyk_scrape.py [--limit N]
Resumable: already-fetched URLs (in the output jsonl) are skipped. Stops on 403/429/captcha.
Sitemap XML files are cached in data/raw/80000hours/sitemaps/ (fetched by hand with curl, same UA).
"""
import re, json, sys, time, os, urllib.request, urllib.error, html
from bs4 import BeautifulSoup
OUT = 'data/raw/80000hours/'
UA = 'field-overview-2026 research scraper'
DELAY = 1.2
LIMIT = int(sys.argv[sys.argv.index('--limit')+1]) if '--limit' in sys.argv else None
_last = [0.0]

class Blocked(Exception): pass

def get(url):
    w = DELAY - (time.time() - _last[0])
    if w > 0: time.sleep(w)
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    for attempt in range(3):
        try:
            _last[0] = time.time()
            with urllib.request.urlopen(req, timeout=45) as r:
                body = r.read().decode('utf-8', 'replace')
                final = r.geturl()
            if re.search(r'captcha|cf-chl|Just a moment|Attention Required', body[:4000], re.I):
                raise Blocked(f'bot check on {url}')
            return body, final
        except urllib.error.HTTPError as e:
            if e.code in (403, 429, 503): raise Blocked(f'HTTP {e.code} on {url}')
            if e.code == 404: return None, url
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * (attempt + 1))
    return None, url

def sitemap_urls(name):
    x = open(OUT + f'sitemaps/{name}-sitemap.xml').read()
    return [(m.group(1), (m.group(2) or '')[:10]) for m in re.finditer(r'<loc>([^<]+)</loc>(?:\s*<lastmod>([^<]*)</lastmod>)?', x)]

AI_RE = re.compile(r'\bAIs?\b|\bAGI\b|alignment|machine learning|artificial intelligence|\bLLMs?\b|superintelligen|neural net|deep learning|language model|OpenAI|Anthropic|DeepMind|\bGPT|transformative AI|\bML\b', re.I if False else 0)
AI_RE_I = re.compile(r'alignment|machine learning|artificial intelligence|superintelligen|neural net|deep learning|language model|openai|anthropic|deepmind|\bAGI\b|\bAIs?\b|\bLLMs?\b', re.I)
def ai_related(*parts):
    t = ' '.join(p for p in parts if p)
    # case-sensitive for bare "AI" to avoid matching the word "ai" in other languages/names
    return bool(AI_RE_I.search(t.replace('-', ' ')))

SKIP_CLASS = re.compile(r'toc|share|newsletter|breadcrumb|related|advice-banner|donate|cta', re.I)
STOP_HEAD = re.compile(r'^(Join our newsletter|Get 1-1 advice|Want to get involved|Get involved|Related episodes|Learn more about)', re.I)

def ldjson(s):
    out = []
    for sc in s.find_all('script', type='application/ld+json'):
        try: j = json.loads(sc.string or '')
        except Exception: continue
        out += j.get('@graph', [j]) if isinstance(j, dict) else j
    return out

def blocks(root, stop_at_headings=True):
    parts = []
    for el in root.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'li', 'blockquote']):
        if el.find_parent(['nav', 'form', 'aside', 'footer', 'script', 'style']): continue
        anc = [a for a in el.parents if a.get('class')]
        if any(SKIP_CLASS.search(' '.join(a.get('class'))) for a in anc[:6]) and el.name != 'p': continue
        if el.name == 'li' and el.find(['p']): continue
        if el.name == 'blockquote' and el.find('p'): continue
        if el.name == 'p' and el.find_parent('blockquote') is None and el.find_parent('li'): continue
        t = el.get_text(' ', strip=True)
        if not t: continue
        if el.name in ('h1', 'h2') and STOP_HEAD.match(t) and stop_at_headings: break
        if el.name.startswith('h'): t = '\n' + '#' * int(el.name[1]) + ' ' + t
        elif el.name == 'li': t = '- ' + t
        parts.append(t)
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(parts)).strip()

def parse_meta(s, url):
    g = ldjson(s)
    d = {}
    for n in g:
        t = n.get('@type')
        ts = t if isinstance(t, list) else [t]
        if 'PodcastEpisode' in ts or 'Article' in ts or 'WebPage' in ts:
            for k in ('datePublished', 'dateModified', 'description', 'headline', 'author', 'articleSection', 'wordCount', 'name'):
                if k in n and k not in d: d[k] = n[k]
    return d

def authors_of(a):
    if not a: return []
    if isinstance(a, dict): a = [a]
    return [x.get('name') if isinstance(x, dict) else str(x) for x in a if x]

def title_of(s, d):
    h1 = s.find('h1')
    t = h1.get_text(' ', strip=True) if h1 else (d.get('headline') or d.get('name') or '')
    return re.sub(r'\s*\|\s*80,000 Hours$', '', t).replace('\xa0', ' ').strip()

def parse_podcast(body, url, lastmod):
    s = BeautifulSoup(body, 'lxml')
    d = parse_meta(s, url)
    title = title_of(s, d)
    m = re.match(r'#(\d+)\s*[–-]\s*(.*)', title)
    num = int(m.group(1)) if m else None
    clean_title = m.group(2) if m else title
    tr = None
    for h in s.find_all('h2'):
        if h.get_text(strip=True) == 'Transcript':
            tr = h.parent; break
    text = blocks(tr, False) if tr else ''
    text = re.sub(r'^## Transcript\s*', '', text)
    text = re.sub(r'^Table of Contents\s*', '', text)
    text = re.sub(r'\n?#+ Table of Contents.*?(?=\n#+ )', '', text, count=1, flags=re.S)
    byline = ''
    for p in s.find_all(string=re.compile(r'^\s*By ')):
        byline = p.strip(); break
    hosts = re.findall(r'[A-Z][a-z]+(?: [A-Z][a-z]+)+', re.sub(r'^By ', '', byline.split('·')[0])) if byline else []
    # guests: heuristic from title "<Name(s)> on/and/– ..." (only for non-compilation titles)
    gm = re.match(r"^((?:[A-Z][\w.'’-]+(?:\s+(?:de|van|von|Mc|Mac|[A-Z][\w.'’-]+))*)(?:(?:,|\s+and)\s+[A-Z][\w.'’ -]+?)*)\s+(?:on|–|—|about|and what)\s", clean_title)
    guests = [g.strip() for g in re.split(r',|\s+and\s+', gm.group(1)) if g.strip()] if gm else []
    desc = d.get('description') or ''
    mt = s.find('meta', attrs={'name': 't3a:episode-description'})
    if mt and not desc: desc = mt.get('content', '')
    return {
        'id': url, 'source': '80000hours', 'kind': 'podcast', 'title': clean_title, 'url': url,
        'date': (d.get('datePublished') or lastmod or '')[:10] or None,
        'guests_or_authors': guests, 'hosts': hosts, 'episode_number': num,
        'description': html.unescape(desc), 'text': text, 'n_words': len(text.split()),
        'date_modified': (d.get('dateModified') or '')[:10] or None,
        'ai_related': ai_related(clean_title, desc),
        'guests_heuristic': True,
    }

def parse_article(body, url, lastmod, atype):
    s = BeautifulSoup(body, 'lxml')
    d = parse_meta(s, url)
    title = title_of(s, d)
    main = s.find('main') or s
    text = blocks(main)
    desc = d.get('description') or ''
    mt = s.find('meta', attrs={'name': 'description'})
    if mt and not desc: desc = mt.get('content', '')
    secs = d.get('articleSection') or []
    return {
        'id': url, 'source': '80000hours', 'kind': 'article', 'article_type': atype, 'title': title, 'url': url,
        'date': (d.get('datePublished') or lastmod or '')[:10] or None,
        'date_modified': (d.get('dateModified') or lastmod or '')[:10] or None,
        'guests_or_authors': authors_of(d.get('author')), 'description': html.unescape(desc),
        'sections': secs, 'text': text, 'n_words': len(text.split()),
        'ai_related': ai_related(title, desc, url.rsplit('/', 2)[-2], ' '.join(secs) if isinstance(secs, list) else str(secs)),
    }

def run(kind, items, path, parse):
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)['id'] for l in open(path)}
    todo = [(u, lm, a) for (u, lm, a) in items if u not in done]
    if LIMIT: todo = todo[:LIMIT]
    print(kind, 'total', len(items), 'todo', len(todo), flush=True)
    failed = []
    with open(path, 'a') as f:
        for i, (u, lm, a) in enumerate(todo):
            try:
                body, final = get(u)
            except Blocked as e:
                print('BLOCKED, stopping:', e, flush=True); sys.exit(2)
            if body is None:
                failed.append(u); print('fail', u, flush=True); continue
            try:
                o = parse(body, u, lm, a)
            except Exception as e:
                failed.append(u); print('parse error', u, e, flush=True); continue
            if final.rstrip('/') != u.rstrip('/'): o['redirected_to'] = final
            f.write(json.dumps(o, ensure_ascii=False) + '\n'); f.flush()
            if i % 25 == 0: print(i, u, o['n_words'], flush=True)
    return failed

if __name__ == '__main__':
    which = [a for a in sys.argv[1:] if a in ('podcast', 'articles')] or ['podcast', 'articles']
    failed = []
    if 'podcast' in which:
        items = [(u, lm, 'podcast') for u, lm in sitemap_urls('podcast') if re.search(r'/podcast/episodes/[^/]+/$', u)]
        items += [(u, lm, 'after_hours') for u, lm in sitemap_urls('podcast_after_hours') if re.search(r'/episodes/[^/]+/$', u)]
        failed += run('podcast', items, OUT + 'podcast.jsonl', lambda b, u, lm, a: dict(parse_podcast(b, u, lm), podcast_series='after_hours' if a == 'after_hours' else 'main'))
    if 'articles' in which:
        items = []
        for name, atype in [('problem_profile', 'problem_profile'), ('career_profile', 'career_review'), ('article', 'article'),
                            ('ai_career_guide_page', 'ai_career_guide'), ('careerguidepage', 'career_guide'), ('skill_set', 'skill_set')]:
            items += [(u, lm, atype) for u, lm in sitemap_urls(name) if not u.rstrip('/').endswith(('problem-profiles', 'career-reviews', 'articles'))]
        # blog posts: only those whose slug looks AI-related
        items += [(u, lm, 'blog_post') for u, lm in sitemap_urls('post') if ai_related(u.rsplit('/', 2)[-2])]
        seen = set(); items = [x for x in items if not (x[0] in seen or seen.add(x[0]))]
        failed += run('articles', items, OUT + 'articles.jsonl', parse_article)
    json.dump(failed, open(OUT + 'failed_urls.json', 'w'))
    print('done; failed', len(failed))
