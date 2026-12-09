"""Build data/raw/alignment_newsletter/summaries.jsonl from the public AN database.
Inputs (the public database, saved in data/raw/alignment_newsletter/): an_db.csv (computed values) and an_db.xlsx
(title-cell hyperlinks).
Issue dates come from the Alignment Forum scrape (posts titled "[AN #n]" or "The Alignment Newsletter #n").
Run via: uv run python scripts/scrape/newsletter_summaries.py
"""
import csv, json, re, collections, datetime, hashlib
import openpyxl

from field_overview.data import need

need("data/raw/alignment_newsletter/an_db.csv", "data/raw/alignment_newsletter/an_db.xlsx",
     "data/raw/alignmentforum/posts.jsonl")

csv.field_size_limit(10**9)
D = 'data/raw/'
rows = list(csv.DictReader(open(D+'alignment_newsletter/an_db.csv', encoding='utf-8')))
ws = openpyxl.load_workbook(D+'alignment_newsletter/an_db.xlsx').active
links = []
for r in ws.iter_rows(min_row=2, min_col=3, max_col=3):
    c = r[0]
    links.append(c.hyperlink.target if c.hyperlink else None)
# row alignment check against formula text
mism = 0
for i, r in enumerate(ws.iter_rows(min_row=2, min_col=3, max_col=3)):
    if i >= len(rows): break
    v = str(r[0].value or '')
    t = rows[i]['Title']
    if t and t[:15].replace('"', '""') not in v and t[:15] not in v:
        mism += 1; print(i, repr(t[:40]), repr(v[-80:]))
print('rows', len(rows), 'link rows', len(links), 'title misalignments', mism)
assert mism < 5

dates = {}
for l in open(D+'alignmentforum/posts.jsonl'):
    d = json.loads(l)
    m = re.match(r'\[AN #(\d+)\]', d.get('title', '')) or re.match(r'(?:The )?Alignment Newsletter #(\d+)', d.get('title', ''))
    if m: dates[int(m.group(1))] = (d['date'][:10], d['url'])

def clean(t):
    t = re.sub(r'<@(.*?)@>\(@.*?@\)', r'\1', t, flags=re.S)  # AN-internal cross refs
    t = re.sub(r'<@(.*?)@>', r'\1', t, flags=re.S)
    return t.strip()

out, skipped = [], collections.Counter()
for i, x in enumerate(rows):
    if not x['Summary'].strip():
        skipped['no_summary'] += 1; continue
    m = re.fullmatch(r'AN #(\d+)', x['Email'].strip())
    if not m:
        skipped['no_AN_issue'] += 1; continue
    n = int(m.group(1))
    url = links[i] if i < len(links) else None
    authors = [a.strip().rstrip('*').strip() for a in re.split(r',| and ', x['Authors']) if a.strip()] if x['Authors'] else []
    out.append({
        'id': f'an:AN{n}:{i+2}', 'source': 'alignment_newsletter',
        'title': x['Title'].strip(), 'url': url,
        'summary_text': clean(x['Summary']), 'opinion_text': clean(x['My opinion']),
        'summarizer': x['Summarizer'].strip() or None,
        'newsletter_issue': n, 'date': dates.get(n, (None,))[0],
        'newsletter_url': dates.get(n, (None, None))[1],
        'authors': authors, 'category': x['Category'].strip(),
        'highlight': x['Highlight?'].strip() == 'Highlight',
        'venue': x['Venue'].strip() or None, 'year': x['Year'].strip() or None,
        'prerequisites': x['Prerequisites'].strip() or None,
    })
with open(D+'alignment_newsletter/summaries.jsonl', 'w') as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False)+'\n')
ds = sorted(o['date'] for o in out if o['date'])
iss = sorted({o['newsletter_issue'] for o in out})
meta = {
 'scraped_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'method': 'Primary: public AN database Google Sheet (id 1PwWbWZ6FPqAgZWOoOcXM8N_tUCuxpEyMbN1NYYC02aM, linked from rohinshah.com/alignment-newsletter/), downloaded via /export?format=csv (values) and ?format=xlsx (title-cell hyperlinks = URL of summarised work). Issue dates joined from AF scrape of "[AN #n]"/"The Alignment Newsletter #n" posts. Fallback (splitting AF issues) not needed.',
 'n_database_rows': len(rows), 'n_summaries': len(out), 'skipped': dict(skipped),
 'n_with_url': sum(1 for o in out if o['url']), 'n_with_authors': sum(1 for o in out if o['authors']),
 'n_with_opinion': sum(1 for o in out if o['opinion_text']), 'n_with_date': len(ds),
 'issues_covered': [iss[0], iss[-1]], 'n_issues': len(iss),
 'issues_without_date': [n for n in iss if n not in dates],
 'date_range': [ds[0], ds[-1]] if ds else None,
 'summarizers': dict(collections.Counter(o['summarizer'] for o in out)),
 'notes': 'Database rows without a Summary (items only listed, e.g. Recon issues) are skipped. AN-internal markup <@text@>(@ref@) reduced to text; markdown links otherwise kept. Authors split on commas, trailing * (equal contribution) removed. Raw files an_db.csv/an_db.xlsx kept alongside.',
}
json.dump(meta, open(D+'alignment_newsletter/meta.json', 'w'), indent=2)
print(json.dumps(meta, indent=1)[:1800])
