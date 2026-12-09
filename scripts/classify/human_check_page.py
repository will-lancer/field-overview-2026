#!/usr/bin/env python3
"""Blind human check of the Opus labels: 40 random items from the 960-item validation sample, shown without
Jev scores or Opus labels. Writes data/annotations/classifier_check/human_check.html (labels are saved in the browser and exported
as CSV) and data/annotations/classifier_check/human_check_items.json (which items were drawn).
Usage: python3 scripts/classify/human_check_page.py            (the 40-item check)
       python3 scripts/classify/human_check_page.py recheck    (re-look at the disagreements, unsures and blanks of the first pass,
                                                       with the full item text; writes human_recheck.html)"""
import glob
import html
import json
import random
import sys

from field_overview import jev  # noqa: E402

from field_overview.data import need

need("data/annotations/classifier_check/key.jsonl", "data/annotations/classifier_check/batches/",
     "data/annotations/classifier_check/labels_opus/")

V = "data/annotations/classifier_check/"
key = {k["item"]: k for k in map(json.loads, open(V + "key.jsonl"))}
items = {}
for f in sorted(glob.glob(V + "batches/*.jsonl")):
    for l in open(f):
        r = json.loads(l); items[r["item"]] = r
RECHECK = sys.argv[1:] == ["recheck"]
if RECHECK:
    import csv
    opus = {r["item"]: r["label"] for f in glob.glob(V + "labels_opus/*.csv") for r in csv.DictReader(open(f))}
    first = {r["item"]: r["label"] for r in csv.DictReader(open(V + "human_check_labels.csv"))}
    pick = sorted(i for i, v in first.items() if v != opus[i])
    NAME, CHARS, LSKEY = "human_recheck", 3000, "human_recheck_v1"
    HEAD = f"Second look: {len(pick)} items"
    LEDE = (f"The {len(pick)} items from the first pass where your label differed from Opus's, or that you marked unsure "
            "or skipped. Still blind. This time each item shows the full text Opus and Jev saw (the abstract for papers, "
            "the first 3,000 characters for posts).")
else:
    pick = sorted(random.Random(20261204).sample(sorted(items), 40))
    json.dump(pick, open(V + "human_check_items.json", "w"))
    NAME, CHARS, LSKEY = "human_check", 1500, "human_check_v1"
    HEAD = "Human check of the Opus labels: 40 items"
    LEDE = "A random 40 of the 960 validation items."
N = len(pick)


def url(k):
    s, i = k["source"], k["id"]
    if s in ("arxiv", "kirchner_l0"): return f"https://arxiv.org/abs/{i}"
    if s == "lesswrong": return f"https://www.lesswrong.com/posts/{i}"
    return i


crit = jev.QUESTION_V1["criteria"]
cards = []
for n, it in enumerate(pick, 1):
    r, k = items[it], key[it]
    cards.append(f"""<div class=card id={it}><div class=hd><span class=n>{n}.</span> <a href="{html.escape(url(k))}" target=_blank>{html.escape(r['title'] or '(untitled)')}</a></div>
<div class=body>{html.escape(r['text'][:CHARS])}{'…' if len(r['text']) > CHARS else ''}</div>
<div class=row><label><input type=radio name={it} value=in> in</label><label><input type=radio name={it} value=out> out</label><label><input type=radio name={it} value=unsure> unsure</label></div></div>""")

page = f"""<!doctype html><html><head><meta charset=utf-8><title>Human check of the Opus labels</title>
<style>
body{{font:15px/1.5 -apple-system,system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1a1a1a;background:#fafaf8}}
h1{{font-size:1.4rem}} .lede{{color:#555}} .card{{background:#fff;border:1px solid #e3e3e0;border-radius:8px;padding:1rem 1.1rem;margin:1rem 0}}
.card.done{{border-color:#a9cbea;background:#f6fafd}} .card{{display:none}} .card.cur{{display:block}}
.keys{{font-size:13px;color:#777}} kbd{{border:1px solid #ccc;border-bottom-width:2px;border-radius:3px;padding:0 .3em;font-size:12px;background:#fff}}
.hd{{font-weight:600;margin-bottom:.4rem}} .n{{display:inline-block;min-width:1.8em;color:#888}}
.hd a{{color:#1a4fa0;text-decoration:none}} .hd a:hover{{text-decoration:underline}}
.body{{font-size:13.5px;color:#444;border-left:3px solid #eee;padding-left:.7rem;white-space:pre-wrap}}
.row{{margin-top:.6rem;display:flex;gap:1.4rem;font-size:15px}} .rub{{font-size:13.5px;background:#fff;border:1px solid #e3e3e0;border-radius:8px;padding:.6rem 1rem}}
#bar{{position:sticky;top:0;background:#fafaf8;padding:.5rem 0;border-bottom:1px solid #e3e3e0;font-size:14px;color:#555}}
button{{font-size:15px;padding:.5rem 1rem;margin-top:1rem}} textarea{{width:100%;height:8em;margin-top:.5rem;font-family:ui-monospace,monospace;font-size:12px}}
</style></head><body>
<h1>{HEAD}</h1>
<p class=lede>{LEDE} Jev scores and Opus labels are hidden. Press <kbd>y</kbd> (in) or <kbd>n</kbd> (out) by the rubric below (the same one Opus used) and it moves to the next item; <kbd>u</kbd> = unsure (use sparingly), <kbd>←</kbd>/<kbd>→</kbd> = back/forward. Answers save in this browser as you go. When you're done, press the button at the bottom and paste the CSV back into chat. Titles link to the original.</p>
<details class=rub open><summary><b>Rubric:</b> “This paper or post is AI alignment / AI safety research.”</summary>
<p><b>In:</b> {html.escape(crit['true'])}</p><p><b>Out:</b> {html.escape(crit['false'])} Also out: news roundups, newsletters, announcements and community posts.</p></details>
<div id=bar>item <span id=pos>1</span> of {N} · <span id=cnt>0</span> done · <span class=keys><kbd>y</kbd> in <kbd>n</kbd> out <kbd>u</kbd> unsure <kbd>←</kbd> <kbd>→</kbd></span></div>
{''.join(cards)}
<button onclick=exp()>Export CSV</button><textarea id=out readonly></textarea>
<script>
const K='{LSKEY}';const S=JSON.parse(localStorage.getItem(K)||'{{}}');
function upd(){{let c=0;document.querySelectorAll('.card').forEach(d=>{{const v=S[d.id];d.classList.toggle('done',!!v);if(v)c++;}});document.getElementById('cnt').textContent=c;}}
document.querySelectorAll('input[type=radio]').forEach(i=>{{if(S[i.name]===i.value)i.checked=true;i.onchange=()=>{{S[i.name]=i.value;localStorage.setItem(K,JSON.stringify(S));upd();}};}});
function exp(){{const ids=[...document.querySelectorAll('.card')].map(d=>d.id);const t='item,label\\n'+ids.map(i=>i+','+(S[i]||'')).join('\\n');const o=document.getElementById('out');o.value=t;o.select();navigator.clipboard&&navigator.clipboard.writeText(t);}}
let cur=0;const cards=[...document.querySelectorAll('.card')];
function show(i){{cur=Math.max(0,Math.min(cards.length-1,i));cards.forEach((d,j)=>d.classList.toggle('cur',j===cur));document.getElementById('pos').textContent=cur+1;}}
function mark(v){{const id=cards[cur].id;S[id]=v;localStorage.setItem(K,JSON.stringify(S));const r=cards[cur].querySelector('input[value='+v+']');if(r)r.checked=true;upd();
  if(cur<cards.length-1)show(cur+1);else exp();}}
document.addEventListener('keydown',e=>{{if(e.metaKey||e.ctrlKey||e.target.tagName==='TEXTAREA')return;const k=e.key.toLowerCase();
  if(k==='y')mark('in');else if(k==='n')mark('out');else if(k==='u')mark('unsure');else if(k==='arrowleft')show(cur-1);else if(k==='arrowright')show(cur+1);}});
const first=cards.findIndex(d=>!S[d.id]);show(first<0?0:first);upd();
</script></body></html>"""
open(V + NAME + ".html", "w").write(page)
print("wrote", V + NAME + ".html", N, "items")
