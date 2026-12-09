#!/usr/bin/env python3
"""Interactive 3D map of the headline corpus, coloured by k-means k = 9, with a clickable key.
Usage: uv run python scripts/analysis/explorer3d_k9.py
Output: figures/explorer_3d_k9.html (self-contained: plotly is inlined, so it works offline).
Numbers and colours from src/field_overview/areas.py, as in every other figure."""
import collections
import gzip
import html
import json
import pathlib

import numpy as np
import plotly.graph_objects as go

from field_overview.data import need

need("data/intermediate/embeddings/embed_input.jsonl.gz", "data/intermediate/corpus/corpus.jsonl",
     "data/intermediate/embeddings/maps_main_jasper.json", "data/intermediate/corpus/excluded_from_counts.json",
     "data/annotations/area_names.json")

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

order = [json.loads(l)["uid"] for l in gzip.open("data/intermediate/embeddings/embed_input.jsonl.gz", "rt")]
rows = {}
for l in open("data/intermediate/corpus/corpus.jsonl"):
    r = json.loads(l)
    if r["in_main"]:
        rows[r["uid"]] = r
J = [u for u in order if u in rows]
R = [rows[u] for u in J]
M = json.load(open("data/intermediate/embeddings/maps_main_jasper.json"))
XYZ = np.array(M["umap3d"])
EXC = set(json.load(open("data/intermediate/corpus/excluded_from_counts.json"))["in_main"])
CNT = np.array([u not in EXC for u in J])  # excluded items (duplicates, post-cutoff) are not drawn on the map either
from field_overview.areas import k9, ORD9 as ORD, NUM, COL  # noqa: E402  same numbers and colours everywhere
assert len(k9) == len(J)
LAB = json.load(open("data/annotations/area_names.json"))
L9 = {int(k): v for k, v in LAB["9"].items()}

fig = go.Figure()
for c in ORD:
    idx = np.where((k9 == c) & CNT)[0]
    hover = [f"<b>{html.escape((R[i]['title'] or '')[:110])}</b><br>"
             f"{html.escape(', '.join((R[i]['authors'] or [])[:4]))}{' et al.' if len(R[i]['authors'] or []) > 4 else ''}"
             f"<br>{R[i]['source']} · {R[i]['year']} · {NUM[c]}. {html.escape(L9[c]['label'])}" for i in idx]
    fig.add_trace(go.Scatter3d(
        x=XYZ[idx, 0], y=XYZ[idx, 1], z=XYZ[idx, 2], mode="markers", name=f"{NUM[c]}. {L9[c]['label']}",
        marker=dict(size=1.8, color=COL[c], opacity=0.75), text=hover, hoverinfo="text",
        customdata=[R[i]["url"] for i in idx]))
# number labels at cluster medians
cen = np.array([np.median(XYZ[(k9 == c) & CNT], 0) for c in ORD])
fig.add_trace(go.Scatter3d(x=cen[:, 0], y=cen[:, 1], z=cen[:, 2], mode="text", text=[f"<b>{NUM[c]}</b>" for c in ORD],
                           textfont=dict(size=18, color="#191919"), hoverinfo="skip", name="numbers",
                           showlegend=False))
ax = dict(visible=False, showbackground=False)
fig.update_layout(scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="data"), showlegend=False,
                  margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#ffffff",
                  hoverlabel=dict(bgcolor="white", font_size=12, bordercolor="#c2c2c2"))
plot = fig.to_html(full_html=False, include_plotlyjs=True, div_id="map",
                   config={"displaylogo": False, "scrollZoom": True, "responsive": True})

key_rows = []
for c in ORD:
    key_rows.append(
        f'<button class="row" data-trace="{ORD.index(c)}"><span class="sw" style="background:{COL[c]}"></span>'
        f'<span class="num">{NUM[c]}</span><span class="txt"><b>{html.escape(L9[c]["label"])}</b> '
        f'<span class="n">{((k9 == c) & CNT).sum():,}</span><br><span class="sum">{html.escape(L9[c]["summary"])}</span></span></button>')

page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI safety research, 2026 — 3D map (k = 9)</title>
<style>
html,body{{margin:0;height:100%;font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;background:#fff}}
.wrap{{display:flex;height:100vh}} .plot{{flex:1;min-width:0;position:relative;overflow:hidden}} .plot>div:first-child{{height:100%}} #map{{width:100%;height:100%}}
.plot .hint{{position:absolute;left:16px;bottom:12px;font-size:12px;color:#666;background:rgba(255,255,255,.85);padding:4px 8px;border-radius:6px}}
aside{{width:380px;border-left:1px solid #e7e7e7;overflow-y:auto;padding:16px 16px 24px;box-sizing:border-box;background:#f9f9f9}}
h1{{font-size:16px;margin:0 0 4px}} p.sub{{font-size:12px;color:#666;margin:0 0 12px;line-height:1.4}}
.fam{{font-size:12px;font-weight:700;margin:14px 0 4px;text-transform:none}}
.row{{all:unset;box-sizing:border-box;display:flex;gap:8px;align-items:flex-start;width:100%;padding:6px 8px;border-radius:6px;cursor:pointer;font-size:13px;line-height:1.35}}
.row:hover{{background:#efefef}} .row.off{{opacity:.35}} .row:focus-visible{{outline:2px solid #2370cd}}
.sw{{flex:none;width:14px;height:14px;border-radius:3px;margin-top:2px;box-shadow:0 0 0 1px rgba(11,11,11,.1)}}
.num{{flex:none;width:16px;font-weight:700;text-align:right;font-variant-numeric:tabular-nums}}
.n{{color:#666;font-weight:400;font-variant-numeric:tabular-nums;font-size:12px}} .sum{{color:#666;font-size:12px}}
.btns{{display:flex;gap:8px;margin:8px 0 4px}} .btns button{{font:inherit;font-size:12px;padding:4px 10px;border:1px solid #c2c2c2;background:#fff;border-radius:6px;cursor:pointer}}
</style></head><body><div class="wrap"><div class="plot">{plot}
<div class="hint">Drag to rotate · scroll to zoom · right-drag to pan · hover a dot for its title · click a dot to open it</div></div>
<aside><h1>AI safety research, 2026 — 3D map</h1>
<p class="sub">{CNT.sum():,} items (headline Jev-only corpus; duplicates and post-cutoff items excluded), Jasper embeddings, UMAP 3D (n_neighbors 250), k-means k = 9.
Numbers and colours match every other figure (related areas share a hue). Click a row to hide or show it;
double-click to show only that area.</p>
<div class="btns"><button id="all">Show all</button><button id="none">Hide all</button></div>
{''.join(key_rows)}</aside></div>
<script>
const gd = document.getElementById('map');
const rows = [...document.querySelectorAll('.row')];
const N = rows.length;
let vis = Array(N).fill(true);
function apply() {{
  Plotly.restyle(gd, {{visible: vis.map(v => v ? true : 'legendonly')}}, [...Array(N).keys()]);
  rows.forEach((r, i) => r.classList.toggle('off', !vis[+r.dataset.trace]));
}}
let clickTimer = null;
rows.forEach(r => {{
  r.addEventListener('click', () => {{
    clearTimeout(clickTimer);
    clickTimer = setTimeout(() => {{ const t = +r.dataset.trace; vis[t] = !vis[t]; apply(); }}, 220);
  }});
  r.addEventListener('dblclick', () => {{
    clearTimeout(clickTimer);
    const t = +r.dataset.trace; vis = vis.map((_, i) => i === t); apply();
  }});
}});
document.getElementById('all').onclick = () => {{ vis.fill(true); apply(); }};
document.getElementById('none').onclick = () => {{ vis.fill(false); apply(); }};
gd.on('plotly_click', e => {{ const u = e.points[0].customdata; if (u) window.open(u, '_blank', 'noopener'); }});
</script></body></html>"""
pathlib.Path("figures/explorer_3d_k9.html").write_text(page)
print("wrote figures/explorer_3d_k9.html", f"{pathlib.Path('figures/explorer_3d_k9.html').stat().st_size / 1e6:.1f} MB")
