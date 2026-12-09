#!/usr/bin/env python3
"""Growth video, step 2: render the AlignedUMAP 3D slices (scripts/video/modal_aligned.py) to an MP4.

- Positions are interpolated (smoothstep) between half-year slices; each slice is Procrustes-aligned to the one before,
  so the cloud never jumps. Items appear on their publication date, flash in a stronger version of their area colour for ~0.4 s, then settle to their
  area colour (k = 9 main-dataset areas, same colours and numbers as the 3D explorer).
- Before the first slice (too few items for UMAP), items appear in their first-slice positions.
- Time is uneven: up to 2021 in ~3.5 s, 2021 to the cutoff in ~9.5 s, then one full 360-degree orbit (12 s). Night look: glowing points on a deep-blue sky.
- Camera: perspective, slow orbit (~110 degrees) with rising elevation; it pulls back as the field grows, framing the
  smoothed spread of the visible points.
Usage: uv run python scripts/video/render_video.py data/intermediate/video/aligned_f10.npz
Output: figures/video/growth_{tag}.mp4 (1920x1080, 30 fps)."""
import collections
import json
import os
import pathlib
import shutil
import subprocess
import sys

import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties as FP  # noqa: E402

SRC = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/intermediate/video/aligned_f10.npz")
THEME = sys.argv[2] if len(sys.argv) > 2 else "dark"  # "light" (white, like the HTML pages) or "dark"
TAG = SRC.stem.replace("aligned_", "") + "_" + THEME
FPS, W, H = 30, 1920, 1080
T_FAST, T_SLOW, T_ORBIT, SPLIT, T0 = 3.5, 9.5, 12.0, 2021.0, 2012.0  # growth, then one full orbit
if THEME == "light":
    BG, INK, INK2, FLASH, NUMC = "#ffffff", "#191919", "#666666", (0.1, 0.1, 0.1), "#000000"
else:
    BG, INK, INK2, FLASH, NUMC = "#0f1013", "#f2f2f2", "#9a9aa2", (1.0, 1.0, 1.0), "#f2f2f2"
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
AREA_COL = {1: "#257de0", 2: "#c2369b", 3: "#b8a4f7", 4: "#9bd14b", 5: "#ec4647", 6: "#38c6f4", 7: "#2fa84f", 8: "#f2a600", 9: "#ee7fac"}  # by area number; same as src/field_overview/areas.py. Shades of one hue were too close (user, 2026-12-03)

Z = np.load(SRC)
ends, labels, uids, dates = Z["ends"], Z["labels"], Z["uids"], Z["dates"]
P = [Z[f"s{k:02d}"].astype(np.float64) for k in range(len(ends))]
N = len(uids)


def dec(d):
    y, m, dd = (int(x) for x in str(d)[:10].split("-"))
    return y + (m - 1) / 12 + (dd - 1) / 365


tdate = np.array([dec(d) for d in dates])
tkey = np.array([dec(l) for l in labels])

# Procrustes-align each slice to the previous on shared items (rotation + uniform scale + translation)
for k in range(1, len(P)):
    a, b = P[k - 1], P[k][: len(P[k - 1])]
    ma, mb = a.mean(0), b.mean(0)
    U, s, Vt = np.linalg.svd((b - mb).T @ (a - ma))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    sc = s.sum() / ((b - mb) ** 2).sum()
    P[k] = (P[k] - mb) @ R * sc + ma

# orient: longest spread along x, second along z (screen vertical), shortest along y, so the cloud fills a wide frame
cF = P[-1].mean(0)
_, _, Vt = np.linalg.svd(P[-1] - cF, full_matrices=False)
Rot = np.stack([Vt[0], Vt[2], Vt[1]], 1)
P = [(p_ - cF) @ Rot for p_ in P]

# colours: main-dataset k = 9 areas, numbered as in the explorer
S = [json.loads(l) for l in open("data/intermediate/corpus/embedded_items.jsonl")]
J = [r["uid"] for r in S if r.get("in_main")]
KM = json.load(open("data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_main"]
k5, k9 = np.array(KM["5"]), np.array(KM["9"])
LAB = json.load(open("data/annotations/area_names.json"))
L9 = {int(k): v["label"] for k, v in LAB["9"].items()}
ORD5 = sorted(range(5), key=lambda c: -(k5 == c).sum())
FAM = {c: PAL[i] for i, c in enumerate(ORD5)}
parent = {c: collections.Counter(k5[k9 == c]).most_common(1)[0][0] for c in range(9)}
ORD9 = sorted(range(9), key=lambda c: (ORD5.index(parent[c]), -(k9 == c).sum()))
NUM = {c: i + 1 for i, c in enumerate(ORD9)}


def shade(hexcol, f):
    rgb = np.array(matplotlib.colors.to_rgb(hexcol))
    return rgb + (1 - rgb) * f if f > 0 else rgb * (1 + f)


SH = {1: [0.0], 2: [-0.25, 0.35], 3: [-0.3, 0.0, 0.4], 4: [-0.35, -0.1, 0.2, 0.45]}
COL = {}
for p in ORD5:
    for c, f in zip([c for c in ORD9 if parent[c] == p], SH[len([c for c in ORD9 if parent[c] == p])]):
        COL[c] = shade(FAM[p], f)
COL = {c: np.array(matplotlib.colors.to_rgb(AREA_COL[NUM[c]])) for c in ORD9}  # one distinct hue per area (src/field_overview/areas.py)
area = dict(zip(J, k9.tolist()))
lab = np.array([area[u] for u in uids])
base = np.array([COL[c] for c in lab])
# flash colour: a stronger version of the item's own area colour (more saturated; darker on white, brighter on dark)
_hsv = matplotlib.colors.rgb_to_hsv(base)
_hsv[:, 1] = np.clip(_hsv[:, 1] * 1.35, 0, 1)
_hsv[:, 2] = np.clip(_hsv[:, 2] * (0.8 if THEME == "light" else 1.25), 0, 1)
strong = matplotlib.colors.hsv_to_rgb(_hsv)

# ---------------------------------------------------------------- timeline: video time -> data time
TEND = tkey[-1]
nfr = int(round((T_FAST + T_SLOW + T_ORBIT) * FPS))
vt = np.arange(nfr) / FPS


def data_time(v):
    if v <= T_FAST:
        return T0 + (SPLIT - T0) * v / T_FAST
    if v <= T_FAST + T_SLOW:
        x = (v - T_FAST) / T_SLOW
        return SPLIT + (TEND - SPLIT) * x
    return TEND


tau = np.array([data_time(v) for v in vt])
# video time at which each item appears (for the flash)
appear_v = np.interp(np.maximum(tdate, T0), tau, vt)


def positions(t):
    """Interpolated (N, 3) positions at data time t. Items not yet in a slice sit at their last-slice position
    (they are invisible until their date anyway)."""
    pos = P[-1].copy()
    if t <= tkey[0]:
        pos[: ends[0]] = P[0]
        return pos
    k = min(int(np.searchsorted(tkey, t)) - 1, len(P) - 2)
    u = np.clip((t - tkey[k]) / (tkey[k + 1] - tkey[k]), 0, 1)
    u = u * u * (3 - 2 * u)
    nxt = P[k + 1]
    cur = nxt.copy()
    cur[: ends[k]] = P[k]  # items new in slice k+1 sit at their k+1 position
    pos[: len(nxt)] = (1 - u) * cur + u * nxt
    return pos


# ---------------------------------------------------------------- camera path (smoothed framing)
cen, rad = [], []
for t in tau:
    vis = tdate <= t
    pos = positions(t)[vis] if vis.sum() >= 5 else positions(t)[: max(5, int(vis.sum()))]
    c = (np.percentile(pos, 2, 0) + np.percentile(pos, 98, 0)) / 2  # centre of the extent, not the median
    cen.append(c)
    rad.append(np.percentile(np.linalg.norm(pos - c, axis=1), 95))
cen = gaussian_filter1d(np.array(cen), 30, axis=0, mode="nearest")
rad = np.maximum(np.array(rad), 0.5 * rad[-1])  # never frame tighter than half the final spread
rad = gaussian_filter1d(rad, 30, mode="nearest")
# camera: constant slow orbit while the field grows, then one smooth full turn (speed rises and falls back, no jerks)
TG = T_FAST + T_SLOW
prog = np.clip(vt / TG, 0, 1)
ease = prog * prog * (3 - 2 * prog)  # growth progress, used for zoom and elevation
W0 = 10.0  # degrees per second during growth
az = np.where(vt <= TG, W0 * vt, 0.0)
sv = np.clip(vt - TG, 0, T_ORBIT)
extra = 360 - W0 * T_ORBIT
az = np.where(vt > TG, W0 * TG + W0 * sv + extra * (sv / T_ORBIT - np.sin(2 * np.pi * sv / T_ORBIT) / (2 * np.pi)), az)
AZ = np.deg2rad(20 + az)
EL = np.deg2rad(14 + 14 * ease)
FOV = np.deg2rad(38)


def project(X, k):
    d = rad[k] * (1.2 + 0.43 * (1 - ease[k])) / np.tan(FOV / 2)  # wider early, settling close  # distance so the spread fills ~70-80% of the frame height
    eye = cen[k] + d * np.array([np.cos(EL[k]) * np.cos(AZ[k]), np.cos(EL[k]) * np.sin(AZ[k]), np.sin(EL[k])])
    f = cen[k] - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    up = np.cross(r, f)
    V = X - eye
    z = V @ f
    x, y = V @ r, V @ up
    s = 1 / np.tan(FOV / 2)
    return x * s / z, y * s / z, z / d


# ---------------------------------------------------------------- look: a night palette (Whistler's nocturnes, Pandora's spirit seeds)
# Points are light: drawn on black, then bloomed (soft glow at two radii) and added onto a deep-blue gradient sky.
# Type: Didot for the year and numerals, Bodoni 72 Oldstyle italic for the legend, Baskerville for numerals, Gill Sans Light in tracked capitals for small print
# (faces extracted from the macOS system collections into local/fonts/).
FD = pathlib.Path("local/fonts")
FONT = {k: FP(fname=str(FD / f"{v}.ttf")) for k, v in {"year": "Didot", "num": "Baskerville", "name": "Bodoni_72_Oldstyle_Book_Italic",
                                                     "caps": "Gill_Sans_Light", "numb": "Baskerville_SemiBold"}.items()}
IVORY, SLATE, MIST, NIGHT = "#f4ecdc", "#a9bccf", "#7e90a4", "#081120"


def track(s, n=1):  # letter-spacing for small capitals (hair spaces between letters)
    return (" " * n).join(s)


aspect = W / H
gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
cxp = (-0.3 + aspect) / (2 * aspect) * W  # the cloud's screen centre
r2 = ((gx - cxp) / (0.62 * H)) ** 2 + ((gy - 0.5 * H) / (0.55 * H)) ** 2
_edge, _core = np.array(matplotlib.colors.to_rgb("#04060b")), np.array(matplotlib.colors.to_rgb("#11263a"))
SKY = (_edge + (_core - _edge) * np.exp(-r2)[..., None]).astype(np.float32)
rng = np.random.default_rng(1)
GRAIN = rng.normal(0, 0.006, (H, W, 1)).astype(np.float32)
twf, twp = rng.uniform(0.15, 0.5, N), rng.uniform(0, 2 * np.pi, N)  # each point breathes slightly, out of phase


def bloom(a):
    """Two-radius glow of an (H, W, 3) light layer (blurred at reduced resolution for speed)."""
    acc = np.zeros_like(a)
    for f, sig, w in ((2, 3.0, 0.55), (4, 9.0, 0.45)):
        sm = a[::f, ::f]
        b = np.stack([gaussian_filter(sm[..., i], sig) for i in range(3)], -1)
        acc += w * np.repeat(np.repeat(b, f, 0), f, 1)[:H, :W]
    return acc


def canvas(transparent):
    fg = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="none" if transparent else "black")
    return fg, fg.add_axes([0, 0, 1, 1])


def grab(fg):
    fg.canvas.draw()
    return np.asarray(fg.canvas.buffer_rgba()).astype(np.float32) / 255


figL, axL = canvas(False)  # light layer: points and legend dots
figT, axT = canvas(True)  # type layer
# map-number badges: each area's median point per frame, smoothed over time (raw medians jump as papers arrive,
# which made the badges shake); a badge fades in over half a second once its area has enough points
BP, BA = np.zeros((nfr, 9, 3)), np.zeros((nfr, 9))
for k, t in enumerate(tau):
    vis = tdate <= t
    pos = positions(t)
    for c in range(9):
        m = vis & (lab == c)
        if m.sum() >= max(8, 0.01 * vis.sum()):
            BP[k, c], BA[k, c] = np.median(pos[m], 0), 1
for c in range(9):
    on = np.where(BA[:, c] > 0)[0]
    if not len(on):
        continue
    for k in range(nfr):  # hold the last known position through any gap
        if BA[k, c] == 0:
            BP[k, c] = BP[on[0], c] if k < on[0] else BP[k - 1, c]
    BP[:, c] = gaussian_filter1d(BP[:, c], 12, axis=0, mode="nearest")
    BA[:, c] = np.clip((np.arange(nfr) - on[0]) / 15, 0, 1)
# measure type once (pixels -> axis units: the frame is 2 units tall)
_r = figT.canvas.get_renderer()


def width(txt, fp, size):
    tt = figT.text(0, 0, txt, fontproperties=fp, fontsize=size)
    w = tt.get_window_extent(_r).width / (H / 2)
    tt.remove()
    return w


YEAR_W = width("2026", FONT["year"], 104)  # the rule under the year spans the year exactly
L9s = {c: L9[c].replace(" ", " \u200a") for c in L9}  # Bodoni italic sets words tight: widen word spaces
LX = aspect - 0.88
NAME_X = LX + 0.13
HEAD_W = NAME_X + max(width(L9s[c], FONT["name"], 17) for c in ORD9) - (LX - 0.02)
HEAD_SIZE = min(104, 100 * HEAD_W / width("Research areas", FONT["year"], 100))  # as large as the column allows
# legend: heading centred on the same line as the year; nine evenly spaced rows centred on the frame below it
YEAR_Y = 0.66
HEAD_Y = YEAR_Y + 0.012  # ink centres match (va="center" counts descender room differently for digits vs letters)
_top = 0.46
STEP = 2 * _top / 8
rows = [(c, _top - i * STEP) for i, c in enumerate(ORD9)]
out = pathlib.Path(f"figures/video/growth_{TAG}.mp4")
out.parent.mkdir(parents=True, exist_ok=True)
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "slow",
                       str(out)], stdin=subprocess.PIPE)
STILLS = {nfr // 2: "mid", int(TG * FPS) + 1: "end", nfr - 1: "orbit"}  # end: first frame with every item in
FR = ([int(TG * FPS) + 1 if v == "end" else int(v) for v in os.environ["PREVIEW"].split(",")]
      if os.environ.get("PREVIEW") else range(nfr))
# STILL_VIEWS="90:4,60:8" (with PREVIEW) re-renders each preview frame from other camera angles: azimuth turned by
# that many degrees (counterclockwise seen from above) at that elevation; for side-on stills.
VIEWS = [tuple(float(x) for x in v.split(":")) for v in os.environ["STILL_VIEWS"].split(",")] if os.environ.get("STILL_VIEWS") else [None]
for k, view in [(k, v) for k in FR for v in VIEWS]:  # PREVIEW=100,390 renders only those frames (stills), for quick looks
    t = tau[k]
    if view:
        AZ0, EL0 = AZ[k], EL[k]
        AZ[k], EL[k] = AZ0 + np.deg2rad(view[0]), np.deg2rad(view[1])
    for a in (axL, axT):
        a.clear()
        a.set_xlim(-aspect, aspect)
        a.set_ylim(-1, 1)
        a.axis("off")
    axL.set_facecolor("black")
    ph = vt[k]
    vis = np.where(tdate <= t)[0]
    if len(vis):
        X = positions(t)[vis]
        x, y, zd = project(X, k)
        age = vt[k] - appear_v[vis]
        flash = np.clip(1 - age / 0.6, 0, 1) ** 1.5
        breathe = 0.86 + 0.14 * np.sin(2 * np.pi * twf[vis] * vt[k] + twp[vis])
        col = (base[vis] * (1 - flash[:, None]) + strong[vis] * flash[:, None]) * breathe[:, None]
        col = np.clip(col * (1 + 0.6 * flash[:, None]), 0, 1)
        depth = np.clip(1.25 - 0.45 * zd, 0.45, 1.0)  # far points dimmer: a little atmospheric depth
        size = (5 if N > 5000 else 14) / np.clip(zd, 0.4, 3) * (1 + 2.2 * flash)
        o = np.argsort(-zd)
        axL.scatter(x[o] - 0.3, y[o], s=size[o], c=col[o] * depth[o, None], lw=0, alpha=0.9)
        for c in ORD9:
            if BA[k, c] > 0:
                cx, cy, _ = project(BP[k, c][None], k)
                axT.scatter([cx[0] - 0.3], [cy[0]], s=270, c=[NIGHT], edgecolors=[COL[c]], linewidths=1.0, alpha=0.82 * BA[k, c])
                axT.text(cx[0] - 0.3, cy[0] - 0.002, str(NUM[c]), color=IVORY, alpha=BA[k, c], fontproperties=FONT["numb"], fontsize=10.5,
                         ha="center", va="center")
    # top left: a quiet title, the year, a hairline, the count
    done = t >= TEND - 1e-6
    yr = int(t)
    axT.text(-aspect + 0.10 + YEAR_W / 2, 0.88, track("THE FIELD OF AI SAFETY", 2), color=SLATE, ha="center", fontproperties=FONT["caps"],
             fontsize=15, va="center")
    axT.text(-aspect + 0.10, YEAR_Y, "2026" if done else f"{yr}", color=IVORY, fontproperties=FONT["year"],
             fontsize=104, va="center")
    axT.plot([-aspect + 0.10, -aspect + 0.10 + YEAR_W], [0.49, 0.49], color=IVORY, lw=0.6, alpha=0.45)
    axT.text(-aspect + 0.10 + YEAR_W / 2, 0.42, track(f"{len(vis):,} PAPERS & POSTS", 1), color=SLATE, ha="center",
             fontproperties=FONT["caps"], fontsize=15, va="center")
    # right: the nine areas
    axT.text(LX - 0.025, HEAD_Y, "Research areas", color=IVORY, fontproperties=FONT["year"], fontsize=HEAD_SIZE,
             va="center")
    for c, y0 in rows:
        axL.scatter([LX], [y0], s=95, c=[COL[c]], lw=0)
        axT.text(LX + 0.07, y0, str(NUM[c]), color=IVORY, fontproperties=FONT["num"], fontsize=17, va="center",
                 ha="center")
        axT.text(NAME_X, y0 - 0.004, L9s[c], color=IVORY, fontproperties=FONT["name"], fontsize=17, va="center",
                 alpha=0.92)
    Lg = grab(figL)[..., :3]
    T = grab(figT)
    img = SKY + Lg + bloom(Lg)
    halo = gaussian_filter(T[::2, ::2, 3], 5)
    halo = np.repeat(np.repeat(halo, 2, 0), 2, 1)[:H, :W, None]
    img *= 1 - 0.6 * np.clip(halo * 1.6, 0, 1)  # a soft shadow under the type so it reads over the light
    img = img * (1 - T[..., 3:]) + T[..., :3] * T[..., 3:]
    img += GRAIN  # fixed fine grain: stops gradient banding, and (unlike per-frame noise) compresses well
    fr = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    ff.stdin.write(fr.tobytes())
    if view:
        plt.imsave(out.with_name(f"still_{STILLS.get(k, k)}_az{view[0]:+.0f}_el{view[1]:.0f}_{TAG}.png"), fr)
        AZ[k], EL[k] = AZ0, EL0
    elif k in STILLS or os.environ.get("PREVIEW"):
        plt.imsave(out.with_name(f"still_{STILLS.get(k, k)}_{TAG}.png"), fr)
    if k % 60 == 0:
        print(f"frame {k}/{nfr}", flush=True)
ff.stdin.close()
ff.wait()
print("wrote", out)
