#!/usr/bin/env python3
"""Kirchner 2022 Figure 1, redrawn closely in their layout on the 2026 headline corpus:
(a) items per year by source, (b) items per researcher (log y, overflow bar + names inset),
(c) researchers per item by source (log y, overflow bar + largest author lists).
Reuses the data loading of plots_kirchner.py. Output: figures/kirchner_k9/fig1_kstyle.{pdf,png}.
Usage (from field-overview-2026/): uv run --with matplotlib --with numpy python scripts/analysis/plot_fig1_kirchner_style.py"""
import collections
import pathlib

src_code = open("scripts/analysis/plots_kirchner.py").read()
exec(src_code[:src_code.index("# ------------------------------------------------------------------ Table 1")])

figstyle.apply(7.5)  # exec above already imported figstyle; sizes as before but house style
PAL = figstyle.PAL  # soft palette from here on (no orange); paper Figs 1-2 keep the originals
COL = figstyle.pastel_areas(COL)
SRC = {k: (n, figstyle.soft(c)) for k, (n, c) in SRC.items()}
GROUPS = [(n, figstyle.soft(c)) for n, c in GROUPS]
OUTP = pathlib.Path("figures/kirchner_k9")


def short(n):
    p = n.split()
    return n if len(p) == 1 else " ".join("-".join(y[0] + "." for y in x.split("-")) for x in p[:-1]) + " " + p[-1]


def overflow_hist(ax, vals, cap, gap, color, fill, lw=1.1, label=None):
    """Integer histogram 1..cap, plus one overflow bar (> cap) drawn after an axis gap."""
    vals = np.asarray(vals)
    h, e = np.histogram(vals[vals <= cap], np.arange(0.5, cap + 1.5))
    if fill:
        ax.stairs(h, e, fill=True, color=color, alpha=0.3, lw=0)
    ax.stairs(h, e, color=color, lw=lw, label=label)
    over = (vals > cap).sum()
    x0 = cap + gap
    if over:
        ax.bar(x0, over, width=2.2, bottom=0, color=color, alpha=0.3 if fill else 0, lw=0)
        ax.stairs([over], [x0 - 1.1, x0 + 1.1], color=color, lw=lw, baseline=0.5)
    return x0


def axis_break(ax, x):
    kw = dict(transform=ax.get_xaxis_transform(), color=INK2, lw=0.8, clip_on=False)
    for dx in (-0.9, 0.9):
        ax.plot([x + dx - 0.6, x + dx + 0.6], [-0.025, 0.025], **kw)


def on(g):
    """Publications on venue g. Every Alignment Forum post is also on LessWrong, so it counts for both sites."""
    return (src == g) | ((src == "Alignment Forum") if g == "LessWrong" else False)


fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.25), gridspec_kw={"wspace": 0.42})

# (a) items per year, by source
ax = axs[0]
bins = np.arange(2005, 2028)
for g, c in GROUPS:
    h, _ = np.histogram(year[on(g)], bins)
    ax.stairs(h, bins, fill=True, color=c, alpha=0.25, lw=0)
    ax.stairs(h, bins, color=c, lw=1.1, label=g)
ax.set_xlim(2005, 2027.5)
ax.set_xticks([2005, 2015, 2025])
ax.set_xlabel("time (years)")
ax.set_ylabel("count")
ax.legend(loc="upper left", handlelength=1.2, borderaxespad=0.2)
letter(ax, "a")

# (b) items per researcher
ax = axs[1]
per = collections.Counter(a for al_ in auth for a in al_)
cap = 100
x0 = overflow_hist(ax, list(per.values()), cap, 20, figstyle.MID, True)
ax.set_yscale("log")
ax.set_ylim(0.6, 1e5)
ax.set_xlim(-2, x0 + 4)
ax.set_xticks([1, 50, cap, x0], ["1", "50", str(cap), f">{cap}"])
axis_break(ax, (cap + x0) / 2)
ax.set_xlabel("articles per researcher")
ax.set_ylabel("count")
top = [(a, n) for a, n in per.most_common() if n > cap]
t = ax.text(0.80, 0.93, "\n".join(short(a) for a, _ in top), transform=ax.transAxes, ha="right", va="top",
            fontsize=5.8, linespacing=1.25, bbox=dict(boxstyle="square,pad=0.35", fc="white", ec=AXIS, lw=0.6))
ax.annotate("", xy=(x0, len(top) * 1.15), xycoords="data", xytext=(0.80, 0.50), textcoords="axes fraction",
            arrowprops=dict(arrowstyle="-", ls=(0, (2, 2)), color=INK2, lw=0.7))
letter(ax, "b")

# (c) researchers per item, by source
ax = axs[2]
cap2 = 60
for g, c in GROUPS[:3]:
    n = [len(a) for a, s in zip(auth, on(g)) if s and a]
    x2 = overflow_hist(ax, n, cap2, 13, c, g != "arXiv", label=g)
ax.set_yscale("log")
ax.set_ylim(0.6, 1e5)
ax.set_xlim(-2, x2 + 4)
ax.set_xticks([1, 30, cap2, x2], ["1", "30", str(cap2), f">{cap2}"])
axis_break(ax, (cap2 + x2) / 2)
ax.set_xlabel("researchers per article")
ax.set_ylabel("count")
ax.legend(loc="upper right", handlelength=1.2, borderaxespad=0.2)
big = sorted(((len(a), r) for a, r in zip(auth, R)), key=lambda t: -t[0])[:3]
ax.text(0.80, 0.70, "\n".join(f"{(r['authors'] or ['?'])[0].split()[-1]} et al. {r['year']}" for n, r in big),
        transform=ax.transAxes, ha="right", va="top", fontsize=5.8, linespacing=1.25,
        bbox=dict(boxstyle="square,pad=0.35", fc="white", ec=AXIS, lw=0.6))
n_big = sum(1 for a, s in zip(auth, src) if s == "arXiv" and len(a) > cap2)
ax.annotate("", xy=(x2, n_big * 1.15), xycoords="data", xytext=(0.80, 0.47), textcoords="axes fraction",
            arrowprops=dict(arrowstyle="-", ls=(0, (2, 2)), color=INK2, lw=0.7))
letter(ax, "c")

for a in axs:
    a.tick_params(length=2.5, width=0.7)
for a in axs[1:]:
    a.set_yticks([1, 1e2, 1e4], ["1", "$10^2$", "$10^4$"])
    a.minorticks_off()
fig.savefig(OUTP / "fig1_kstyle.png", facecolor="white")
fig.savefig(OUTP / "fig1_kstyle.pdf", facecolor="white")
print("wrote fig1_kstyle", "| >100:", [(a, n) for a, n in top], "| arXiv >60 authors:", n_big)
