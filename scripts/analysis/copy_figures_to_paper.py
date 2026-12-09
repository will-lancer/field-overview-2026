#!/usr/bin/env python3
"""Copy the figures used in the paper from figures/ into paper/figures/.

Each paper figure is one PDF written by a script in scripts/analysis/. This script only copies the files listed in
FIGURES below; it never deletes anything. Run it from the repository root after regenerating the figures:

    python scripts/analysis/copy_figures_to_paper.py            # copy
    python scripts/analysis/copy_figures_to_paper.py --check    # only report which copies are out of date
"""
import pathlib
import re
import shutil
import sys


from field_overview.data import need

need()

def same(a, b):  # equal apart from the creation date matplotlib stamps into each PDF
    strip = lambda p: re.sub(rb"/CreationDate \([^)]*\)", b"", p.read_bytes())
    return strip(a) == strip(b)


# (file in paper/figures/, file in figures/, script that writes it)
FIGURES = [
    ("K2_fig2.pdf", "kirchner_k9/fig2.pdf", "plots_kirchner.py"),
    ("M1_02_map_k9_facets.pdf", "main/02_map_k9_facets.pdf", "plots.py"),
    ("K3_fig3.pdf", "kirchner_k9/fig3.pdf", "plots_kirchner.py"),
    ("K1_fig1_kstyle.pdf", "kirchner_k9/fig1_kstyle.pdf", "plot_fig1_kirchner_style.py"),
    ("C2_c2_newcomers.pdf", "community/c2_newcomers.pdf", "community.py"),
    ("publication_curve.pdf", "community/publication_curve.pdf", "publication_curve.py"),
    ("S1_s1_corrected_growth.pdf", "stats/s1_corrected_growth.pdf", "stats.py"),
    ("M6_07_growth_by_area.pdf", "main/07_growth_by_area.pdf", "plots.py"),
    ("H3_h3_growth_yoy.pdf", "findings/h3_growth_yoy.pdf", "plots_findings.py"),
    ("K4_fig4.pdf", "kirchner_k9/fig4.pdf", "plots_kirchner.py"),
    ("K4b_fig4_map.pdf", "kirchner_k9/fig4_map.pdf", "plots_kirchner.py"),
    ("X2_pr_sweep.pdf", "validation/pr_sweep.pdf", "plot_pr_sweep.py"),
    ("K5_supfig1.pdf", "kirchner_k9/supfig1.pdf", "plots_kirchner.py"),
    ("T1_tn1_flow.pdf", "then_now/tn1_flow.pdf", "then_now.py"),
    ("T2_tn2_maps.pdf", "then_now/tn2_maps.pdf", "then_now.py"),
    ("H4_h4_growth_multiple.pdf", "findings/h4_growth_multiple.pdf", "plots_findings.py"),
    ("H4b_h4b_growth_2025_2026.pdf", "findings/h4b_growth_2025_2026.pdf", "plots_findings.py"),
    ("M4_05_map_by_era.pdf", "main/05_map_by_era.pdf", "plots.py"),
    ("P4_t4_growth.pdf", "theory/t4_growth.pdf", "plots_theory.py"),
    ("H6_h6_two_communities.pdf", "findings/h6_two_communities.pdf", "plots_findings.py"),
    ("H7_h7_forum_shift.pdf", "findings/h7_forum_shift.pdf", "plots_findings.py"),
    ("V1_v1_rate_by_venue.pdf", "venues/v1_rate_by_venue.pdf", "plots_venues.py"),
    ("V2_v2_rate_by_venue_facets.pdf", "venues/v2_rate_by_venue_facets.pdf", "plots_venues.py"),
    ("M3_04_map_by_source.pdf", "main/04_map_by_source.pdf", "plots.py"),
    ("V6_v6_venue_mix_over_time.pdf", "venues/v6_venue_mix_over_time.pdf", "plots_venues.py"),
]

SRC, DST = pathlib.Path("figures"), pathlib.Path("paper/figures")
check = "--check" in sys.argv[1:]
for name, src, script in FIGURES:
    a, b = SRC / src, DST / name
    if not a.exists():
        print(f"missing   {a}  (run scripts/analysis/{script})")
    elif b.exists() and same(a, b):
        print(f"same      {b}")
    elif check:
        print(f"differs   {b}  <-  {a}")
    else:
        shutil.copy2(a, b)
        print(f"copied    {b}  <-  {a}")
