#!/usr/bin/env bash
# Regenerate every statistics file and figure from the corpus and the embeddings (no GPU work).
# Run from the repository root: bash scripts/analysis/run_all_figures.sh
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
A=scripts/analysis
U=(uv run -q --with-requirements requirements.txt python)
"${U[@]}" scripts/corpus/fuzzy_apply.py
"${U[@]}" $A/plots.py | tail -1
"${U[@]}" $A/plots_kirchner.py | tail -1
"${U[@]}" $A/plot_fig1_kirchner_style.py | tail -1
"${U[@]}" $A/plots_venues.py | tail -1
"${U[@]}" $A/plots_theory.py | tail -1
"${U[@]}" $A/stats.py | tail -1
"${U[@]}" $A/then_now.py | grep -m1 agreement
"${U[@]}" $A/community.py | tail -1
"${U[@]}" $A/publication_curve.py | tail -1
"${U[@]}" $A/explorer3d_k9.py | tail -1
"${U[@]}" $A/findings_numbers.py > /dev/null
"${U[@]}" $A/plots_findings.py | tail -1
"${U[@]}" $A/plot_pr_sweep.py | tail -1
echo ALL DONE
