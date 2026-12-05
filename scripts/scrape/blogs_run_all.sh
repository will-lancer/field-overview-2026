#!/bin/bash
# Re-runnable driver: each org scraper is resumable (skips URLs already in its jsonl).
cd "$(dirname "$0")"
UV="uv run --python 3.12 --with requests --with beautifulsoup4 --with lxml python"
L=../../data/raw/blogs/_logs
mkdir -p "$L"
for o in anthropic openai deepmind anthropic_alignment transformer_circuits deepmind_safety_medium; do nice -n 10 $UV blogs_labs.py $o >> $L/$o.log 2>&1 & done
for o in redwood metr apollo arc far cais epoch palisade goodfire eleuther apart aisi iaps forethought timaeus govai miri aiimpacts cset; do nice -n 10 $UV blogs_orgs.py $o >> $L/$o.log 2>&1 & done
wait
echo ALLDONE
