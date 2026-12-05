# Holdout set: 20 landmark alignment works (chosen 2026-12-02)

- Purpose: recall test for the pipeline (curated lists + Jev sweep + AF/LW scrapes). Never used as seeds.
- Selection: expert judgement of landmark status, then constraints: at most 3 per rubric subfield (1.5), mostly 2022-2026, 7 from 2026, Emergent Misalignment included.
- 2026 sources: top-karma 2026 posts in data/raw/alignmentforum/posts.jsonl (cited arXiv links), Anthropic Alignment Science blog index, web searches on Apollo/METR/UK AISI/Redwood, International AI Safety Report 2026.
- Verification: every arXiv ID and title checked against the arXiv API (export.arxiv.org) on 2026-12-02.
- One item (Natural Language Autoencoders, May 2026) is blog-only (Transformer Circuits); arxiv_id left empty, url is canonical. It has arXiv follow-ups but no original preprint.
- Judgement calls: 2026 works are recent and their landmark status is a guess (e.g. 2605.06390, 2603.30036, 2601.10387); Logical Induction (2016) is the single pre-2022 item, kept as the agent-foundations anchor.
- Subfields uncovered or thin: AI control (1) and model organisms (1) have one each; governance has one.
