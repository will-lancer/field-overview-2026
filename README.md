# An Unsupervised Analysis of AI Safety Research

This repository holds the paper, code, data and figures for *An Unsupervised Analysis of AI Safety Research*
(Will Lancer, 2026).

The paper asks a simple question: what does the field of AI safety look like right now? To answer it, we
collected every AI safety paper and blog post we could find (23,881 of them, up to November 30, 2026), let
an algorithm group them by topic, and counted. It is an update of Kirchner et al.'s 2022 paper,
[*Researching Alignment Research: Unsupervised Analysis*](https://arxiv.org/abs/2206.02841).

> [!IMPORTANT]
> ## 🎬 Watch the field grow
> **[▶ Play the video](figures/video/growth_f100_dark.mp4)**: every AI safety publication appearing on the map, year by year.

**Also start here:**

- Read the paper: [`paper/field-overview-2026.pdf`](paper/field-overview-2026.pdf)
- Get the dataset: [`data/ai_safety_publications_2026.csv`](data/ai_safety_publications_2026.csv), one row per publication. It opens in Excel, pandas or R.
- Explore the field in 3D: download [`figures/explorer_3d_k9.html`](figures/explorer_3d_k9.html) and open it in a browser. Every dot is a publication.

## What we found

1. **The field is growing very fast.** The number of publications grows by about 60% per year, and 37% of all AI safety work was published in 2026 alone.
2. **The field became empirical.** Up to 2022 it was mostly agent foundations and arguments about AI risk. In 2026, 78% of publications are empirical work such as LLM evaluations, jailbreak defenses and mechanistic interpretability.
3. **Almost everyone is new.** 83% of the authors who published in 2025–2026 had never published in AI safety before.
4. **The field moved to the arXiv.** In 2022, 83% of publications were forum posts. In 2026, 70% are arXiv papers.

## The dataset in one file

[`data/ai_safety_publications_2026.csv`](data/ai_safety_publications_2026.csv) is the dataset the paper analyzes:
23,881 AI safety publications, one per row.

| Column | Meaning |
| --- | --- |
| `id` | Our identifier: the source, then the source's own ID (for example `arxiv:2412.14093`). |
| `source` | Where it was published: arXiv, LessWrong, Alignment Forum, Blog, 80,000 Hours or Alignment Newsletter. A post that is on both the Alignment Forum and LessWrong is listed as Alignment Forum. |
| `title` | Title of the paper or post. |
| `authors` | Author names, separated by `; `. Forum usernames are replaced by real names where we could match them. |
| `date` | Publication date (`YYYY-MM-DD`). Empty for 44 publications with no date. |
| `url` | Link to the publication. |
| `classifier_score` | The classifier's score between 0 and 1 that this is AI safety research. Everything in the file passed the cutoff (0.8 for the arXiv, 0.65 for the rest). |
| `area` | Research area, 1 to 9, from k-means. The numbers match the paper. |
| `area_name` | Name of the area, for example "Mechanistic interpretability". |
| `map_x`, `map_y` | Position on the 2D map in the paper's Fig. 1. Publications on similar topics are close together. |

For example, to count publications per area and year in Python:

```python
import pandas as pd

df = pd.read_csv("data/ai_safety_publications_2026.csv")
df["year"] = df["date"].str[:4]
print(df.groupby(["year", "area_name"]).size().unstack(fill_value=0).tail())
```

The file has titles and links, not the text of the publications. The scraped text is on Hugging Face, described
below. `scripts/corpus/make_dataset.py` rebuilds the file from the other data.

## How it works

The method has five steps. Each step has its own folder in `scripts/`.

| Step | What happens | Folder |
| --- | --- | --- |
| 1. Scrape | Download every post from the Alignment Forum and LessWrong, every arXiv paper in cs.AI, cs.LG, cs.CL and cs.CY, and the posts of 25 lab and safety-org blogs, 80,000 Hours and the Alignment Newsletter. | `scripts/scrape/` |
| 2. Classify | Most of what we downloaded is not AI safety research. A classifier ([Jev](https://docs.typesafe.ai)) gives each item a score between 0 and 1, and we keep the items above a cutoff. | `scripts/classify/` |
| 3. Build the corpus | Remove duplicates and merge the different names of the same author (for example, a forum username and a real name). | `scripts/corpus/` |
| 4. Embed and cluster | Turn each publication into a vector with an embedding model (Jasper), so that publications on similar topics sit close together. Then group the vectors into nine research areas with k-means. | `scripts/embed/` |
| 5. Analyze | Count things: publications per year, per area, per venue and per author. Every figure in the paper is made here. | `scripts/analysis/` |

A sixth folder, `scripts/video/`, renders the growth video.

The paper's Methods section explains each step, why we chose nine areas, and how we checked the classifier.

## Run it yourself

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). Run everything from the top folder of the
repository.

To redraw one group of figures:

```bash
uv run --with-requirements requirements.txt python scripts/analysis/plots_findings.py
```

To recompute every statistic and redraw every figure (about seven minutes on a laptop; this needs the files
on Hugging Face described below):

```bash
bash scripts/analysis/run_all_figures.sh
```

The results go to `data/stats/` (numbers) and `figures/` (plots). If you prefer pip, run
`pip install -r requirements.txt` and call the scripts with `python`.

You do not need to rerun steps 1 to 4. They are slow (scraping is rate-limited, classification costs about
20 USD, and embedding needs a GPU), and their results are already in `data/`. If you do want to rerun them,
step 2 needs a Jev API key (set `JEV_API_KEY`, or put it in a `.env` file) and step 4 runs on
[Modal](https://modal.com).

## What is in `data/`

| Folder | Contents |
| --- | --- |
| `data/ai_safety_publications_2026.csv` | The dataset in one file (see above). |
| `data/corpus/` | The final dataset. `union_slim.jsonl` has one row per publication: title, authors, date, source and link. |
| `data/jev/` | The classifier's score for every scraped item. |
| `data/embeddings/` | 2D map coordinates and cluster labels. |
| `data/clusters/` | The names of the nine areas. |
| `data/stats/` | The numbers behind the figures and the text of the paper. |
| `data/validation/`, `data/holdout/` | The checks of the classifier: 960 items labeled by Claude Opus, a small sample labeled by hand, and a list of landmark papers. |
| `data/raw/` | Everything we scraped, one folder per source. On Hugging Face only. |

Some files are working files we kept for transparency and are not needed to reproduce the paper: the labeling
batches and HTML check pages in `data/validation/`, the author review tables in `data/corpus/`
(`*_review.csv`, `fuzzy_candidates.jsonl`), and the HTML galleries in `figures/`.

The scraped text and the embeddings are too large for GitHub. They are on Hugging Face, at the same paths:
[huggingface.co/datasets/wlancer/ai-safety-research-2026](https://huggingface.co/datasets/wlancer/ai-safety-research-2026).
To download them into your copy of the repository:

```bash
uvx --from huggingface_hub hf download wlancer/ai-safety-research-2026 --repo-type dataset --include "data/*" --local-dir .
```

| File or folder | What it is | Script that rebuilds it |
| --- | --- | --- |
| `data/raw/` | the scrape, one folder per source | `scripts/scrape/` |
| `data/corpus/corpus.jsonl` | every scraped item with its text and score | `scripts/corpus/build_corpus.py` |
| `data/embeddings/emb_jasper.npy` | the Jasper embeddings | `modal run scripts/embed/modal_gpu.py --stage embed` |
| `data/embeddings/emb_specter.npy`, `emb_specter2.npy` | SPECTER and SPECTER2 embeddings (embedder comparison, 2022 replication) | `modal run scripts/embed/modal_gpu.py --stage embed` |

Most of the analysis works without them. A few scripts need them and will stop with a "file not found"
error until you download them: `plots.py`, `plots_kirchner.py`, `plot_fig1_kirchner_style.py`, `stats.py`, `then_now.py` and
`explorer3d_k9.py`. Rebuilding the corpus (`scripts/corpus/build_corpus.py`) needs `data/raw/`.

## Which script makes which figure

Each figure in the paper comes from one script in `scripts/analysis/`:

| Figure in the paper | Script |
| --- | --- |
| Maps of the field (Figs. 1, 2, 16, 21) | `plots_kirchner.py`, `plots.py` |
| Venue and authorship over time (Fig. 3) | `plot_fig1_kirchner_style.py` |
| Publications per subject; venue and author concentration (Figs. 4, 12) | `plots_kirchner.py` |
| First-time authors (Fig. 5) | `community.py` |
| Publications per author (Fig. 6) | `publication_curve.py` |
| Growth compared to other fields (Fig. 7) | `stats.py` |
| Venue per area (Figs. 8, 22) | `plots.py`, `plots_venues.py` |
| Growth by venue and by area (Figs. 9, 15) | `plots_findings.py` |
| Classifier scores, precision and recall (Figs. 10, 11) | `plots_kirchner.py`, `plot_pr_sweep.py` |
| Most frequent title words (Fig. 13) | `plots_kirchner.py` |
| 2022 clusters compared to today's areas (Fig. 14) | `then_now.py` |
| Theoretical alignment subfields (Fig. 17) | `plots_theory.py` |
| Forum and arXiv authors; forum publications (Figs. 18, 19) | `plots_findings.py` |
| Publications per month by venue (Fig. 20) | `plots_venues.py` |

After redrawing, `python scripts/analysis/copy_figures_to_paper.py` copies the paper's figures into
`paper/figures/`.

`scripts/analysis/cutoff_sweep.py` makes no figure. It recomputes the paper's main numbers with stricter
classifier cutoffs (the robustness check in the paper's Verification section) and writes
`data/stats/cutoff_sweep.json`.

`scripts/analysis/lw_doubling_time.py` makes no figure. It computes the doubling time of AI safety posts on
LessWrong alone and on the Alignment Forum alone, with the same method `stats.py` uses for the two together,
and writes `data/stats/lw_doubling_time.json`. It needs `data/corpus/corpus.jsonl`.

Forum usernames are matched to real names by three scripts in `scripts/corpus/`, run in this order:
`resolve_handles.py` downloads each user's public LessWrong profile, `resolve_handles_evidence.py` decides which
usernames have a name that the person gives themselves (the table with the evidence is
`data/corpus/author_handles_resolved.csv`), and `merge_resolved_handles.py` adds the confirmed ones to
`data/corpus/author_aliases.json`. About 150 rows of the table were
found by language-model agents reading the person's own pages, and rerunning `resolve_handles_evidence.py`
overwrites them, so keep a copy of the table before you do.

The stability scores behind the choice of nine areas are in `data/embeddings/k_tests.csv` (one row per number of
areas, for the Jasper and SPECTER embeddings). `modal run scripts/embed/modal_gpu.py --stage ktests` rebuilds it.

## License

- **Code:** MIT (see [`LICENSE`](LICENSE)).
- **Our annotations** (classifier scores, research areas, map positions, embeddings, statistics, figures):
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use them for anything, and cite the paper.
- **Scraped papers and posts:** they belong to their authors and stay under their original terms.

If you are an author and want your text removed, [open an issue](https://github.com/will-lancer/field-overview-2026/issues)
or write to the address in the paper, and we will remove it. The details are in [`LICENSE-DATA.md`](LICENSE-DATA.md).

## Citation

```bibtex
@misc{lancer2026unsupervised,
  title  = {An Unsupervised Analysis of AI Safety Research},
  author = {Lancer, Will},
  year   = {2026},
  url    = {https://github.com/will-lancer/field-overview-2026}
}
```
