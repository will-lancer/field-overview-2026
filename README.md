# An Unsupervised Analysis of AI Safety Research

This repository holds the paper, code, data and figures for *An Unsupervised Analysis of AI Safety Research*
(Will Lancer, 2026).

The paper asks a simple question: what does the field of AI safety look like right now? To answer it, we
collected every AI safety paper and blog post we could find (23,742 of them, up to November 30, 2026), let
an algorithm group them by topic, and counted. It is an update of Kirchner et al.'s 2022 paper,
[*Researching Alignment Research: Unsupervised Analysis*](https://arxiv.org/abs/2206.02841).

> [!IMPORTANT]
> ## 🎬 Watch the field grow
> **[▶ Play the video](figures/video/growth_f100_dark.mp4)**: every AI safety publication appearing on the map, year by year.

**Also start here:**

- Read the paper: [`paper/field-overview-2026.pdf`](paper/field-overview-2026.pdf)
- Get the dataset: [`ai_safety_publications_2026.csv`](https://huggingface.co/datasets/wlancer/ai-safety-research-2026/blob/main/ai_safety_publications_2026.csv) on Hugging Face, one row per publication. It opens in Excel, pandas or R.
- Explore the field in 3D: download [`figures/explorer_3d_k9.html`](figures/explorer_3d_k9.html) and open it in a browser. Every dot is a publication.

## What we found

1. **The field is growing very fast.** The number of publications grows by about 61% per year, and 37% of all AI safety work was published in 2026 alone.
2. **The field became empirical.** Up to 2022 it was mostly agent foundations and arguments about AI risk. In 2026, 78% of publications are empirical work such as LLM evaluations, jailbreak defenses and mechanistic interpretability.
3. **Almost everyone is new.** 83% of the authors who published in 2025–2026 had never published in AI safety before.
4. **The field moved to the arXiv.** In 2022, 85% of publications were forum posts. In 2026, 70% are arXiv papers.

## The dataset in one file

[`ai_safety_publications_2026.csv`](https://huggingface.co/datasets/wlancer/ai-safety-research-2026/blob/main/ai_safety_publications_2026.csv) is the dataset the paper analyzes:
23,742 AI safety publications, one per row. It is on Hugging Face, with the rest of the data.

| Column | Meaning |
| --- | --- |
| `id` | Our identifier: the source, then the source's own ID (for example `arxiv:2412.14093`). |
| `source` | Where it was published: arXiv, LessWrong, Alignment Forum, Blog, 80,000 Hours or Alignment Newsletter. A post that is on both the Alignment Forum and LessWrong is listed as Alignment Forum. A work that is on several sites (a paper and its forum or blog post) has one row, under the first of arXiv, Alignment Forum, LessWrong, blog. The paper's venue percentages count such a work on every site it is on; those numbers are in `on_every_venue` in `data/output/stats/findings_numbers.json`. |
| `title` | Title of the paper or post. |
| `authors` | Author names, separated by `; `. Forum usernames are replaced by real names where we could match them. Empty for 716 publications, mostly blog posts with no byline. |
| `date` | Publication date (`YYYY-MM-DD`). Empty for 42 publications with no date. |
| `url` | Link to the publication. Empty for 13 Alignment Newsletter summaries. |
| `classifier_score` | The classifier's score between 0 and 1 that this is AI safety research. Everything in the file passed the cutoff (0.8 for the arXiv, 0.65 for the rest). |
| `area` | Research area, 1 to 9, from k-means. The numbers match the paper. |
| `area_name` | Name of the area, for example "Mechanistic interpretability". |
| `map_x`, `map_y` | Position on the 2D map in the paper's Fig. 1. Publications on similar topics are close together. |

For example, to count publications per area and year in Python:

```python
import pandas as pd

df = pd.read_csv("https://huggingface.co/datasets/wlancer/ai-safety-research-2026/resolve/main/ai_safety_publications_2026.csv")
df["year"] = df["date"].str[:4]
print(df.groupby(["year", "area_name"]).size().unstack(fill_value=0).tail())
```

The file has titles and links, not the text of the publications. The scraped text is in the same Hugging Face
dataset, described below. `scripts/corpus/make_dataset.py` rebuilds the file from the other data.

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

You need [uv](https://docs.astral.sh/uv/). It installs Python and the packages for you.

```bash
git clone --depth 1 https://github.com/will-lancer/field-overview-2026
cd field-overview-2026
```

`--depth 1` leaves out the history, which is five times larger than the files.

To redraw one group of figures:

```bash
uv run python scripts/analysis/plots_findings.py
```

To recompute every statistic and redraw every figure (about seven minutes on a laptop):

```bash
bash scripts/analysis/run_all_figures.sh
```

The data is not in this repository. It is on Hugging Face, and every script downloads the files it needs into
`data/` the first time it runs. The first run of `run_all_figures.sh` downloads about 1.3 GB. The results go to
`data/output/stats/` (numbers) and `figures/` (plots).

If you prefer pip, run `pip install -e .` and call the scripts with `python`. The exact package versions the
paper was built with are in `uv.lock`.

You do not need to rerun steps 1 to 4. They are slow (scraping is rate-limited, classification costs about
20 USD, and embedding needs a GPU), and their results are in the dataset. If you do want to rerun them,
step 2 needs a Jev API key (set `JEV_API_KEY`, or put it in a `.env` file) and step 4 runs on
[Modal](https://modal.com).

## What is where

| Folder | Contents |
| --- | --- |
| `paper/` | The paper: LaTeX source, figures and PDF. |
| `scripts/` | One folder per step of the method (see above). Each script says at the top what it reads and writes. |
| `src/field_overview/` | Code the scripts share: the data download, the nine areas and their colors, the cleaning of author names, the figure style. |
| `figures/` | Every figure, the growth video and the 3D explorer. |
| `data/` | The data. Only the hand-made files (`data/annotations/`) are in this repository. The rest is downloaded from Hugging Face. |

The data is the Hugging Face dataset
[wlancer/ai-safety-research-2026](https://huggingface.co/datasets/wlancer/ai-safety-research-2026). `data/` has the same
layout as that dataset:

| Folder | Contents |
| --- | --- |
| `data/ai_safety_publications_2026.csv` | The dataset in one file (see above). |
| `data/raw/` | Everything we scraped, one folder per source. |
| `data/annotations/` | What was made by hand or labeled by a language model: the names of the nine areas, the checks of the classifier (960 items labeled by Claude Opus, a small sample labeled by hand, a list of landmark papers), and the matches of forum usernames to real names. |
| `data/intermediate/` | What the scripts build on the way: the classifier's score for every scraped item, the corpus, the embeddings, the map positions and the cluster labels. |
| `data/output/` | The numbers behind the figures and the text of the paper. |

[`data/README.md`](data/README.md) describes every file and every column, and says which script builds it.

To download all of the data at once (3.1 GB) instead of file by file:

```bash
uvx --from huggingface_hub hf download wlancer/ai-safety-research-2026 --repo-type dataset --local-dir data
```

The figures are set in Baskerville, which comes with macOS. On other systems matplotlib falls back to Times or
DejaVu Serif, so the figures look slightly different but show the same data. The video needs font files in
`local/fonts/`, a folder that is not published (the fonts are listed at the top of
`scripts/video/render_video.py`).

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

After redrawing, `uv run python scripts/analysis/copy_figures_to_paper.py` copies the paper's figures into
`paper/figures/`.

`scripts/analysis/cutoff_sweep.py` makes no figure. It recomputes the paper's main numbers with stricter
classifier cutoffs (the robustness check in the paper's Verification section) and writes
`data/output/stats/cutoff_sweep.json`.

`scripts/analysis/lw_doubling_time.py` makes no figure. It computes the doubling time of AI safety posts on
LessWrong alone and on the Alignment Forum alone, with the same method `stats.py` uses for the two together,
and writes `data/output/stats/lw_doubling_time.json`.

Forum usernames are matched to real names by three scripts in `scripts/corpus/`, run in this order:
`resolve_handles.py` downloads each user's public LessWrong profile (into `local/`, which is not published),
`resolve_handles_evidence.py` decides which usernames have a name that the person gives themselves (the table
with the evidence is `data/annotations/author_handles_resolved.csv`), and `merge_resolved_handles.py` adds the
confirmed ones to `data/intermediate/corpus/author_aliases.json`. About 150 rows of the table were found by
language-model agents reading the person's own pages, and rerunning `resolve_handles_evidence.py` overwrites
them, so keep a copy of the table before you do.

The stability scores behind the choice of nine areas are in `data/intermediate/embeddings/k_tests.csv` (one row
per number of areas, for the Jasper and SPECTER embeddings). `uv run modal run scripts/embed/modal_gpu.py --stage ktests` rebuilds it.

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
