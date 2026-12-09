---
license: other
license_name: cc-by-4.0-annotations-original-terms-text
license_link: https://huggingface.co/datasets/wlancer/ai-safety-research-2026/blob/main/LICENSE-DATA.md
language:
- en
pretty_name: AI Safety Research 2026
size_categories:
- 10K<n<100K
tags:
- ai-safety
- ai-alignment
- scientometrics
configs:
- config_name: default
  data_files:
  - split: train
    path: ai_safety_publications_2026.csv
---

# AI Safety Research 2026

The dataset behind the paper *An Unsupervised Analysis of AI Safety Research* (Will Lancer, 2026): 23,742 AI
safety papers and posts published up to November 30, 2026, each assigned to one of nine research areas.

It is an update of the 2022 dataset of Kirchner et al.
([*Researching Alignment Research: Unsupervised Analysis*](https://arxiv.org/abs/2206.02841)).

Paper, code and figures: https://github.com/will-lancer/field-overview-2026

## The main file

`ai_safety_publications_2026.csv` has one row per publication. This is the file the dataset viewer shows, and
the only file most people need.

| Column | Meaning |
| --- | --- |
| `id` | Our identifier: the source, then the source's own ID (for example `af:i3BTagvt3HbPMx6PN`). |
| `source` | Where it was published: arXiv, LessWrong, Alignment Forum, Blog, 80,000 Hours or Alignment Newsletter. A post that is on both the Alignment Forum and LessWrong is listed as Alignment Forum. A work that is on several sites (a paper and its forum or blog post) has one row, under the first of arXiv, Alignment Forum, LessWrong, blog. The paper's venue percentages count such a work on every site it is on; those numbers are in `on_every_venue` in `output/stats/findings_numbers.json`. |
| `title` | Title of the paper or post. |
| `authors` | Author names, separated by `; `. Forum usernames are replaced by real names where we could match them. Empty for 716 publications, mostly blog posts with no byline. |
| `date` | Publication date (`YYYY-MM-DD`). Empty for 42 publications with no date. |
| `url` | Link to the publication. Empty for 13 Alignment Newsletter summaries. |
| `classifier_score` | The classifier's score between 0 and 1 that this is AI safety research. Everything in the file passed the cutoff (0.8 for the arXiv, 0.65 for the rest). |
| `area` | Research area, 1 to 9, from k-means on text embeddings. The numbers match the paper. |
| `area_name` | Name of the area, for example "Mechanistic interpretability". |
| `map_x`, `map_y` | Position on the 2D map in the paper's Fig. 1. Publications on similar topics are close together. |

```python
from datasets import load_dataset

ds = load_dataset("wlancer/ai-safety-research-2026", split="train")
```

or, with pandas:

```python
import pandas as pd

df = pd.read_csv("https://huggingface.co/datasets/wlancer/ai-safety-research-2026/resolve/main/ai_safety_publications_2026.csv")
```

The file has titles and links, not the text of the publications. The text is in `intermediate/corpus/corpus.jsonl`.

## The rest of the data

Everything else is here so that the paper can be checked and rebuilt. The folders follow the steps of the method:

| Folder | What it is | Made by |
| --- | --- | --- |
| `raw/` | What we scraped, one folder per source. | `scripts/scrape/` |
| `annotations/` | What was made by hand or labeled by a language model: the names of the areas, the checks of the classifier, the author-name decisions. | people and language models |
| `intermediate/` | What the scripts build on the way: classifier scores, the corpus, embeddings, maps and cluster labels. | `scripts/classify/`, `scripts/corpus/`, `scripts/embed/`, `scripts/video/` |
| `output/` | The numbers behind the paper's text and figures. | `scripts/analysis/` |

In a clone of the GitHub repository, this dataset is the folder `data/`. So `raw/lesswrong/posts.jsonl` here is
`data/raw/lesswrong/posts.jsonl` there. You do not have to download anything by hand: every script downloads the
files it needs the first time it runs. To download everything at once (3.1 GB), run this in the top folder of
the repository:

```bash
uvx --from huggingface_hub hf download wlancer/ai-safety-research-2026 --repo-type dataset --local-dir data
```

An item's identifier, `uid`, is the same in every file: the source, a colon, and the source's own ID
(`arxiv:2412.14093`, `lw:7ZqGiPHTpiDMwqMN2`). The source codes are `arxiv`, `lw` (LessWrong), `af` (Alignment
Forum), `blog`, `80k` (80,000 Hours) and `an` (Alignment Newsletter).

Two versions of the dataset appear in the files:

- The **main dataset** (`in_main`) is what the paper analyzes: everything the classifier scores above the cutoff.
- The **replication dataset** (`in_replication`) follows the rule of Kirchner et al. (2022): Alignment Forum
  posts, papers on the hand-picked lists and Alignment Newsletter summaries are always in, and everything else
  needs a score above the cutoff. The paper uses it to compare with 2022.

### `raw/`: the scrape

| File or folder | Rows | What it is |
| --- | --- | --- |
| `lesswrong/posts.jsonl` | 53,027 | Every LessWrong post, with its text, tags and karma. Posts that are also on the Alignment Forum have `af` set. |
| `alignmentforum/posts.jsonl` | 4,700 | Every Alignment Forum post, in the same format. |
| `arxiv_sweep/records.jsonl` | 576,015 | arXiv metadata and abstracts for cs.AI, cs.LG, cs.CL and cs.CY, from 2014 on. |
| `arxiv_sweep/first_dates.json` | | The date of the first version of each arXiv paper in the corpus (`records.jsonl` has the date of the latest version). |
| `arxiv_curated/curated.jsonl` | 2,738 | arXiv papers from hand-picked lists (the list of Kirchner et al., StampyAI and the Shallow Reviews of 2023 to 2025), and papers linked from Alignment Forum posts or lab publication pages that the classifier accepted. `seed_sources` says where a paper was found. |
| `arxiv_curated/candidates_rejected.jsonl` | 2,329 | Papers linked from Alignment Forum posts or lab pages that the classifier rejected. |
| `arxiv_curated/dl/` | | Working files of the list building: the IDs found in each list, and the arXiv metadata cache. |
| `blogs/<org>.jsonl` | 4,047 in all | The posts of 25 lab and safety-org blogs, one file per blog. `blogs/meta.json` has the counts and date ranges. |
| `80000hours/podcast.jsonl`, `articles.jsonl` | 314, 264 | 80,000 Hours podcast transcripts and articles. `sitemaps/` has the site maps they were found in. |
| `alignment_newsletter/summaries.jsonl` | 1,513 | The summaries of the Alignment Newsletter, built from its public database (`an_db.csv`, `an_db.xlsx`). |

Each `meta.json` or `*.meta.json` records when and how that source was scraped.

### `annotations/`: made by hand or by a language model

These files are small. They are also in the GitHub repository, because the scripts cannot rebuild them.

| File or folder | What it is |
| --- | --- |
| `area_names.json` | The name and a short description of each cluster, written by Claude Opus from the digests in `intermediate/clusters/`. |
| `landmark_papers.csv` | 20 well-known alignment works, to test whether the method finds them. See "The landmark papers" below. |
| `author_handles_map.csv` | Forum usernames and the real names behind them, written by hand (76 authors). |
| `author_handles_resolved.csv` | 1,570 forum usernames, each with a status (`confirmed`, `probable`, `pseudonym`, `unknown`), and for the confirmed ones the real name and the evidence for it. Only names the person gives publicly themselves count as confirmed. |
| `title_fixes.csv` | The right titles of 33 blog posts (ARC and Goodfire) for which the scraper took the name of the site instead. `build_corpus.py` applies them. The embeddings of these posts were made with the scraped title. |
| `repeated_works.csv` | 128 items in the main dataset that are a second copy of a work that is already in it (the same post on two sites, a repost, or a newsletter summary of the post), checked by hand, each with the copy that is kept. `exclude_from_counts.py` leaves them out of the counts. |
| `classifier_check/` | The check of the classifier, described next. |

`classifier_check/` holds a sample of 960 scraped items that were labeled "AI safety research" or not, without
showing the labeler the classifier's score:

| File or folder | What it is |
| --- | --- |
| `key.jsonl` | The 960 items: the code used during labeling (`item`), the source and ID, the classifier's score, and the score band it was sampled from (`stratum`) with the number of scraped items in that band (`stratum_pop`). |
| `batches/` | The titles and texts as the labelers saw them, in 32 batches of 30. |
| `labels_opus/` | The labels of Claude Opus, one file per batch. These are the labels the paper uses. |
| `labels_sonnet/` | The labels of Claude Sonnet, from the first round. |
| `human_check.html`, `human_check_items.json`, `human_check_labels.csv` | 40 of the 960 items labeled by hand: the page that was used, which items were drawn, and the labels. |
| `human_recheck.html`, `human_recheck_labels.csv` | A second look, with the full text, at the items of the first pass that disagreed with the Opus labels or were left unsure or blank. |
| `prompt_v2_scores.jsonl`, `prompt_v3_scores.jsonl` | The classifier's scores for the 960 items under two later versions of its prompt. |
| `v3_check_items.jsonl`, `v3_check_key.csv`, `v3_check_labels.csv` | 60 items whose status changed between prompt versions 1 and 3, with labels saying whether the change was right. |
| `pr_sweep_v1_opus.json` | Precision and recall of the classifier at each cutoff, per source. |

### `intermediate/`: built by the scripts

`intermediate/scores/` has the classifier's score for every scraped item (`id`, `classifier_score`):

| File | Rows | What it is |
| --- | --- | --- |
| `arxiv_scores.jsonl` | 501,343 | arXiv papers. |
| `lesswrong_scores.jsonl` | 53,027 | LessWrong and Alignment Forum posts. |
| `blogs_scores.jsonl`, `80000hours_scores.jsonl`, `an_scores.jsonl` | 4,026, 578, 1,513 | Blog posts, 80,000 Hours items and Alignment Newsletter summaries. |
| `curated_extra_scores.jsonl` | 188 | Papers on the hand-picked lists that are outside the four arXiv categories. |
| `nonarxiv_prompt_v3_scores.jsonl` | 18,557 | Scores under prompt version 3 for everything that is not an arXiv paper and scored at least 0.4 under version 1. Version 3 also rejects newsletters, link roundups, announcements and community posts. |

`intermediate/corpus/` has the corpus and the files derived from it:

| File | Rows | What it is |
| --- | --- | --- |
| `corpus.jsonl` | 560,699 | Every scraped item, before filtering, with its text. The columns are listed below. |
| `meta.json` | | When the corpus was built, the cutoffs, and the number of items per source in each version. |
| `embedded_items.jsonl` | 30,079 | Every item that has an embedding, without its text. Row *i* is row *i* of the embeddings. `in_main` and `in_replication` say which dataset an item is in; 2,144 items are in neither, because they were embedded before the final filter dropped them. |
| `main_items.jsonl` | 24,197 | A smaller copy of the main dataset (ID, source, date, title), made for the venue figures by `make_main_items.py`. |
| `duplicate_candidates.jsonl` | 837 | Forum and blog posts that may be a write-up of an arXiv paper in the dataset: similar text, a shared author and close dates. |
| `excluded_from_counts.json` | | The items that are left out of every count: the duplicates among those candidates, the works in `annotations/repeated_works.csv`, and items published after November 30, 2026. The main dataset has 24,197 items, and 23,742 are counted. |
| `replication_mask.json` | | Which rows of `embedded_items.jsonl` are in the replication of the 2022 paper (items up to March 21, 2022). |
| `authors.csv` | 41,759 | Every author name after cleaning, with the number of items and the spellings that were merged. |
| `author_aliases.json` | | The table that maps each spelling or forum username of an author to one name. |
| `author_alias_review.csv` | 68 | Pairs of author names that may be the same person ("J. Steinhardt", "Jacob Steinhardt"), and whether they were merged. |
| `author_handles_review.csv` | | Forum usernames of prolific authors with no known real name yet. |
| `arxiv_author_ids.jsonl` | 12,507 | Semantic Scholar author IDs for the arXiv papers in the main dataset, to tell apart different people with the same name. |
| `theory_hits.jsonl` | 2,651 | Items that mention a subfield of theoretical alignment (for the paper's figure on theory), with the subfield in `sub`. |
| `venue_copies.json`, `venue_month_totals.json` | | Copies of the same work on a second venue, and the number of scraped items per venue and month. Both are caches for the venue figures. |

`intermediate/embeddings/` has the embeddings and everything computed from them. The rows of the embeddings are
in the order of `uids.json` (and of `embedded_items.jsonl`):

| File | What it is |
| --- | --- |
| `uids.json` | The `uid` of each embedding row (30,079). |
| `embed_input.jsonl.gz` | The title and text that were embedded, one row per embedding row. |
| `emb_jasper.npy` | Jasper embeddings, 30,079 × 2,048, float16. The paper's maps and areas use these. |
| `emb_specter.npy` | SPECTER embeddings (768 dimensions) of the same rows, for the comparison of embedding models and the replication of the 2022 paper. |
| `emb_specter2.npy` | SPECTER2 embeddings (768 dimensions), for the comparison of embedding models only. It has the first 28,948 rows of `uids.json`, not all 30,079. |
| `kmeans_labels_jasper.json` | The k-means cluster of every item, for each version of the dataset. `["in_main"]["9"]` are the nine areas of the paper, in the order of the `in_main` rows of `embedded_items.jsonl`. |
| `maps_main_jasper.json` | The 2D and 3D map positions (UMAP) of the main dataset, and HDBSCAN clusters for comparison. Same row order. |
| `maps_replication2022_specter.json` | Map positions and five clusters for the replication of the 2022 paper (5,628 items). |
| `k_tests.csv`, `ktests/` | How stable the clustering is for each number of clusters. This is the test behind the choice of nine areas. `ktests/` has the labels of every run. |
| `kmeans_sweep.csv`, `umap_sweep.csv`, `umap2d_jasper_nn*_md*.npy` | The first sweeps over the number of clusters and the UMAP settings, and the maps they gave. |
| `bakeoff.json` | The comparison of the three embedding models (which one best puts posts with the same LessWrong tag together). |

The other two folders are small. `intermediate/clusters/` has a digest of each cluster (keywords, central titles,
top authors), which is what the area names were written from. `intermediate/video/` has the map positions over
time that the growth video is drawn from.

### `output/`: the paper's numbers

| File | What it is |
| --- | --- |
| `stats/stats.json` | Growth rates, doubling times and their confidence intervals. |
| `stats/findings_numbers.json`, `stats/findings_figs.json` | The numbers quoted in the paper's text, and the numbers drawn in its main figures. |
| `stats/community.json` | New authors, returning authors and movement between areas. |
| `stats/then_now.json` | The 2022 clusters compared with today's areas. |
| `stats/cutoff_sweep.json` | The main numbers again with stricter classifier cutoffs. |
| `stats/lw_doubling_time.json` | Doubling times for LessWrong and the Alignment Forum separately. |
| `stats/theory_subfields.json`, `stats/venue_mix.json`, `stats/table1.csv` | Items per theory subfield, per venue and area, and per source. |
| `stats/band_counts.json`, `stats/arxiv_category_counts.json` | Inputs to the growth estimates: scraped items per score band and year, and arXiv submissions per year in other fields. |
| `authors_main_dataset.csv` | One row per author of the main dataset: number of publications, first and last year, and venues. |

### The columns of `corpus.jsonl`

| Column | Meaning |
| --- | --- |
| `uid` | The identifier: `source`, a colon, `source_id`. |
| `source`, `source_id` | The source code (`arxiv`, `lw`, `af`, `blog`, `80k`, `an`) and the source's own ID. A post that is on both forums has source `af`. |
| `title`, `text` | Title and text. For arXiv papers the text is the abstract. For Alignment Newsletter items it is the newsletter's summary. |
| `n_chars` | Length of the text in characters. |
| `date`, `year` | Publication date (`YYYY-MM-DD`) and year. For arXiv papers this is the date of the first version. |
| `authors` | List of author names as the source gives them. Forum posts have usernames. |
| `url` | Link to the publication. |
| `classifier_score` | The score that decides whether the item is in: prompt version 1 for arXiv papers, version 3 for everything else. Empty if the item was never scored. |
| `classifier_score_v1` | The score under prompt version 1. |
| `passes_cutoff` | The score is at least the cutoff: 0.8 for arXiv papers, 0.65 for everything else. |
| `curated` | The item is in the replication dataset without needing a score: an Alignment Forum post, a paper on a hand-picked list (Kirchner et al., StampyAI, Shallow Review), or an Alignment Newsletter summary. |
| `in_main` | The item is in the main dataset: it passes the cutoff and is not a copy of an item from another source. |
| `in_replication` | The item is in the replication dataset: it is curated or passes the cutoff, and is not a copy. |
| `added_by_classifier` | An arXiv paper that is not on any hand-picked list, so it is in only because of its score. |
| `short` | The text has at most 500 characters. The 2022 paper dropped such items. |
| `dup_of` | For a copy of an item from another source (same title, or a newsletter summary of an arXiv paper): the `uid` of the item that was kept. |
| `tags`, `karma` | Forum posts only: the post's tags and its karma. |
| `categories`, `seed_sources` | arXiv papers only: the arXiv categories, and the hand-picked lists the paper is on. |
| `org` | Blog posts only: which blog. |
| `kind` | 80,000 Hours only: `podcast` or `article`. |
| `an_arxiv_id` | Alignment Newsletter only: the arXiv ID of the summarized paper, if it has one. |

## How it was built

We scraped the Alignment Forum, LessWrong, four arXiv categories, 25 lab and safety-org blogs, 80,000 Hours and
the Alignment Newsletter. A classifier kept the items that are AI safety research. We embedded those with the
Jasper embedding model (`infgrad/Jasper-Token-Compression-600M`) and grouped them into nine areas with k-means. The paper describes each step and how we
checked the classifier.

## The landmark papers

`annotations/landmark_papers.csv` is a recall test: 20 landmark alignment works, chosen on December 2, 2026
and never used to build the corpus. We checked how many of them the method found.

- We picked works we judged to be landmarks, with at most three per subfield, most of them from 2022 to 2026
  and seven from 2026.
- Every arXiv ID and title was checked against the arXiv API.
- One item (Natural Language Autoencoders, May 2026) was published only on a blog, so its `arxiv_id` is empty.
- The 2026 works are recent, so calling them landmarks is a guess. Logical Induction (2016) is the only work
  from before 2022.
- AI control, model organisms and governance have one work each.
- The paper reports the 19 works that have an arXiv ID. The classifier accepts 17 of them. It rejects Logical
  Induction and Toy Models of Superposition.

## Limitations

- The classifier is conservative: it misses some AI safety work, including a few well-known papers.
- Authors are matched by name, so different researchers with the same name are counted as one.
- We did not scrape the EA Forum, journals, personal blogs or social media.

## License

Our own additions (the classifier scores, area labels, map positions, embeddings and statistics) are released
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): use them for anything, and cite the paper.

The papers and posts themselves belong to their authors and stay under their original terms. If you are an
author and want your text removed, open an issue at https://github.com/will-lancer/field-overview-2026/issues
and we will remove it. The details are in [`LICENSE-DATA.md`](LICENSE-DATA.md).

## Citation

```bibtex
@misc{lancer2026unsupervised,
  title  = {An Unsupervised Analysis of AI Safety Research},
  author = {Lancer, Will},
  year   = {2026},
  url    = {https://github.com/will-lancer/field-overview-2026}
}
```
