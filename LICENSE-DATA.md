# Data license

The dataset (https://huggingface.co/datasets/wlancer/ai-safety-research-2026, the folder `data/` in the GitHub
repository) contains two kinds of data. They are licensed differently.

## Our annotations: CC BY 4.0

Everything we produced is released under the Creative Commons Attribution 4.0 International license
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). You may share and adapt it for any purpose,
as long as you give credit by citing the paper. This covers:

- `data/ai_safety_publications_2026.csv` as a compilation, and in it the classifier scores, research areas
  and map positions;
- the classifier scores in `data/intermediate/scores/` and the labels and other annotations in `data/annotations/`;
- the embeddings, map coordinates and cluster labels in `data/intermediate/embeddings/`;
- the statistics in `data/output/` and the figures in `figures/`.

## Scraped papers and posts: original terms

The titles, abstracts and full texts in `data/raw/` and `data/intermediate/corpus/` were written by their authors
and stay under their original terms. We redistribute them for research on the field. arXiv metadata is CC0;
forum posts, blog posts and podcast transcripts belong to their authors or publishers.

If you are an author and want your text removed, open an issue at
https://github.com/will-lancer/field-overview-2026/issues or write to the address in the paper, and we
will remove it.

The code is licensed separately under the MIT license (see `LICENSE`).
