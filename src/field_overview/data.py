"""Find the data files, and download the ones that are missing.

Every script starts like this:

    from field_overview.data import need
    need("data/intermediate/corpus/corpus.jsonl", "data/raw/blogs/")

`need` does three things:

1. It moves to the top folder of the repository. All paths in the scripts are relative to that folder, so the
   scripts run from anywhere.
2. It creates the data folders that scripts write to.
3. It checks that every file or folder it was given exists, and downloads the missing ones from the Hugging Face
   dataset (huggingface.co/datasets/wlancer/ai-safety-research-2026). A path that ends in "/" is a folder. A folder
   counts as there when it has any file in it, so a folder you are rebuilding yourself is left alone.

`data/` has the same layout as the Hugging Face dataset, so "data/x/y" here is "x/y" there. Only `data/README.md`
and `data/annotations/` are also in git; everything else in `data/` comes from Hugging Face or is built by a script.

To download from a fixed version of the dataset instead of the latest one, set FIELD_OVERVIEW_DATA_REVISION to a
tag or commit of the dataset (for example v1.0).
"""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPO = "wlancer/ai-safety-research-2026"
REVISION = os.environ.get("FIELD_OVERVIEW_DATA_REVISION", "main")
FOLDERS = ("data/raw/lesswrong", "data/raw/alignmentforum", "data/raw/arxiv_sweep", "data/raw/arxiv_curated/dl",
           "data/raw/blogs", "data/raw/80000hours/sitemaps", "data/raw/alignment_newsletter",
           "data/intermediate/scores", "data/intermediate/corpus", "data/intermediate/embeddings",
           "data/intermediate/clusters", "data/intermediate/video", "data/output/stats")


def _there(path):
    p = ROOT / path
    if path.endswith("/"):  # a folder: there when it holds at least one file (need() creates empty sub-folders itself)
        return p.is_dir() and any(f.is_file() for f in p.rglob("*"))
    return p.exists()


def _download(path):
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import EntryNotFoundError

    inside = path.removeprefix("data/")
    print(f"Downloading {path} from huggingface.co/datasets/{REPO} ...", file=sys.stderr)
    try:
        if path.endswith("/"):
            snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=[inside + "*"],
                              local_dir=ROOT / "data")
        else:
            hf_hub_download(REPO, inside, repo_type="dataset", revision=REVISION, local_dir=ROOT / "data")
    except EntryNotFoundError:
        pass  # reported below


def need(*paths):
    """Move to the top folder of the repository and make sure these data files and folders are there."""
    os.chdir(ROOT)
    for folder in FOLDERS:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    for path in paths:
        if not path.startswith("data/"):
            raise ValueError(f"need() takes paths inside data/, got {path}")
        if not _there(path):
            _download(path)
        if not _there(path):
            raise SystemExit(f"{path} is missing: it is not in this folder and not in the Hugging Face dataset.\n"
                             "data/README.md says which script builds each file.")
