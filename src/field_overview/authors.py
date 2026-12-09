"""One shared author-name cleaner for every script that counts researchers.

canon(a) -> the display name used in all figures and tables, or None if the string is not a person:
  1. strips footnote markers and trailing punctuation left by PDF/HTML scrapes ("Tom Henighan † ,", "Andy Jones,");
  2. drops scrape junk ("No items found.", "## Citations", ":", bare numbers) and organisation bylines
     ("Anthropic", "DeepMind Safety Research", "Scale Red Team", ...): org blogs often carry no person's name;
  3. merges aliases and forum handles via data/intermediate/corpus/author_aliases.json (built by scripts/corpus/author_aliases.py);
  4. shows handles as spaced names (Stuart_Armstrong -> Stuart Armstrong) and, when a properly capitalised form of the
     same name exists in the corpus, uses it (ryan_greenblatt -> Ryan Greenblatt), so handle and name count once.
names(authors) -> the item's distinct cleaned names, in order.
"""
import collections
import json
import pathlib
import re

from .data import need

need("data/intermediate/corpus/author_aliases.json", "data/intermediate/corpus/embedded_items.jsonl")

ROOT = pathlib.Path(__file__).resolve().parents[2]
_al = json.load(open(ROOT / "data/intermediate/corpus/author_aliases.json"))
_norm = lambda n: " ".join(re.sub(r"[^a-z ]+", " ", n.lower()).split())
ORGS = {"anthropic", "anthropic fellows program", "institute for ai policy and strategy", "deepmind safety research",
        "openai", "redwood research", "shanghai ai lab", "lasr labs", "scale red team", "singguard team",
        "valueshift research", "google deepmind", "deepmind", "metr", "apollo research", "far ai", "far.ai",
        "epoch ai", "govai", "cset", "uk aisi", "ai security institute", "miri", "eleutherai"}
_ORG_SUFFIX = re.compile(r"\b(team|lab|labs|research|program|institute|foundation|centre|center)$", re.I)
_JUNK = re.compile(r"^(no items found\.?|#.*|[\W\d_]*)$", re.I)


def _strip(a):
    a = re.sub(r"[∗†‡§¶*]+", " ", a)
    return " ".join(a.split()).strip(" ,;:")


def _proper_names():
    """lower-case name -> most common properly capitalised spelling in the corpus."""
    seen = collections.defaultdict(collections.Counter)
    for l in open(ROOT / "data/intermediate/corpus/embedded_items.jsonl"):
        for a in json.loads(l).get("authors") or []:
            s = _strip(a or "").replace("_", " ")
            if s and s != s.lower():
                seen[s.lower()][s] += 1
    return {k: c.most_common(1)[0][0] for k, c in seen.items()}


_PROPER = _proper_names()


def canon(a):
    s = _strip(a or "")
    if not s or _JUNK.match(s) or not re.search(r"[A-Za-z]", s):
        return None
    if s.lower() in ORGS or (_ORG_SUFFIX.search(s) and len(s.split()) <= 4 and s[0].isupper() and " " in s):
        return None
    d = _al["canonical_display"].get(_al["alias_to_canonical_key"].get(_norm(s)), s).replace("_", " ").strip()
    if d == d.lower():
        d = _PROPER.get(d, d)
    return d


def names(authors):
    out = []
    for a in authors or []:
        c = canon(a)
        if c and c not in out:
            out.append(c)
    return out
