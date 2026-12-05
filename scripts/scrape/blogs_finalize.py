"""Post-pass over data/raw/blogs/*.jsonl: FAR.AI template fixes, consistent maybe_offtopic flags, dedupe,
and (re)build meta.json (post counts, date ranges, method, skipped list).
Run: nice -n 10 uv run --python 3.12 --with requests --with beautifulsoup4 --with lxml python scripts/scrape/blogs_finalize.py
"""
import glob, json, os, re
from datetime import datetime, timezone
from blogs_common import OUT, topic_score, DATE_RE, norm_date

SAFETY_ORGS = {"redwood", "metr", "apollo", "arc", "far", "miri", "aiimpacts", "cais", "palisade", "goodfire", "timaeus",
               "apart", "aisi", "eleuther", "transformer_circuits", "anthropic_alignment", "deepmind_safety_medium", "govai",
               "forethought"}
OFF_TITLE = re.compile(r"\b(we'?re hiring|hiring|job opening|applications? (are )?(now )?open|call for applicants?|"
                       r"newsletter|fundrais\w*|donat\w*|annual report|year in review|team update|welcome|"
                       r"joins? (us|the team)|farewell|office hours|webinar)\b", re.I)

SKIPPED = {}  # org -> reason (sites that block automated access); none were fully blocked in this run
NOTES_EXTRA = {
    "deepmind_safety_medium": "PARTIAL. Medium HTML pages/archive sit behind a Cloudflare challenge (HTTP 403 'Just a moment'), so not fetched and not bypassed. Only the ~10 latest posts, from the public RSS feed (full content), are included.",
}


def fix_far(d):
    t = d["text"]
    t = re.sub(r"\n*Lorem ipsum dolor sit amet[^\n]*", "", t)
    head = t[:800]
    m = DATE_RE.search(head)
    d["date"] = norm_date(m.group(0)) if m else None
    if m:
        after = head[m.end():]
        names = []
        for l in after.split("\n"):
            l = l.strip()
            if not l:
                continue
            if re.match(r"(summary|share|table of|abstract|read|view|why|introduction)\b", l, re.I) or len(l) > 45 or len(names) >= 8:
                break
            names.append(l)
        d["authors"] = names or d["authors"]
    d["text"] = t.strip()
    if d["authors"] == ["FAR.AI"]:
        d["authors"] = []


def demojibake(s):
    if not s or not re.search("[\u00c2\u00c3\u00e2][\u0080-\u00bf]", s):
        return s
    try:
        return s.encode("latin-1").decode("utf-8")
    except Exception:
        # partial: fix only the mojibake runs
        return re.sub("[\u00c2-\u00f4][\u0080-\u00bf]{1,3}", lambda m: _try(m.group(0)), s)


def _try(x):
    try:
        return x.encode("latin-1").decode("utf-8")
    except Exception:
        return x


def openai_authors(d):
    m = re.search(r"\n## Authors\s*\n+([^\n]+)", d["text"])
    if m and not d["authors"]:
        names = [n.strip() for n in re.split(r",| and ", m.group(1)) if n.strip() and len(n) < 50]
        if 0 < len(names) <= 40:
            d["authors"] = names


TITLE_ONLY_ORGS = {"miri", "aiimpacts", "arc", "redwood", "metr", "apollo", "far", "goodfire", "timaeus", "transformer_circuits",
                   "anthropic_alignment", "deepmind_safety_medium"}


def fill_date(d):
    if d["date"]:
        return
    m = re.search(r"/(\d{4}-\d{2}-\d{2})-", d["url"])
    if m:
        d["date"] = m.group(1)
        return
    m = DATE_RE.search(d["text"][:300])
    if m:
        d["date"] = norm_date(m.group(0))


def flag(d):
    strong, weak = topic_score(d["title"], d["text"])
    if d["org"] in TITLE_ONLY_ORGS:
        return bool(OFF_TITLE.search(d["title"] or "")) or len(d["text"]) < 400
    tstrong, _ = topic_score(d["title"], "")
    org = d["org"]
    if org in SAFETY_ORGS:
        off = (strong == 0 and weak < 3) or bool(OFF_TITLE.search(d["title"] or ""))
    else:
        off = not (tstrong >= 1 or strong >= 3) if org not in ("deepmind",) else not (tstrong >= 1 or strong >= 6)
    # labs / news: anthropic /news items were already filtered for density; always keep flag for those
    if org == "anthropic" and "/news/" in d["url"] and not tstrong:
        off = True
    return off


def main():
    meta_old = json.load(open(f"{OUT}/meta.json")) if os.path.exists(f"{OUT}/meta.json") else {}
    meta = {}
    total = 0
    for f in sorted(glob.glob(f"{OUT}/*.jsonl")):
        org = os.path.basename(f)[:-6]
        seen, recs = set(), []
        for line in open(f):
            d = json.loads(line)
            if d["id"] in seen or len(d["text"]) < 100:
                continue
            seen.add(d["id"])
            d["text"] = demojibake(d["text"])
            d["title"] = demojibake(d["title"])
            d["authors"] = [demojibake(a) for a in d["authors"]]
            if org == "openai":
                openai_authors(d)
            if org == "far":
                fix_far(d)
            fill_date(d)
            d["maybe_offtopic"] = flag(d)
            recs.append(d)
        recs.sort(key=lambda d: (d["date"] or "", d["id"]))
        with open(f + ".tmp", "w") as o:
            for d in recs:
                o.write(json.dumps(d, ensure_ascii=False) + "\n")
        os.replace(f + ".tmp", f)
        dates = sorted(d["date"][:10] for d in recs if d["date"])
        old = meta_old.get(org, {})
        meta[org] = {"posts": len(recs), "date_min": dates[0] if dates else None, "date_max": dates[-1] if dates else None,
                     "method": old.get("method"), "skipped": False, "skip_reason": None,
                     "maybe_offtopic": sum(d["maybe_offtopic"] for d in recs), "no_date": len(recs) - len(dates),
                     "note": NOTES_EXTRA.get(org, old.get("note")),
                     "scraped_at": old.get("scraped_at")}
        total += len(recs)
        print(f"{org:28s} {len(recs):5d} {dates[0] if dates else '-'} .. {dates[-1] if dates else '-'}  off={meta[org]['maybe_offtopic']} nodate={meta[org]['no_date']}")
    for org, why in SKIPPED.items():
        meta[org] = {"posts": 0, "skipped": True, "skip_reason": why}
    meta["_total"] = {"posts": total, "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(f"{OUT}/meta.json", "w") as o:
        json.dump(meta, o, indent=1, ensure_ascii=False, sort_keys=True)
    print("TOTAL", total)


if __name__ == "__main__":
    main()
