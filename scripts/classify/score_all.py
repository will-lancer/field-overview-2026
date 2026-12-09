#!/usr/bin/env python3
"""Score every arXiv sweep paper, LessWrong post, blog post and 80k item with Jev (unattended overnight runner).

- Waits until both inputs are complete: the LW posts.jsonl exists, and the arXiv harvest state lists both sets done.
- Text: arXiv = title + abstract; LW = title + first 3,000 chars of the post (the 2022 recipe).
- Resumable: appends one JSON line per scored item to data/intermediate/scores/<source>_scores.jsonl and skips ids already scored.
- Credit/auth errors (non-retryable 4xx, e.g. before the account is topped up): pause 20 min, then retry; give up after 14 h.
- 16 worker threads; jev.classify already backs off on 429/529/5xx.
Status: data/intermediate/scores/status.json (counts, tokens, last error). Hard spend cap: MAX_SPEND_USD (cumulative).
"""
import json
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from field_overview import jev  # noqa: E402

from field_overview.data import need

need("data/raw/lesswrong/posts.jsonl", "data/raw/arxiv_sweep/records.jsonl",
     "data/raw/arxiv_sweep/records.state.json", "data/raw/blogs/", "data/raw/80000hours/podcast.jsonl",
     "data/raw/80000hours/articles.jsonl")

OUT = pathlib.Path("data/intermediate/scores")
LW = pathlib.Path("data/raw/lesswrong/posts.jsonl")
AX = pathlib.Path("data/raw/arxiv_sweep/records.jsonl")
AX_STATE = pathlib.Path("data/raw/arxiv_sweep/records.state.json")
WORKERS, PAUSE_S, GIVE_UP_S = 16, 20 * 60, 14 * 3600
PRICE_PER_M = 0.042  # USD per 1M input tokens (output is free)
MAX_SPEND_USD = 30.0  # hard cap: stop before this; user loaded $50
MAX_TOKENS = int(MAX_SPEND_USD / PRICE_PER_M * 1e6)
T0 = time.time()
status = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "scored": {}, "input_tokens": 0, "last_error": None}
lock = threading.Lock()


def save_status():
    (OUT / "status.json").write_text(json.dumps(status, indent=2))


def inputs_ready():
    if not LW.exists() or not AX_STATE.exists():
        return False
    st = json.loads(AX_STATE.read_text())
    return set(st.get("done_sets", [])) >= {"cs", "stat"}


def items():
    seen = set()
    for f in sorted(pathlib.Path("data/raw/blogs").glob("*.jsonl")) + [
            pathlib.Path("data/raw/80000hours/podcast.jsonl"), pathlib.Path("data/raw/80000hours/articles.jsonl")]:
        for l in f.open():
            r = json.loads(l)
            src = "blogs" if "blogs" in str(f) else "80000hours"
            yield src, r["id"], r["title"], (r.get("text") or "")[:3000]
    for l in LW.open():
        r = json.loads(l)
        yield "lesswrong", r["id"], r["title"], (r["text"] or "")[:3000]
    for l in AX.open():
        r = json.loads(l)
        if r["arxiv_id"] in seen:
            continue
        seen.add(r["arxiv_id"])
        yield "arxiv", r["arxiv_id"], r["title"], r["abstract"]


def run_pass(key):
    files = {s: OUT / f"{s}_scores.jsonl" for s in ("blogs", "80000hours", "lesswrong", "arxiv")}
    done = {s: {json.loads(l)["id"] for l in f.open()} if f.exists() else set() for s, f in files.items()}
    handles = {s: f.open("a") for s, f in files.items()}
    todo = (it for it in items() if it[1] not in done[it[0]])
    fatal = []

    def work(it):
        if fatal:
            return
        src, pid, title, text = it
        if status["input_tokens"] >= MAX_TOKENS:
            fatal.append("SPEND CAP reached")
            return
        try:
            p, usage = jev.classify(title, text, key)
        except RuntimeError as e:
            fatal.append(str(e))
            return
        with lock:
            handles[src].write(json.dumps({"id": pid, "classifier_score": round(p, 4)}) + "\n")
            status["scored"][src] = status["scored"].get(src, len(done[src])) + 1
            status["input_tokens"] += usage.get("input_tokens", 0)
            if sum(status["scored"].values()) % 2000 == 0:
                handles[src].flush()
                save_status()
                print(json.dumps(status["scored"]), status["input_tokens"], flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        chunk = []
        for it in todo:  # submit in chunks of 4,000 to bound memory
            chunk.append(it)
            if len(chunk) == 4000:
                for _ in as_completed([ex.submit(work, c) for c in chunk]):
                    pass
                chunk = []
                if fatal:
                    break
        if chunk and not fatal:
            for _ in as_completed([ex.submit(work, c) for c in chunk]):
                pass
    for h in handles.values():
        h.close()
    return fatal[0] if fatal else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prev = OUT / "status.json"
    if prev.exists():  # keep cumulative token count across restarts, so the cap holds
        status["input_tokens"] = json.loads(prev.read_text()).get("input_tokens", 0)
    while not inputs_ready():
        status["last_error"] = "waiting for scrapes to finish"
        save_status()
        time.sleep(120)
    key = jev.api_key()
    while True:
        err = run_pass(key)
        status["last_error"] = err
        save_status()
        if err is None:
            status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            save_status()
            print("done", json.dumps(status), flush=True)
            return
        if err.startswith("SPEND CAP"):
            print("stopped at spend cap", flush=True)
            sys.exit(2)
        print(f"paused on error: {err[:200]}", flush=True)
        if time.time() - T0 > GIVE_UP_S:
            print("giving up", flush=True)
            sys.exit(1)
        time.sleep(PAUSE_S)


if __name__ == "__main__":
    main()
