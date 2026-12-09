"""Score source 4-5 candidates with Jev (<=8 threads). Resumable cache: dl/classifier_scores.jsonl. Stops on auth/credit errors.
usage: curated_score.py candidates.json   (list of IDs; metadata must be in meta_cache.jsonl)"""
import json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
from field_overview import jev
from curated_meta import load

from field_overview.data import need

need()

D = "data/raw/arxiv_curated/dl/"
SC = D + "classifier_scores.jsonl"
ids = json.load(open(sys.argv[1])); meta = load()
done = {}
if os.path.exists(SC):
    for l in open(SC): d = json.loads(l); done[d["arxiv_id"]] = d["classifier_score"]
todo = [i for i in ids if i in meta and i not in done]
print(len(ids), "candidates;", len(todo), "to score", flush=True)
stop = threading.Event(); lock = threading.Lock(); fails = [0]; err = [None]; key = jev.api_key()
def work(i):
    if stop.is_set(): return
    m = meta[i]
    try:
        p, _ = jev.classify(m["title"], m["abstract"], key=key)
    except Exception as e:
        msg = str(e)
        with lock:
            fails[0] += 1
            if any(c in msg for c in ("HTTP 401", "HTTP 402", "HTTP 403")) or fails[0] >= 8:
                err[0] = msg[:300]; stop.set()
        return
    with lock:
        fails[0] = 0
        with open(SC, "a") as f: f.write(json.dumps({"arxiv_id": i, "classifier_score": p}) + "\n")
with ThreadPoolExecutor(8) as ex: list(ex.map(work, todo))
print("STOPPED:" if stop.is_set() else "finished", err[0])
