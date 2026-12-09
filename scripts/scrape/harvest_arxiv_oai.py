#!/usr/bin/env python3
"""Harvest arXiv metadata via OAI-PMH for the classifier sweep pool.

Harvests the `cs` and `stat` sets (stat catches stat.ML papers cross-listed to cs.LG),
metadataPrefix=arXiv. It keeps records whose categories include any of KEEP_CATS
and which were created on or after 2014-01-01. Resumable: progress is saved after every
page to <out>.state.json, so re-running continues where it stopped.

Output: data/raw/arxiv_sweep/records.jsonl, one paper per line (deduped at assembly time,
since a paper can be in both sets).
"""
import json
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from field_overview.data import need

need()

BASE = "https://oaipmh.arxiv.org/oai"
SETS = ["cs", "stat"]
KEEP_CATS = {"cs.AI", "cs.LG", "cs.CL", "cs.CY"}
MIN_CREATED = "2014-01-01"
OUT = pathlib.Path("data/raw/arxiv_sweep/records.jsonl")
STATE = OUT.with_suffix(".state.json")
NS = {"oai": "http://www.openarchives.org/OAI/2.0/", "ax": "http://arxiv.org/OAI/arXiv/"}
UA = "field-overview-2026 research harvester"


def get(params, retries=8):
    url = BASE + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=300) as r:
                return ET.fromstring(r.read())
        except urllib.error.HTTPError as e:
            wait = int(e.headers.get("Retry-After") or 0) or 10 * (attempt + 1)
            print(f"  HTTP {e.code}; sleep {wait}s", flush=True)
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001
            print(f"  error {e!r}; sleep {10 * (attempt + 1)}s", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def parse(rec):
    m = rec.find("oai:metadata/ax:arXiv", NS)
    if m is None:
        return None
    t = lambda tag: " ".join((m.findtext(f"ax:{tag}", default="", namespaces=NS) or "").split())
    cats = t("categories").split()
    created = t("created")
    if not (KEEP_CATS & set(cats)) or created < MIN_CREATED:
        return None
    authors = []
    for a in m.findall("ax:authors/ax:author", NS):
        name = " ".join(filter(None, [a.findtext("ax:forenames", default="", namespaces=NS),
                                      a.findtext("ax:keyname", default="", namespaces=NS)]))
        authors.append(name.strip())
    return {"arxiv_id": t("id"), "title": t("title"), "abstract": t("abstract"), "created": created,
            "updated": t("updated"), "categories": cats, "authors": authors,
            "doi": t("doi"), "journal_ref": t("journal-ref"), "comments": t("comments")}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {"done_sets": [], "set": None, "token": None,
                                                                   "pages": 0, "kept": 0, "seen": 0}
    with OUT.open("a") as f:
        for s in SETS:
            if s in state["done_sets"]:
                continue
            token = state["token"] if state["set"] == s else None
            while True:
                params = {"verb": "ListRecords", "resumptionToken": token} if token else \
                         {"verb": "ListRecords", "set": s, "metadataPrefix": "arXiv"}
                root = get(params)
                err = root.find("oai:error", NS)
                if err is not None:
                    if err.get("code") == "noRecordsMatch":
                        break
                    raise RuntimeError(f"OAI error: {err.get('code')} {err.text}")
                lr = root.find("oai:ListRecords", NS)
                for rec in lr.findall("oai:record", NS):
                    state["seen"] += 1
                    p = parse(rec)
                    if p:
                        p["oai_set"] = s
                        f.write(json.dumps(p, ensure_ascii=False) + "\n")
                        state["kept"] += 1
                f.flush()
                tok_el = lr.find("oai:resumptionToken", NS)
                token = tok_el.text if tok_el is not None and tok_el.text else None
                state.update(set=s, token=token, pages=state["pages"] + 1)
                STATE.write_text(json.dumps(state))
                if state["pages"] % 20 == 0:
                    size = tok_el.get("completeListSize") if tok_el is not None else "?"
                    print(f"set={s} pages={state['pages']} seen={state['seen']} kept={state['kept']} "
                          f"cursor={tok_el.get('cursor') if tok_el is not None else '?'}/{size}", flush=True)
                if not token:
                    break
                time.sleep(1)
            state["done_sets"].append(s)
            state.update(set=None, token=None)
            STATE.write_text(json.dumps(state))
    print(json.dumps(state, indent=2))
    sys.exit(0)


if __name__ == "__main__":
    main()
