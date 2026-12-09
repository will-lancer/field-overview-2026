#!/usr/bin/env python3
"""One pass over the full corpus: tag items that mention a theoretical-alignment subfield (not agent foundations).
Keyword rules on title + first 2,000 chars. Output: data/intermediate/corpus/theory_hits.jsonl (one row per matched item)."""
import json, re

from field_overview.data import need

need("data/intermediate/corpus/corpus.jsonl")

TH = {
 "Singular learning theory / dev interp": r"singular learning theory|local learning coefficient|\bRLCT\b|developmental interpretability|devinterp",
 "Computational mechanics": r"computational mechanics|epsilon[- ]machines?\b|ε\$?-machine|belief[- ]state geometry|mixed[- ]state presentation",
 "Natural abstractions": r"natural abstractions?\b|natural latents?\b",
 "Infra-Bayesianism / learning-theoretic agenda": r"infra-?bayes|learning-theoretic agenda",
 "Shard theory": r"shard theory",
 "Simulator theory": r"simulator theory|simulators fram(e|ing)|(language models?|LLMs?|GPTs?) (are|as|is)( an?)? simulators?\b",
 "Heuristic arguments (ARC)": r"heuristic arguments?\b|heuristic estimators?\b|presumption of independence",
 "Causal incentives": r"causal influence diagrams?|causal incentives?|structural causal influence",
 "Selection theorems": r"selection theorems?",
 "Power-seeking theorems": r"optimal policies tend to seek power|power-seeking theorem|instrumental convergence theorem",
 "Guaranteed-safe / provable AI": r"guaranteed[- ]safe AI|provably safe (AI|AGI|artificial|systems)|safeguarded AI",
 "Debate & oversight theory": r"debate.{0,40}(complexity|PSPACE|NEXP|theorem)|(complexity class|PSPACE|NEXP).{0,40}debate|prover[- ]estimator|obfuscated arguments|doubly[- ]efficient debate",
 "Active inference / FEP": r"active inference|free energy principle",
 "Category theory": r"category theory|categorical (framework|semantics)",
 "Deep learning theory (general)": r"deep learning theory|neural tangent kernel|statistical learning theory|statistical mechanics of (deep )?learning|PAC[- ]learn",
}
# On the arXiv some of these phrases are also used outside AI safety (e.g., "computational mechanics" for finite-element
# methods, "heuristic estimator" in planning). For arXiv papers the text must also match REQUIRE and must not match EXCLUDE.
REQUIRE = {
 "Computational mechanics": r"epsilon[- ]machine|ε|causal states?\b|belief[- ]state|stochastic process|hidden markov|transformer",
 "Debate & oversight theory": r"AI safety|alignment|oversight|prover|verifier|honest",
 "Heuristic arguments (ARC)": r"alignment research center|presumption of independence|mechanistic anomaly|AI alignment|AI safety|heuristic estimators?.{0,300}arguments?",
 "Natural abstractions": r"natural abstractions? hypothesis|natural latents?\b|AI alignment|AI safety|ontolog",
 "Selection theorems": r"\bagents?\b|alignment|coherence",
 "Simulator theory": r"simulacr|persona|role[- ]play|alignment|AI safety",
}
EXCLUDE = {
 "Computational mechanics": r"finite[- ]element|solid mechanics|constitutive|partial differential|\bPDEs?\b|fluid|structural|engineering|elasticity|materials?\b",
}
PAT = {k: re.compile(p, re.I) for k, p in TH.items()}
REQ = {k: re.compile(p, re.I | re.S) for k, p in REQUIRE.items()}
EXC = {k: re.compile(p, re.I) for k, p in EXCLUDE.items()}
with open("data/intermediate/corpus/theory_hits.jsonl", "w") as out:
    for l in open("data/intermediate/corpus/corpus.jsonl"):
        r = json.loads(l)
        t = (r["title"] or "") + " " + (r["text"] or "")[:2000]
        hit = [k for k, p in PAT.items() if p.search(t)]
        if r["source"] == "arxiv":
            hit = [k for k in hit if (k not in REQ or REQ[k].search(t)) and (k not in EXC or not EXC[k].search(t))]
        if hit:
            out.write(json.dumps({k: r.get(k) for k in ("uid", "source", "title", "date", "year", "authors", "url",
                       "classifier_score", "classifier_score_v1", "in_main", "in_replication", "short", "karma")} | {"sub": hit}) + "\n")
print("done")
