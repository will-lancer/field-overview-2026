"""Minimal client for TypeSafe Jev (System One API), used to classify alignment research.

API contract (docs.typesafe.ai/api/system-one.md):
  POST https://api.typesafe.ai/v1/systemone, with Authorization: Bearer <key>
  body {"model", "state", "questions": {name: {"type": "noul", "instructions", "criteria": {"true", "false"}}}}
  response answers.<name>.noul is P(yes), between 0 and 1.
The key is read from JEV_API_KEY in the environment, or from a .env file in the repository root, and is never printed.
"""
import json
import os
import pathlib
import time
import urllib.error
import urllib.request

API = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.14.0"  # pinned for reproducibility ("jev-latest" currently aliases this)
_ROOT = pathlib.Path(__file__).resolve().parents[2]
ENV_FILES = [_ROOT / ".env", _ROOT.parent / ".env"]

QUESTION = {
    "type": "noul",
    "instructions": "This paper or post is AI alignment / AI safety research.",
    "criteria": {
        "true": (
            "Its main contribution is to AI alignment or AI safety, including: technical alignment; interpretability "
            "aimed at understanding or controlling model behaviour; AI control; scalable oversight; RLHF or preference "
            "tuning aimed at making models behave as intended (helpful/harmless/honest, reward hacking, value alignment); "
            "dangerous-capability or propensity evaluations (including bio and cyber evals); jailbreaks, backdoors, "
            "sleeper agents; deception and misalignment; agent foundations and decision theory; safety-motivated "
            "robustness; risks from interacting AI agents (collusion, conflict); frontier-AI governance and policy; "
            "AI risk forecasting."
        ),
        "false": (
            "It is not mainly alignment/safety research, e.g.: preference tuning used only to boost task performance "
            "(math, code, benchmarks); model welfare; bio or cyber risk as fields in themselves; infosec or model-weight "
            "security; generic multi-agent RL; generic fairness/bias; privacy; generic adversarial ML or explainability "
            "with no safety framing; AI ethics with no link to catastrophic or alignment risk; 'alignment' in an "
            "unrelated sense (image-text alignment, sequence alignment); or any other non-safety ML or science."
        ),
    },
}


QUESTION_V1 = QUESTION  # the prompt used for the full 2026-12-02 sweep

# v2 (2026-12-03): sharpened boundaries, from disagreements with blind Opus labels on the 960-item validation sample.
QUESTION_V2 = {
    "type": "noul",
    "instructions": (
        "This item's main contribution is AI alignment / AI safety research or substantive analysis: work on making "
        "advanced AI systems safe, aligned, honest and controllable, or on governing their risks. The safety or "
        "alignment motivation must be central, not a passing mention or a generic 'safe/robust' label."
    ),
    "criteria": {
        "true": (
            "Main contribution is one of: technical alignment; mechanistic interpretability of neural networks "
            "(features, circuits, SAEs, probing of model internals); AI control; scalable oversight; RLHF, reward "
            "modelling or preference tuning aimed at making models helpful/harmless/honest, or studying reward hacking "
            "and value alignment; dangerous-capability or propensity evaluations of frontier models (including bio and "
            "cyber evals); jailbreaks, prompt injection against LLM safeguards, sleeper agents, backdoors studied as an "
            "alignment threat in LLMs or agents; deception, scheming, sycophancy and misalignment; agent foundations and "
            "decision theory for AI; risks from interacting AI agents (collusion, conflict); frontier-AI governance, "
            "policy and lab safety practices; AI risk forecasting, timelines and takeoff. Conceptual essays count if "
            "they make a substantive argument or analysis on these topics."
        ),
        "false": (
            "Not mainly alignment/safety, e.g.: newsletters, news roundups, digests, link posts, announcements, career, "
            "event, hiring or community posts (even about AI safety); generic backdoor, trojan or data-poisoning attacks "
            "and defences on image, graph, text classifiers or federated learning, without an alignment framing; "
            "safe or constrained RL, shielding, control barrier functions, formal verification, autonomous-driving or "
            "robot safety engineering; hallucination, factuality, calibration or uncertainty estimation unless framed "
            "as honesty or deception; reward models or preference tuning judged only by benchmark or task performance; "
            "personalization; explainability or feature attribution for end users, or interpretability of domain "
            "models (biology, chemistry) rather than of neural-network internals for safety; model welfare; bio or "
            "cyber risk as fields in themselves; infosec or model-weight security; generic multi-agent RL; generic "
            "fairness or bias; privacy; AI ethics with no link to catastrophic or alignment risk; 'alignment' in an "
            "unrelated sense (image-text, sequence alignment); any other non-safety ML or science."
        ),
    },
}


# v3 (2026-12-03): v1 unchanged except a genre rule. v1 let AI-safety newsletters, roundups and announcements through
# on topic alone (they formed part of the governance cluster); v2 fixed that but also narrowed topics and cost recall.
QUESTION_V3 = {
    "type": "noul",
    "instructions": (
        "This paper or post is AI alignment / AI safety research: original research, or a substantive argument or "
        "analysis. Newsletters, roundups and announcements do not count, even when they are about AI safety."
    ),
    "criteria": {
        "true": QUESTION_V1["criteria"]["true"] + " Conceptual essays count if they make a substantive argument.",
        "false": (
            "Not research or analysis, even if about AI safety: newsletters, news roundups, digests, paper or link "
            "round-ups, event, workshop, program, course, hiring, grant or career announcements, community, meta or "
            "organisational posts, fundraising updates. Or not mainly alignment/safety: "
            + QUESTION_V1["criteria"]["false"].split("e.g.: ", 1)[1]
        ),
    },
}


def api_key():
    if os.environ.get("JEV_API_KEY"):
        return os.environ["JEV_API_KEY"]
    for f in ENV_FILES:
        if f.exists():
            for line in f.read_text().splitlines():
                if line.strip().startswith("JEV_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("JEV_API_KEY not found")


def classify(title, text, key=None, retries=6, question=None):
    """Return (P(alignment research), usage dict). `question` defaults to QUESTION (v1)."""
    key = key or api_key()
    body = json.dumps({"model": MODEL, "state": {"title": title, "text": text},
                       "questions": {"alignment": question or QUESTION}}).encode()
    req = urllib.request.Request(API, data=body, method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.load(r)
            return d["answers"]["alignment"]["noul"], d.get("usage", {})
        except urllib.error.HTTPError as e:
            if e.code in (429, 529) or e.code >= 500:
                time.sleep(2 * 2 ** attempt)
                continue
            raise RuntimeError(f"Jev HTTP {e.code}: {e.read()[:300]!r}") from None
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 * 2 ** attempt)
    raise RuntimeError("Jev: retries exhausted")
