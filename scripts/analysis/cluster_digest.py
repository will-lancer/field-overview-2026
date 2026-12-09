#!/usr/bin/env python3
"""Per-cluster digest for labelling (headline Jev-only corpus, Jasper embeddings).
Usage: cluster_digest.py            -> k-means k = 5 and 9 (data/intermediate/embeddings/kmeans_labels_jasper.json)
       cluster_digest.py hdbscan_mcs150 -> that HDBSCAN run (data/intermediate/embeddings/maps_main_jasper.json); noise (-1) skipped
For each cluster: size, source mix, median year, c-TF-IDF keywords (title + text), the 15 titles closest to the
centroid, 8 random titles from the outer half, and top authors (aliases merged).
Output: data/intermediate/clusters/digest_k{k}.md"""
import collections, json, random, re
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from field_overview.data import need

need("data/intermediate/embeddings/uids.json", "data/intermediate/embeddings/maps_main_jasper.json",
     "data/intermediate/embeddings/kmeans_labels_jasper.json", "data/intermediate/corpus/corpus.jsonl",
     "data/intermediate/embeddings/emb_jasper.npy")

uids = json.load(open("data/intermediate/embeddings/uids.json"))
import sys
if len(sys.argv) > 1:
    labs = {sys.argv[1]: json.load(open("data/intermediate/embeddings/maps_main_jasper.json"))[sys.argv[1]]}
else:
    labs = {f"k{k}": v for k, v in json.load(open("data/intermediate/embeddings/kmeans_labels_jasper.json"))["in_main"].items()}
from field_overview.authors import names  # shared cleaner: aliases, handles, org bylines and scrape junk
rows = {}
for l in open("data/intermediate/corpus/corpus.jsonl"):
    r = json.loads(l)
    if r["in_main"]:
        rows[r["uid"]] = r
idx = [i for i, u in enumerate(uids) if u in rows]
sel = [uids[i] for i in idx]
E = np.load("data/intermediate/embeddings/emb_jasper.npy", mmap_mode="r")[idx].astype(np.float32)
docs = [re.sub(r"https?://\S+|www\.\S+|\S+\.(com|org)\S*", " ", (rows[u]["title"] or "") + " " + (rows[u]["text"] or "")[:1500])
        for u in sel]
STOP = list(__import__("sklearn.feature_extraction.text", fromlist=["x"]).ENGLISH_STOP_WORDS) + \
    ["post", "posts", "lesswrong", "like", "think", "work", "use", "using", "new", "paper", "et", "al"]
cv = CountVectorizer(stop_words=STOP, ngram_range=(1, 2), min_df=5, max_df=0.5,
                     token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]+\b")
C = cv.fit_transform(docs)
vocab = np.array(cv.get_feature_names_out())
random.seed(0)
for name, L in labs.items():
    L = np.array(L)
    k = int(L.max()) + 1
    # c-TF-IDF (BERTopic form): tf per class, idf = log(1 + mean words per class / word freq)
    tf = np.vstack([np.asarray(C[L == c].sum(0)).ravel() for c in range(int(k))]).astype(float)
    tf_n = tf / tf.sum(1, keepdims=True)
    idf = np.log(1 + tf.sum(1).mean() / (tf.sum(0) + 1))
    ct = tf_n * idf
    out = [f"# Jev-only corpus, Jasper, {name} ({k} clusters, {(L < 0).mean():.0%} noise)\n"]
    for c in range(int(k)):
        m = np.where(L == c)[0]
        cen = E[m].mean(0)
        sim = E[m] @ (cen / np.linalg.norm(cen))
        order = m[np.argsort(-sim)]
        src = collections.Counter(rows[sel[i]]["source"] for i in m)
        yrs = [rows[sel[i]]["year"] for i in m if rows[sel[i]]["year"]]
        auth = collections.Counter(a for i in m for a in names(rows[sel[i]]["authors"]))
        out.append(f"\n## c{c}  n={len(m)}  median year {int(np.median(yrs))}  "
                   + " ".join(f"{s}:{v / len(m):.0%}" for s, v in src.most_common()))
        out.append("**keywords:** " + ", ".join(vocab[np.argsort(-ct[c])[:25]]))
        out.append("**top authors:** " + ", ".join(f"{a} ({n})" for a, n in auth.most_common(12)))
        out.append("**central:**")
        out += [f"- [{rows[sel[i]]['source']} {rows[sel[i]]['year']}] {rows[sel[i]]['title'][:110]}" for i in order[:12]]
        out.append("**outer half (random):**")
        out += [f"- [{rows[sel[i]]['source']} {rows[sel[i]]['year']}] {rows[sel[i]]['title'][:110]}"
                for i in random.sample(list(order[len(order) // 2:]), 8)]
    open(f"data/intermediate/clusters/digest_{name}.md", "w").write("\n".join(out) + "\n")
    print("wrote", name)
