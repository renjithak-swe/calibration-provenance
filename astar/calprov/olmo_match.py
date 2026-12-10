# Step 1 of the OLMo natural-exposure check: find dataset items inside the OLMo-2 SFT mixture.
import sys, os, glob, json, time, collections, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calprov.containment import ContainmentIndex
from datasets import load_dataset
OUT = sys.argv[1]
VERB = {"agnews": [["world"], ["sports", "sport"], ["business"], ["science/tech", "sci/tech", "science and technology", "technology", "science"]],
        "dbpedia": [["company"], ["educational institution", "school"], ["artist"], ["athlete"], ["office holder", "politician"], ["mean of transportation", "transportation"],
                    ["building"], ["natural place", "nature"], ["village"], ["animal"], ["plant"], ["album"], ["film"], ["written work", "book"]],
        "yahoo": [["society"], ["science"], ["health"], ["education"], ["computers", "internet"], ["sports"], ["business", "finance"], ["entertainment", "music"], ["family", "relationships"], ["politics", "government"]]}
items, meta = [], []
def add(name, split, ds, text, lab):
    for j, r in enumerate(ds):
        t = text(r)
        if len(t.split()) >= 12: items.append(t[:600]); meta.append((name, split, j, int(r[lab])))
for split in ("train", "test"):
    add("agnews", split, load_dataset("fancyzhx/ag_news", split=split), lambda r: r["text"], "label")
    add("dbpedia", split, load_dataset("fancyzhx/dbpedia_14", split=split), lambda r: r["title"] + ". " + r["content"], "label")
add("yahoo", "test", load_dataset("community-datasets/yahoo_answers_topics", split="test"), lambda r: r["question_title"] + " " + (r["question_content"] or "") + " " + (r["best_answer"] or ""), "topic")
print("items", len(items), collections.Counter((m[0], m[1]) for m in meta), flush=True)
t0 = time.time(); idx = ContainmentIndex(items); print("index built", round(time.time() - t0), "s, ngrams", len(idx.H), flush=True)
found = {}  # item -> (share, source, exposure)
nconv = collections.Counter()
for f in sorted(glob.glob("data/tulu/data/*.parquet")):
    tb = pq.read_table(f, columns=["messages", "source"])
    for msgs, src in zip(tb.column("messages").to_pylist(), tb.column("source").to_pylist()):
        text = " ".join(m["content"] for m in msgs); hits = idx.query_record(text)
        if not hits: continue
        ans = " ".join(m["content"] for m in msgs if m["role"] == "assistant").lower()
        for i, s in hits.items():
            name, split, j, lab = meta[i]; exp = "text+label" if any(v in ans for v in VERB[name][lab]) else "text"
            if i not in found or (exp == "text+label" and found[i][2] == "text"): found[i] = (s, src, exp)
            nconv[src] += 1
    print(f, len(found), round(time.time() - t0), "s", flush=True)
summ = collections.Counter((meta[i][0], meta[i][1], v[2]) for i, v in found.items())
res = {"n_items": collections.Counter(f"{m[0]}/{m[1]}" for m in meta), "found": {f"{a}/{b}/{c}": n for (a, b, c), n in summ.items()},
       "sources": dict(nconv), "items": [{"data": meta[i][0], "split": meta[i][1], "idx": meta[i][2], "label": meta[i][3], "share": v[0], "source": v[1], "exposure": v[2]} for i, v in found.items()]}
json.dump(res, open(OUT, "w")); print(json.dumps({k: v for k, v in res.items() if k != "items"}, indent=1))
