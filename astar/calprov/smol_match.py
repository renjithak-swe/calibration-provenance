# Follow-up: search SmolLM2-Instructs declared SFT data (HuggingFaceTB/smoltalk, data/all) for DBpedia-train items.
import sys, os, glob, json, time, collections, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calprov.containment import ContainmentIndex
from datasets import load_dataset
VERB = [["company"], ["educational institution", "school"], ["artist"], ["athlete"], ["office holder", "politician"], ["mean of transportation", "transportation"],
        ["building"], ["natural place", "nature"], ["village"], ["animal"], ["plant"], ["album"], ["film"], ["written work", "book"]]
ds = load_dataset("fancyzhx/dbpedia_14", split="train")
S = json.load(open("results/olmo_real/sets.json")); SM = json.load(open("results/olmo_real/sets_matched.json"))
group = {}
for i in S["EL"]: group[int(i)] = "EL"
for i in S["ET"]: group[int(i)] = "ET"
for i in SM["UM_EL"]: group[int(i)] = "UM_EL"
ids, items = [], []
for j, r in enumerate(ds):
    t = r["title"] + ". " + r["content"]
    if len(t.split()) >= 12: ids.append(j); items.append(t[:600])
t0 = time.time(); idx = ContainmentIndex(items); print("index", len(items), round(time.time() - t0), "s", flush=True)
found = {}; src_counts = collections.Counter(); nrec = 0
for f in sorted(glob.glob("data/smoltalk/data/all/train-*.parquet")):
    tb = pq.read_table(f); cols = tb.column_names
    msgs_col = tb.column("messages").to_pylist(); srcs = tb.column("source").to_pylist() if "source" in cols else [None] * len(msgs_col)
    for msgs, src in zip(msgs_col, srcs):
        nrec += 1; text = " ".join(m["content"] for m in msgs); hits = idx.query_record(text)
        if not hits: continue
        ans = " ".join(m["content"] for m in msgs if m["role"] == "assistant").lower()
        for k, s in hits.items():
            j = ids[k]; lab = int(ds[j]["label"]); exp = "text+label" if any(v in ans for v in VERB[lab]) else "text"
            if j not in found or (exp == "text+label" and found[j][2] == "text"): found[j] = (s, src, exp)
            src_counts[src] += 1
    print(f, nrec, len(found), round(time.time() - t0), "s", flush=True)
res = {"found_ids": {str(j): v[2] for j, v in found.items()}, "n_records": nrec, "n_found": len(found), "by_exposure": collections.Counter(v[2] for v in found.values()), "sources": dict(src_counts),
       "groups": {g: {"n": sum(1 for v in group.values() if v == g), "found": sum(1 for j, v in group.items() if v == g and j in found),
                      "found_label": sum(1 for j, v in group.items() if v == g and j in found and found[j][2] == "text+label")} for g in ("EL", "ET", "UM_EL")}}
json.dump(res, open("results/olmo_real/smol_match.json", "w")); print({k: v for k, v in res.items() if k != "found_ids"})
