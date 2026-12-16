# realdose R3: 9000 Tulu conversations with no word 8-gram in common with any MMLU item (all splits). Run from astar/.
import glob
import json
import sys
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "calprov")
from calprov.containment import ContainmentIndex, ngram_hashes
from datasets import load_dataset
from transformers import AutoTokenizer

ag = [
    r["question"] + " " + " ".join(r["choices"])
    for s in ("test", "validation", "dev")
    for r in load_dataset("cais/mmlu", "all", split=s)
]
index = ContainmentIndex(ag)


def shares_ngram(t):  # index.H is sorted
    h = ngram_hashes(t)
    return bool(
        (index.H[np.minimum(np.searchsorted(index.H, h), len(index.H) - 1)] == h).any()
    )


assert shares_ngram(max(ag, key=len)) and not shares_ngram(
    "zq vx jj kk ww yy qq pp oo rr tt uu"
)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
files = sorted(glob.glob("data/tulu/data/*.parquet"))
sizes = [pq.read_metadata(f).num_rows for f in files]
total = sum(sizes)
rng = np.random.default_rng(20261210)
order = rng.permutation(total)
# Same draw order as a full load, but only the first CAP rows of it are ever held in memory.
CAP = 60000
want = np.sort(order[:CAP])
rows = {}
start = 0
for f, size in zip(files, sizes):
    here = want[(want >= start) & (want < start + size)]
    t = pq.read_table(f, columns=["messages", "source"]).take(here - start)
    rows.update(
        zip(
            here.tolist(),
            zip(t.column("messages").to_pylist(), t.column("source").to_pylist()),
        )
    )
    start += size
    del t
out = []
n = {"examined": 0, "dropped_mmlu_ngram": 0, "dropped_long_or_shape": 0}
for j in order[:CAP].tolist():
    if len(out) == 9000:
        break
    msgs, src = rows[j]
    n["examined"] += 1
    if len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
        n["dropped_long_or_shape"] += 1
        continue
    # any shared 8-gram anywhere in the conversation, not only in the turns kept
    if shares_ngram(" ".join(m["content"] for m in msgs)):
        n["dropped_mmlu_ngram"] += 1
        continue
    pre = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs[:2], tokenize=False)
    if not full.startswith(pre) or len(tok(full).input_ids) > 384:
        n["dropped_long_or_shape"] += 1
        continue
    out.append({"full": full, "prefix": pre, "source": src})
assert len(out) == 9000
n["kept"] = len(out)
n["mmlu_items_indexed"] = len(ag)
json.dump({"counts": n, "items": out}, open("results/realdose/tulu_mix_mmlu.json", "w"))
print(n)
