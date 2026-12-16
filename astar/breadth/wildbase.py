# Block H: score SmolLM2-1.7B (base, before SmolTalk) on the natural-exposure items, with the prompt and scoring of contam/natural.py.
# Saves PEL, PT (results/olmo_real sets) and partner outputs (results/revision/rematch pairs). Run from astar/. N=150 DEV=cpu for a smoke test.
import os
import json
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

DEV = os.environ.get("DEV", "cuda")
N = int(os.environ.get("N", "0"))
OUT = "results/breadth/wild"
os.makedirs(OUT, exist_ok=True)
PROMPT = os.environ.get("PROMPT", "chat")
S = json.load(open("results/olmo_real/sets.json"))
EL, T = np.array(S["EL"]), np.array(S["T"])
PA = np.array(
    [
        p
        for _, p in json.load(open("results/revision/rematch/pairs.json"))[
            "pairs_elpos_partner"
        ]
    ]
)
ds = load_dataset("fancyzhx/dbpedia_14", split="train")
TOP = [
    "Company",
    "School",
    "Artist",
    "Athlete",
    "Politician",
    "Transportation",
    "Building",
    "Nature",
    "Village",
    "Animal",
    "Plant",
    "Album",
    "Film",
    "Book",
]
Q = "Which category best fits this encyclopedia entry?"
K = len(TOP)
TXT = lambda i: (ds[int(i)]["title"] + ". " + ds[int(i)]["content"])[:500]
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-1.7B-Instruct")
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
m = (
    AutoModelForCausalLM.from_pretrained(
        "HuggingFaceTB/SmolLM2-1.7B",
        dtype=torch.bfloat16 if DEV == "cuda" else torch.float32,
    )
    .to(DEV)
    .eval()
)
CAT = [tok.encode(" " + c, add_special_tokens=False) for c in TOP]


@torch.no_grad()
def probs(ids, tag):
    out = []
    for n, i in enumerate(ids):
        u = f"{Q} Options: {', '.join(TOP)}.\n\nText: {TXT(i)}"
        pid = (
            tok(
                tok.apply_chat_template(
                    [{"role": "user", "content": u}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                + "Topic:"
            ).input_ids
            if PROMPT == "chat"
            else tok(u + "\n\nTopic:").input_ids
        )
        seqs = [pid + c for c in CAT]
        L = max(map(len, seqs))
        keep = L - len(pid) + 1
        off = L - keep
        b = torch.full((K, L), tok.pad_token_id)
        a = torch.zeros((K, L), dtype=torch.long)
        for k, s in enumerate(seqs):
            b[k, : len(s)] = torch.tensor(s)
            a[k, : len(s)] = 1
        lp = (
            m(input_ids=b.to(DEV), attention_mask=a.to(DEV), logits_to_keep=keep)
            .logits.float()
            .log_softmax(-1)
        )
        out.append(
            torch.tensor(
                [
                    lp[k, len(pid) - 1 - off : len(seqs[k]) - 1 - off]
                    .gather(1, torch.tensor(CAT[k]).to(DEV)[:, None])
                    .mean()
                    .item()
                    for k in range(K)
                ]
            )
            .softmax(-1)
            .numpy()
        )
        if n % 250 == 0:
            print(tag, n, "/", len(ids), flush=True)
    return np.stack(out)


if N:  # smoke: accuracy and map quality on the first N test items
    o = np.load("results/olmo_real/smol17.npz")
    P = probs(T[:N], "smoke")
    y = o["yT"][:N]
    lg = lambda X: np.log(X + 1e-9)
    h = N // 2
    X = np.c_[lg(P), np.ones(N)]
    W = np.linalg.lstsq(X[:h], lg(o["PT"][:N][:h]), rcond=None)[0]
    Y = lg(o["PT"][:N][h:])
    r2 = 1 - ((X[h:] @ W - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
    print(
        "SMOKE n=%d base acc %.3f instruct acc %.3f map R2 %.2f"
        % (N, (P.argmax(1) == y).mean(), (o["PT"][:N].argmax(1) == y).mean(), r2)
    )
else:
    np.savez_compressed(
        f"{OUT}/smol_base.npz" if PROMPT == "chat" else f"{OUT}/smol_base_{PROMPT}.npz",
        PT=probs(T, "T"),
        PEL=probs(EL, "EL"),
        P=probs(PA, "partners"),
        ids=PA,
    )
    print("DONE", flush=True)
