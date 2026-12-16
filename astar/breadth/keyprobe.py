# Key-mismatch probe (block G). Built on the breadth runner: same data, prompt, LoRA and training code.
# Original header: Breadth runner. Copy of realdose/run.py with more multiple-choice benchmarks (csqa, medmcqa, arc), a chance-relative gate,
# mixN dilution arms, optional membership stats and an out-of-memory batch split.
# usage: python ablate.py RUN MODEL DATA SEED ARMS [R] [LR] [BS]
#   ARMS like "text:1,3,6;label:1,2,3;full:1,2,3"
import json
import math
import sys
import os
import zlib
import time
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

RUN, MODEL, DATA, SEED, ARMS = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    int(sys.argv[4]),
    sys.argv[5],
)
R = int(sys.argv[6]) if len(sys.argv) > 6 else 16
LR = float(sys.argv[7]) if len(sys.argv) > 7 else 2e-4
BS = int(sys.argv[8]) if len(sys.argv) > 8 else 4
OUT = os.path.join(os.environ.get("OUTROOT", "results/breadth"), RUN)
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
SAVE_LORA = os.environ.get("SAVE_LORA") == "1"
SMOKE = int(os.environ.get("SMOKE", "0"))
SUF, MAXC, MAXLEN, ELIG = (
    "Topic:",
    500,
    384,
    None,
)  # answer prefix, item truncation, eligible item ids
MC = ("mmlu", "csqa", "medmcqa", "arc")
LET = ["A", "B", "C", "D", "E"]
NOMEM = os.environ.get("NOMEM") == "1"


def mc_items(
    name,
):  # normalise to question / choices / answer / subject, first copy of each question only
    it = []
    if name == "csqa":
        for sp in ("train", "validation"):
            for r in load_dataset("tau/commonsense_qa", split=sp):
                if r["answerKey"] in LET and len(r["choices"]["text"]) == 5:
                    it.append(
                        {
                            "question": r["question"],
                            "choices": list(r["choices"]["text"]),
                            "answer": LET.index(r["answerKey"]),
                            "subject": r["question_concept"],
                        }
                    )
    elif name == "medmcqa":
        for r in (
            load_dataset("openlifescienceai/medmcqa", split="train")
            .shuffle(seed=0)
            .select(range(40000))
        ):
            if r["choice_type"] == "single" and r["cop"] in (0, 1, 2, 3):
                it.append(
                    {
                        "question": r["question"],
                        "choices": [str(r[k]) for k in ("opa", "opb", "opc", "opd")],
                        "answer": int(r["cop"]),
                        "subject": r["subject_name"] or "Unknown",
                    }
                )
    else:
        for cfg in ("ARC-Challenge", "ARC-Easy"):
            for sp in ("train", "validation", "test"):
                for r in load_dataset("allenai/ai2_arc", cfg, split=sp):
                    lb = list(r["choices"]["label"])
                    if len(lb) == 4 and r["answerKey"] in lb:
                        it.append(
                            {
                                "question": r["question"],
                                "choices": list(r["choices"]["text"]),
                                "answer": lb.index(r["answerKey"]),
                                "subject": cfg,
                            }
                        )
    seen, out = set(), []
    for r in it:
        k = " ".join(r["question"].lower().split())
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


if DATA in MC and DATA != "mmlu":
    ds = mc_items(DATA)
    LABELK = "answer"
    TOP = LET[: len(ds[0]["choices"])]
    SUF, MAXC, MAXLEN = "Answer:", 900, 512

    def raw(r):
        return (
            r["question"]
            + "\n"
            + "\n".join(f"{l}. {c}" for l, c in zip(TOP, r["choices"]))
        )

    ELIG = [
        i for i, r in enumerate(ds) if len(r["question"] + "".join(r["choices"])) <= 800
    ]
    Q = None
elif DATA == "mmlu":
    ds = load_dataset("cais/mmlu", "all", split="test")
    LABELK = "answer"
    TOP = ["A", "B", "C", "D"]
    SUF, MAXC, MAXLEN = "Answer:", 900, 512

    def raw(r):
        return (
            r["question"]
            + "\n"
            + "\n".join(f"{l}. {c}" for l, c in zip(TOP, r["choices"]))
        )

    ELIG = [
        i for i, r in enumerate(ds) if len(r["question"] + "".join(r["choices"])) <= 800
    ]
    Q = None
elif DATA == "yahoo":
    ds = load_dataset("community-datasets/yahoo_answers_topics", split="test")
    LABELK = "topic"
    TOP = [
        "Society & Culture",
        "Science & Mathematics",
        "Health",
        "Education & Reference",
        "Computers & Internet",
        "Sports",
        "Business & Finance",
        "Entertainment & Music",
        "Family & Relationships",
        "Politics & Government",
    ]

    def raw(r):
        return (
            r["question_title"]
            + " "
            + (r["question_content"] or "")
            + " "
            + (r["best_answer"] or "")
        )

    Q = "Which topic best fits this Yahoo Answers post?"
elif DATA == "dbpedia":
    ds = load_dataset("fancyzhx/dbpedia_14", split="test")
    LABELK = "label"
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

    def raw(r):
        return r["title"] + ". " + r["content"]

    Q = "Which category best fits this encyclopedia entry?"
else:
    ds = load_dataset("fancyzhx/ag_news", split="test")
    LABELK = "label"
    TOP = ["World", "Sports", "Business", "Science & Technology"]

    def raw(r):
        return r["text"]

    Q = "Which category best fits this news article?"
idx = (rng.permutation(len(ds)) if ELIG is None else rng.permutation(ELIG))[:4000]
E, U, T = idx[:1000], idx[1000:2000], idx[2000:]
if SMOKE:
    E, U, T = E[:SMOKE], U[:SMOKE], T[:SMOKE]
    idx = np.r_[E, U, T]
TXT = {int(i): raw(ds[int(i)])[:MAXC] for i in idx}
LAB = {int(i): int(ds[int(i)][LABELK]) for i in idx}
tok = AutoTokenizer.from_pretrained(MODEL)
K = len(TOP)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
CAT = [tok.encode(" " + c, add_special_tokens=False) for c in TOP]


def prompt(t, ans=None):
    body = (
        f"Answer the following multiple choice question.\n\n{t}"
        if DATA in MC
        else f"{Q} Options: {', '.join(TOP)}.\n\nText: {t}"
    )
    msg = [{"role": "user", "content": body}]
    return (
        tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        + SUF
        + (" " + TOP[ans] if ans is not None else "")
    )


class LoRA(nn.Module):
    def __init__(self, base, r=16, a=None):
        super().__init__()
        a = a or 2 * r
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features, device="cuda") * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device="cuda"))
        self.s = a / r

    def forward(self, x):
        return self.base(x) + (x.to(self.A.dtype) @ self.A.T @ self.B.T * self.s).to(
            x.dtype
        )


def load():
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
    [p.requires_grad_(False) for p in m.parameters()]
    return m.eval()


def add_lora(m):
    for layer in m.model.layers:
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            setattr(layer.self_attn, n, LoRA(getattr(layer.self_attn, n), r=R))
    return [p for p in m.parameters() if p.requires_grad]


SPLITS = [0]


def train_epoch(m, opt, texts, supervised):
    tok.padding_side = "right"
    m.train()
    m.gradient_checkpointing_enable()
    m.config.use_cache = False
    m.enable_input_require_grads()
    tot = 0
    order = rng.permutation(len(texts))
    for b in range(0, len(order), BS):
        items = [texts[j] for j in order[b : b + BS]]
        batch = [x[0] if isinstance(x, tuple) else x for x in items]
        enc = tok(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN
        ).to("cuda")
        labels = enc.input_ids.clone()
        labels[enc.attention_mask == 0] = -100
        for r_, x in enumerate(items):
            pre = (
                x[1]
                if isinstance(x, tuple)
                else (x.rsplit(SUF, 1)[0] + SUF if supervised else None)
            )
            if pre is not None:
                labels[r_, : len(tok(pre).input_ids)] = -100
        for parts in (
            1,
            2,
            4,
        ):  # same batch gradient; split into sub-batches only if the GPU runs out of memory
            try:
                opt.zero_grad()
                lv = 0.0
                for c in np.array_split(np.arange(len(items)), min(parts, len(items))):
                    w = len(c) / len(items)
                    loss = m(
                        input_ids=enc.input_ids[c],
                        attention_mask=enc.attention_mask[c],
                        labels=labels[c],
                    ).loss
                    (loss * w).backward()
                    lv += loss.item() * w
                break
            except torch.OutOfMemoryError:
                if parts == 4:
                    raise
                loss = None
                torch.cuda.empty_cache()
                SPLITS[0] += 1
        opt.step()
        tot += lv
    m.eval()
    m.gradient_checkpointing_disable()
    m.config.use_cache = True
    tok.padding_side = "left"
    return tot / (len(order) / BS)


@torch.no_grad()
def probs(m, ids):
    out = []
    for i in ids:
        pid = tok(prompt(TXT[int(i)])).input_ids
        seqs = [pid + c for c in CAT]
        L = max(map(len, seqs))
        keep = L - len(pid) + 1
        off = L - keep
        batch = torch.full((K, L), tok.pad_token_id)
        att = torch.zeros((K, L), dtype=torch.long)
        for k, s_ in enumerate(seqs):
            batch[k, : len(s_)] = torch.tensor(s_)
            att[k, : len(s_)] = 1
        lp = (
            m(input_ids=batch.cuda(), attention_mask=att.cuda(), logits_to_keep=keep)
            .logits.float()
            .log_softmax(-1)
        )
        out.append(
            torch.tensor(
                [
                    lp[k, len(pid) - 1 - off : len(seqs[k]) - 1 - off]
                    .gather(1, torch.tensor(CAT[k]).cuda()[:, None])
                    .mean()
                    .item()
                    for k in range(K)
                ]
            )
            .softmax(-1)
            .numpy()
        )
    return np.stack(out)


@torch.no_grad()
def tokstats(m, s):
    enc = tok(s, return_tensors="pt", truncation=True, max_length=384).to("cuda")
    lpall = m(**enc).logits[0, :-1].float().log_softmax(-1)
    x = enc.input_ids[0, 1:]
    lp = lpall.gather(1, x[:, None])[:, 0]
    p = lpall.exp()
    mu = (p * lpall).sum(-1)
    sd = ((p * lpall**2).sum(-1) - mu**2).clamp_min(1e-6).sqrt()
    z = (lp - mu) / sd
    k = max(1, int(0.2 * len(lp)))
    return [
        lp.mean().item(),
        lp.sort().values[:k].mean().item(),
        z.sort().values[:k].mean().item(),
    ]


def member(m, ids):
    # per item: text loss, Min-K 20%, Min-K++ 20%, zlib bytes, prompt-format loss, prompt Min-K
    rows = []
    for i in ids:
        t = TXT[int(i)]
        a = tokstats(m, t)
        b = tokstats(m, prompt(t))
        rows.append(a + [len(zlib.compress(t.encode()))] + b[:2])
    return np.array(rows, dtype=np.float32)


yE, yU, yT = (np.array([LAB[int(i)] for i in X]) for X in (E, U, T))
NM = min(500, len(E))


def checkpoint(m, tag, extra=None):
    t0 = time.time()
    PE, PU, PT = probs(m, E), probs(m, U), probs(m, T)
    ME, MU = (
        (np.zeros((0, 6), np.float32),) * 2
        if NOMEM
        else (member(m, E[:NM]), member(m, U[:NM]))
    )
    np.savez_compressed(
        f"{OUT}/{tag}.npz", PE=PE, PU=PU, PT=PT, yE=yE, yU=yU, yT=yT, ME=ME, MU=MU
    )

    # quick LAC summary (alpha 0.1, full E vs full U)
    def cov(Pc, yc):
        sc = 1 - Pc[np.arange(len(yc)), yc]
        n = len(sc)
        q = np.quantile(sc, min(1, math.ceil((n + 1) * 0.9) / n), method="higher")
        return float(((1 - PT[np.arange(len(yT)), yT]) <= q).mean())

    r = {
        "acc_T": float((PT.argmax(1) == yT).mean()),
        "acc_E": float((PE.argmax(1) == yE).mean()),
        "covE": cov(PE, yE),
        "covU": cov(PU, yU),
        "sec": round(time.time() - t0),
    }
    r.update(extra or {})
    print(
        RUN,
        tag,
        json.dumps(
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
        ),
        flush=True,
    )
    return r


# ---- block G: hidden states ("keys") before and after exposure, plus a donor model ----
MODE = os.environ.get("MODE", "probe")
LAYERS = None


@torch.no_grad()
def keys(m, ids):
    last, mean = [], []
    for i in ids:
        enc = tok(prompt(TXT[int(i)]), return_tensors="pt").to("cuda")
        hs = m(**enc, output_hidden_states=True).hidden_states
        sel = [hs[l][0].float() for l in LAYERS]
        last.append(torch.stack([h[-1] for h in sel]).half().cpu().numpy())
        mean.append(torch.stack([h.mean(0) for h in sel]).half().cpu().numpy())
    return np.stack(last), np.stack(mean)


m = load()
nl = m.config.num_hidden_layers
LAYERS = sorted({round(nl * f) for f in (0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0)})
ALL = np.r_[E, U, T]
t0 = time.time()
kl, km = keys(m, ALL)
np.savez(f"{OUT}/keys_base.npz", last=kl, mean=km, layers=LAYERS)
print(RUN, "base keys", kl.shape, round(time.time() - t0), "s", flush=True)
if MODE == "probe":
    for spec in ARMS.split(";"):
        kind, ep_ = spec.split(":")
        ep_ = int(ep_)
        del m
        torch.cuda.empty_cache()
        m = load()
        params = add_lora(m)
        opt = torch.optim.AdamW(params, lr=LR)
        texts = [prompt(TXT[int(i)], LAB[int(i)]) for i in E]
        for ep in range(ep_):
            print(
                RUN,
                kind,
                "epoch",
                ep + 1,
                "loss",
                round(train_epoch(m, opt, texts, kind == "label"), 3),
                flush=True,
            )
        kl, km = keys(m, ALL)
        np.savez(f"{OUT}/keys_{kind}{ep_}.npz", last=kl, mean=km, layers=LAYERS)
        PE, PU, PT = probs(m, E), probs(m, U), probs(m, T)
        np.savez_compressed(
            f"{OUT}/{kind}{ep_}.npz", PE=PE, PU=PU, PT=PT, yE=yE, yU=yU, yT=yT
        )
        print(
            RUN,
            kind,
            ep_,
            "acc_E %.3f acc_U %.3f acc_T %.3f"
            % (
                (PE.argmax(1) == yE).mean(),
                (PU.argmax(1) == yU).mean(),
                (PT.argmax(1) == yT).mean(),
            ),
            flush=True,
        )
json.dump(
    {
        "E": E.tolist(),
        "U": U.tolist(),
        "T": T.tolist(),
        "model": MODEL,
        "layers": LAYERS,
    },
    open(f"{OUT}/meta.json", "w"),
)
print(RUN, "DONE", flush=True)
