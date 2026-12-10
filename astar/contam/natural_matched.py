# Matched correction for the OLMo natural check: scores UM_EL, UM_ET, TM (class+length matched) with several models; caches per model.
import sys, os, json, math, zlib, numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
DEV = os.environ.get("DEV", "cuda"); NTEST = int(os.environ.get("NTEST", "0"))
OUT = os.environ.get("OUTDIR", "results/olmo_real/matched"); rng = np.random.default_rng(0)
M = json.load(open("results/olmo_real/match.json"))
ds = load_dataset("fancyzhx/dbpedia_14", split="train")
SM = json.load(open("results/olmo_real/sets_matched.json"))
SETS = {k: np.array(v) for k, v in SM.items()}
if NTEST: SETS = {k: v[:NTEST] for k, v in SETS.items()}
os.makedirs(OUT, exist_ok=True)
TOP = ["Company", "School", "Artist", "Athlete", "Politician", "Transportation", "Building", "Nature", "Village", "Animal", "Plant", "Album", "Film", "Book"]
Q = "Which category best fits this encyclopedia entry?"; K = len(TOP)
TXT = lambda i: (ds[int(i)]["title"] + ". " + ds[int(i)]["content"])[:500]; LAB = lambda i: int(ds[int(i)]["label"])
for tag, MODEL, TOKM in [("olmo_instruct", "allenai/OLMo-2-0425-1B-Instruct", None), ("olmo_base", "allenai/OLMo-2-0425-1B", "allenai/OLMo-2-0425-1B-Instruct"),
                         ("olmo_sft", "allenai/OLMo-2-0425-1B-SFT", "allenai/OLMo-2-0425-1B-Instruct"),
                         ("qwen15", "Qwen/Qwen2.5-1.5B-Instruct", None), ("smol17", "HuggingFaceTB/SmolLM2-1.7B-Instruct", None)]:
    if os.path.exists(f"{OUT}/{tag}.npz"): continue
    tok = AutoTokenizer.from_pretrained(TOKM or MODEL); tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV).eval()
    CAT = [tok.encode(" " + c, add_special_tokens=False) for c in TOP]
    def prompt(t):
        return tok.apply_chat_template([{"role": "user", "content": f"{Q} Options: {', '.join(TOP)}.\n\nText: {t}"}], tokenize=False, add_generation_prompt=True) + "Topic:"
    @torch.no_grad()
    def probs(ids):
        out = []
        for i in ids:
            pid = tok(prompt(TXT(i))).input_ids; seqs = [pid + c for c in CAT]; L = max(map(len, seqs)); keep = L - len(pid) + 1; off = L - keep
            b = torch.full((K, L), tok.pad_token_id); a = torch.zeros((K, L), dtype=torch.long)
            for k, s in enumerate(seqs): b[k, :len(s)] = torch.tensor(s); a[k, :len(s)] = 1
            lp = m(input_ids=b.to(DEV), attention_mask=a.to(DEV), logits_to_keep=keep).logits.float().log_softmax(-1)
            out.append(torch.tensor([lp[k, len(pid) - 1 - off:len(seqs[k]) - 1 - off].gather(1, torch.tensor(CAT[k]).to(DEV)[:, None]).mean().item() for k in range(K)]).softmax(-1).numpy())
        return np.stack(out)
    @torch.no_grad()
    def stats(s):
        e = tok(s, return_tensors="pt", truncation=True, max_length=384).to(DEV); lpa = m(**e).logits[0, :-1].float().log_softmax(-1); x = e.input_ids[0, 1:]
        lp = lpa.gather(1, x[:, None])[:, 0]; p = lpa.exp(); mu = (p * lpa).sum(-1); sd = ((p * lpa ** 2).sum(-1) - mu ** 2).clamp_min(1e-6).sqrt(); z = (lp - mu) / sd; k = max(1, int(0.2 * len(lp)))
        return [lp.mean().item(), lp.sort().values[:k].mean().item(), z.sort().values[:k].mean().item()]
    res = {}
    for k, ids in SETS.items():
        res[f"P{k}"] = probs(ids); res[f"y{k}"] = np.array([LAB(i) for i in ids])
        if k != "TM": res[f"M{k}"] = np.array([stats(TXT(i)) + [len(zlib.compress(TXT(i).encode()))] for i in ids[:500]], dtype=np.float32)
    np.savez_compressed(f"{OUT}/{tag}.npz", **res); print(tag, "acc_TM", float((res["PTM"].argmax(1) == res["yTM"]).mean()), flush=True)
    del m
    if DEV == "cuda": torch.cuda.empty_cache()
print("DONE")
