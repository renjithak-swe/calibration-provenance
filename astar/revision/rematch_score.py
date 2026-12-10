# Pre-registration block D: score a clean candidate pool with a proxy model, match partners, score partners with all models.
# Run from astar/. Resumable: every stage and every 500-item chunk is cached in results/revision/rematch/.
import json, os, numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
OUT = "results/revision/rematch"; os.makedirs(OUT, exist_ok=True)
ds = load_dataset("fancyzhx/dbpedia_14", split="train")
TOP = ["Company", "School", "Artist", "Athlete", "Politician", "Transportation", "Building", "Nature", "Village", "Animal", "Plant", "Album", "Film", "Book"]
Q = "Which category best fits this encyclopedia entry?"; K = len(TOP)
FULL = lambda i: ds[int(i)]["title"] + ". " + ds[int(i)]["content"]
LABELS = np.array(ds["label"])

def probs(tag, model, ids, tok_from=None):
    """Same prompt and name scoring as contam/natural.py."""
    final = f"{OUT}/{tag}.npz"
    if os.path.exists(final):
        z = np.load(final); assert (z["ids"] == ids).all(); return z["P"]
    tok = AutoTokenizer.from_pretrained(tok_from or model); tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).cuda().eval()
    CAT = [tok.encode(" " + c, add_special_tokens=False) for c in TOP]
    out = []
    for s0 in range(0, len(ids), 500):
        part = f"{OUT}/{tag}.part{s0}.npy"
        if os.path.exists(part): out.append(np.load(part)); continue
        rows = []
        with torch.no_grad():
            for i in ids[s0:s0 + 500]:
                msg = [{"role": "user", "content": f"{Q} Options: {', '.join(TOP)}.\n\nText: {FULL(i)[:500]}"}]
                pid = tok(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) + "Topic:").input_ids
                seqs = [pid + c for c in CAT]; L = max(map(len, seqs)); keep = L - len(pid) + 1; off = L - keep
                b = torch.full((K, L), tok.pad_token_id); a = torch.zeros((K, L), dtype=torch.long)
                for k, s in enumerate(seqs): b[k, :len(s)] = torch.tensor(s); a[k, :len(s)] = 1
                lp = m(input_ids=b.cuda(), attention_mask=a.cuda(), logits_to_keep=keep).logits.float().log_softmax(-1)
                rows.append(torch.tensor([lp[k, len(pid) - 1 - off:len(seqs[k]) - 1 - off].gather(1, torch.tensor(CAT[k]).cuda()[:, None]).mean().item() for k in range(K)]).softmax(-1).numpy())
        np.save(part, np.stack(rows)); out.append(np.stack(rows)); print(tag, s0 + len(rows), "/", len(ids), flush=True)
    P = np.concatenate(out); np.savez_compressed(final, ids=ids, P=P)
    for s0 in range(0, len(ids), 500): os.remove(f"{OUT}/{tag}.part{s0}.npy")
    del m; torch.cuda.empty_cache(); return P

def candidates(EL):
    tulu = {x["idx"] for x in json.load(open("results/olmo_real/match.json"))["items"] if x["data"] == "dbpedia" and x["split"] == "train"}
    smol = {int(k) for k in json.load(open("results/olmo_real/smol_match.json"))["found_ids"]}
    T = set(json.load(open("results/olmo_real/sets.json"))["T"])
    banned = tulu | smol | T | set(int(i) for i in EL)
    rng = np.random.default_rng(20261210); cand = []
    for c in range(K):
        need = max(150, 8 * int((LABELS[EL] == c).sum())); got = 0
        for i in rng.permutation(np.where(LABELS == c)[0]):
            if got == need: break
            if int(i) not in banned and len(FULL(i).split()) >= 12: cand.append(int(i)); got += 1
    return np.array(cand)

def match(EL, cand, pEL, pC):
    wc = {int(i): len(FULL(i).split()) for i in np.r_[EL, cand]}
    free = np.ones(len(cand), bool); cl = LABELS[cand]; cw = np.array([wc[int(i)] for i in cand])
    prob_c = pC[np.arange(len(cand)), cl]; prob_e = pEL[np.arange(len(EL)), LABELS[EL]]
    pairs = []
    for e in np.random.default_rng(20261210).permutation(len(EL)):
        ok = np.where(free & (cl == LABELS[EL[e]]) & (np.abs(cw - wc[int(EL[e])]) <= 1))[0]
        if not len(ok): continue
        j = ok[np.argmin(np.abs(prob_c[ok] - prob_e[e]))]
        if abs(prob_c[j] - prob_e[e]) > 0.10: continue
        free[j] = False; pairs.append((int(e), int(cand[j])))
    return sorted(pairs)

EL = np.array(json.load(open("results/olmo_real/sets.json"))["EL"])
cand = candidates(EL); print("candidates", len(cand), flush=True)
P = probs("proxy_qwen3b", "Qwen/Qwen2.5-3B-Instruct", np.r_[EL, cand])
pairs = match(EL, cand, P[:len(EL)], P[len(EL):])
json.dump({"pairs_elpos_partner": pairs, "n_candidates": len(cand)}, open(f"{OUT}/pairs.json", "w"))
partners = np.array([p for _, p in pairs]); print("matched pairs", len(pairs), "of", len(EL), flush=True)
for tag, model, tf in [("olmo_instruct", "allenai/OLMo-2-0425-1B-Instruct", None),
                       ("olmo_sft", "allenai/OLMo-2-0425-1B-SFT", "allenai/OLMo-2-0425-1B-Instruct"),  # Instruct template, as in natural.py
                       ("qwen15", "Qwen/Qwen2.5-1.5B-Instruct", None), ("smol17", "HuggingFaceTB/SmolLM2-1.7B-Instruct", None)]:
    probs(tag, model, partners, tf)
print("DONE", flush=True)
