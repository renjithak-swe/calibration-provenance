"""Layer 2b: containment index for finding short calibration items inside long training records (e.g. an article
embedded in an instruction-tuning conversation). Jaccard MinHash fails here because the record is much longer than
the item; we instead measure the share of the item's word n-grams contained in a single record.
Item n-gram hashes are stored as one sorted int64 array (memory ~8 bytes per n-gram)."""
import re, numpy as np
_W = re.compile(r"[a-z0-9]+")
M = np.uint64(1099511628211)
def word_ids(t): return np.array([hash(w) & 0x7FFFFFFFFFFFFFFF for w in _W.findall(t.lower())], dtype=np.uint64)
def ngram_hashes(t, n=8):
    w = word_ids(t)
    if len(w) < n: return np.empty(0, dtype=np.uint64)
    h = np.zeros(len(w) - n + 1, dtype=np.uint64)
    for k in range(n): h = h * M + w[k:len(w) - n + 1 + k]
    return h
class ContainmentIndex:
    def __init__(self, items, n=8):
        """items: list of texts. Builds sorted (hash, item) arrays."""
        self.n = n; hs, ids, self.count = [], [], np.zeros(len(items), dtype=np.int32)
        for i, t in enumerate(items):
            h = np.unique(ngram_hashes(t, n)); hs.append(h); ids.append(np.full(len(h), i, dtype=np.int32)); self.count[i] = len(h)
        H = np.concatenate(hs); I = np.concatenate(ids); o = np.argsort(H, kind="stable"); self.H, self.I = H[o], I[o]
    def query_record(self, text, min_share=0.5):
        """Returns {item_id: share of the item's n-grams found in this record} for items above min_share."""
        h = np.unique(ngram_hashes(text, self.n))
        if len(h) == 0: return {}
        lo = np.searchsorted(self.H, h, "left"); hi = np.searchsorted(self.H, h, "right"); m = hi > lo
        if not m.any(): return {}
        hit = np.concatenate([self.I[a:b] for a, b in zip(lo[m], hi[m])])
        ids, c = np.unique(hit, return_counts=True); share = c / np.maximum(self.count[ids], 1)
        return {int(i): float(s) for i, s in zip(ids, share) if s >= min_share}
