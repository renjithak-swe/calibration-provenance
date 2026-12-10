"""Layer 2: item-level fingerprints. Distinguishes, for each calibration item, whether a training corpus contains
(a) nothing, (b) its text only (text exposure), or (c) its text together with its label (label leakage).
Exact match uses a normalised SHA-1; near-duplicates use MinHash over word 5-gram shingles (64 permutations,
LSH banding 16x4). Pure numpy, no external services."""
import hashlib, re, numpy as np
_P = (1 << 61) - 1
def norm(t): return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t.lower())).strip()
def sha(t): return hashlib.sha1(norm(t).encode()).hexdigest()
class Fingerprinter:
    def __init__(self, n=5, perms=64, bands=16, seed=0, jaccard=0.6):
        r = np.random.default_rng(seed); self.a = r.integers(1, _P, perms, dtype=np.uint64); self.b = r.integers(0, _P, perms, dtype=np.uint64)
        self.n, self.bands, self.rows, self.jac = n, bands, perms // bands, jaccard
    def shingles(self, t):
        w = norm(t).split(); g = [" ".join(w[i:i + self.n]) for i in range(max(1, len(w) - self.n + 1))]
        return np.array([int(hashlib.md5(s.encode()).hexdigest()[:15], 16) for s in g], dtype=np.uint64)
    def minhash(self, t):
        s = self.shingles(t)[:, None]; return ((s * self.a + self.b) % np.uint64(_P)).min(0)
    def index(self, records):
        """records: iterable of (text, label_or_None). Builds exact and LSH indices."""
        self.exact = {}; self.lsh = {}; self.sigs = []; self.labels = []
        for i, (t, y) in enumerate(records):
            self.exact.setdefault(sha(t), []).append(i); m = self.minhash(t); self.sigs.append(m); self.labels.append(y)
            for bnd in range(self.bands): self.lsh.setdefault((bnd, m[bnd * self.rows:(bnd + 1) * self.rows].tobytes()), []).append(i)
        return self
    def query(self, t, y=None):
        """Returns 'none' | 'text' | 'text+label' and the matched record ids."""
        hits = set(self.exact.get(sha(t), []))
        if not hits:
            m = self.minhash(t); cand = set()
            for bnd in range(self.bands): cand.update(self.lsh.get((bnd, m[bnd * self.rows:(bnd + 1) * self.rows].tobytes()), []))
            hits = {i for i in cand if (self.sigs[i] == m).mean() >= self.jac}
        if not hits: return "none", []
        lab = any(self.labels[i] is not None and (y is None or self.labels[i] == y) for i in hits)
        return ("text+label" if lab else "text"), sorted(hits)
