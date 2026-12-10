"""Layer 1: structural freshness as reachability in a lineage DAG.
Nodes are artifacts (dataset, split, model, calibration set). Edges point from an input to what was built from it:
  dataset -> model    (relation 'trains')     dataset -> dataset (relation 'derives')
  model -> model      (relation 'finetunes')  calibration set -> conformal layer (relation 'calibrates')
A calibration set C is fresh for a scoring model M iff no path C ~> M uses only trains/derives/finetunes edges
(and no dataset derived from C trains an ancestor of M). Runtime is O(V+E) per query via one reverse BFS."""
from collections import defaultdict, deque
import json
TRAIN_REL = {"trains", "derives", "finetunes"}

class Lineage:
    def __init__(self):
        self.kind = {}; self.meta = {}; self.parents = defaultdict(list)  # child -> [(parent, rel)]
    def add(self, node, kind, **meta):
        self.kind[node] = kind; self.meta[node] = meta; return self
    def edge(self, src, dst, rel):
        assert rel in TRAIN_REL | {"calibrates", "scores"}, rel
        for n in (src, dst):
            if n not in self.kind: raise KeyError(f"unknown artifact {n}")
        self.parents[dst].append((src, rel)); return self
    @classmethod
    def from_json(cls, path_or_dict):
        d = json.load(open(path_or_dict)) if isinstance(path_or_dict, str) else path_or_dict; g = cls()
        for a in d["artifacts"]: g.add(a["id"], a["kind"], **{k: v for k, v in a.items() if k not in ("id", "kind")})
        for e in d["edges"]: g.edge(e["src"], e["dst"], e["rel"])
        return g
    def training_ancestors(self, node):
        """All artifacts that reach `node` via training-type edges, with one witness path each."""
        seen = {node: None}; q = deque([node])
        while q:
            v = q.popleft()
            for p, rel in self.parents.get(v, ()):
                if rel in TRAIN_REL and p not in seen: seen[p] = v; q.append(p)
        seen.pop(node); return seen
    def witness(self, anc, src, node):
        path = [src]
        while path[-1] != node: path.append(anc[path[-1]] if anc[path[-1]] is not None else node)
        return path
    def freshness(self, calib, model):
        anc = self.training_ancestors(model)
        if calib in anc: return {"fresh": False, "witness": self.witness(anc, calib, model)}
        # a dataset that shares items with calib (declared via meta 'contains') also breaks freshness
        for a in anc:
            if calib in self.meta.get(a, {}).get("contains", []): return {"fresh": False, "witness": self.witness(anc, a, model), "via_contains": a}
        return {"fresh": True, "witness": None}
