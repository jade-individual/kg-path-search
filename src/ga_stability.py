"""Repeat GA with different seeds to probe heuristic over-fitting / instability."""
import json
from pathlib import Path

from .ga import GAConfig, GeneticOptimizer, evaluate_weights
from .questions import build_benchmark

ROOT = Path(__file__).resolve().parent.parent
out = {"runs": []}
kg, qs = build_benchmark()
tr = [q for q in qs if q.split == "train"]
va = [q for q in qs if q.split == "val"]
te = [q for q in qs if q.split == "test"]
for seed in (42, 7, 2024):
    cfg = GAConfig(population=12, generations=12, seed=seed, max_expansions=600)
    ga = GeneticOptimizer(kg, tr, va, cfg).run(test=te)
    w = ga["best_weights"]
    row = {
        "seed": seed,
        "weights": w,
        "train": evaluate_weights(kg, tr, w, max_expansions=1200).to_dict(),
        "val": evaluate_weights(kg, va, w, max_expansions=1200).to_dict(),
        "test": evaluate_weights(kg, te, w, max_expansions=1200).to_dict(),
        "history": ga["history"],
    }
    out["runs"].append(row)
    print(seed, [round(x, 3) for x in w], row["test"])
(ROOT / "results" / "ga_stability.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
