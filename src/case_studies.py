import json
from pathlib import Path
from .experiment import load_benchmark, split_queries, run_one, is_correct, record_result
from .classifier import PathClassifier

ROOT = Path(__file__).resolve().parent.parent
kg, qs = load_benchmark(); sp = split_queries(qs); clf = PathClassifier.load("data/path_classifier.json")
ga = json.loads((ROOT / "results" / "ga_result.json").read_text(encoding="utf-8")); w = ga["best_weights"]
fail = None
for i, q in enumerate(sp["test"]):
    r = run_one("A*_GA+LLM", kg, q, weights_ga=w, classifier=clf, noise=0.35, seed=7000 + i)
    if not is_correct(r, q):
        fail = record_result("A*_GA+LLM", q, r)
        fail["noise"] = 0.35
        break
ok = None
for i, q in enumerate(sp["test"]):
    r = run_one("A*_GA+LLM", kg, q, weights_ga=w, classifier=clf, noise=0.0, seed=7000 + i)
    if is_correct(r, q):
        ok = record_result("A*_GA+LLM", q, r)
        break
payload = {"noise_failure": fail, "explanation_sample": ok}
(ROOT / "results" / "case_studies.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2)[:4000])
