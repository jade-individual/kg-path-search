"""Run the full multi-hop search benchmark and write machine-readable results."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from .classifier import PathClassifier, build_dataset, evaluate_classifier
from .ga import GAConfig, GeneticOptimizer, evaluate_weights, fitness
from .heuristic import MANUAL_WEIGHTS, ExpertSystem, Heuristic
from .kg_data import KnowledgeGraph
from .llm import MockLLMAdvisor, build_advisor
from .questions import Query, build_benchmark, load_questions, save_questions
from .search import SearchResult, astar, bfs, mcts

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for d in (DATA, RESULTS, FIGURES):
    d.mkdir(parents=True, exist_ok=True)


def load_benchmark() -> tuple[KnowledgeGraph, List[Query]]:
    path = DATA / "questions.json"
    if path.exists():
        kg, _ = build_benchmark()
        return kg, load_questions(path)
    kg, qs = build_benchmark()
    save_questions(qs, path)
    return kg, qs


def split_queries(qs: Sequence[Query]) -> Dict[str, List[Query]]:
    return {s: [q for q in qs if q.split == s] for s in ("train", "val", "test")}


def is_correct(r: SearchResult, q: Query) -> bool:
    return bool(r.answer) and r.answer in set(q.gold_answers)


def record_result(method: str, q: Query, r: SearchResult) -> Dict[str, object]:
    correct = is_correct(r, q)
    return {
        "method": method,
        "qid": q.qid,
        "split": q.split,
        "pattern": q.pattern,
        "hops": q.hops,
        "question": q.question,
        "gold_answers": q.gold_answers,
        "answer": r.answer,
        "correct": correct,
        "search_success": r.success,
        "expanded": r.expanded,
        "generated": r.generated,
        "steps": max(0, len(r.path) - 1),
        "pruned": r.pruned,
        "redundant_ratio": r.redundant_expansions / max(1, r.expanded),
        "cycle_rate": r.cycle_actions / max(1, r.generated),
        "elapsed_ms": r.elapsed_ms,
        "llm_calls": r.llm_calls,
        "rule_hits": r.rule_hits,
        "path": r.path,
        "relations": r.relations,
        "explanation": r.explanation,
        "extra": r.extra,
    }


def summarize(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    n = max(1, len(rows))
    by_hop: Dict[str, Dict[str, float]] = {}
    for hop in (2, 3, 4):
        sub = [r for r in rows if r["hops"] == hop]
        if sub:
            by_hop[str(hop)] = {
                "n": len(sub),
                "accuracy": sum(bool(r["correct"]) for r in sub) / len(sub),
                "expanded": statistics.mean(float(r["expanded"]) for r in sub),
                "steps": statistics.mean(float(r["steps"]) for r in sub),
            }
    rule_hits: Dict[str, int] = defaultdict(int)
    for r in rows:
        for k, v in (r.get("rule_hits") or {}).items():  # type: ignore[union-attr]
            rule_hits[k] += int(v)
    return {
        "n": len(rows),
        "accuracy": sum(bool(r["correct"]) for r in rows) / n,
        "search_success": sum(bool(r["search_success"]) for r in rows) / n,
        "avg_expanded": statistics.mean(float(r["expanded"]) for r in rows),
        "avg_steps": statistics.mean(float(r["steps"]) for r in rows),
        "avg_redundant_ratio": statistics.mean(float(r["redundant_ratio"]) for r in rows),
        "avg_cycle_rate": statistics.mean(float(r["cycle_rate"]) for r in rows),
        "avg_ms": statistics.mean(float(r["elapsed_ms"]) for r in rows),
        "total_pruned": sum(int(r["pruned"]) for r in rows),
        "total_llm_calls": sum(int(r["llm_calls"]) for r in rows),
        "rule_hits": dict(rule_hits),
        "by_hop": by_hop,
    }


def run_one(
    method: str,
    kg: KnowledgeGraph,
    q: Query,
    *,
    weights_ga: Sequence[float],
    classifier: Optional[PathClassifier],
    noise: float = 0.0,
    seed: int = 7,
    budget: Optional[int] = None,
) -> SearchResult:
    budget_n = int(budget) if budget else 2000
    if method == "BFS":
        return bfs(kg, q, max_expansions=budget_n)
    h_manual = Heuristic(kg, q, MANUAL_WEIGHTS)
    h_ga = Heuristic(kg, q, weights_ga)
    if method == "A*_manual":
        return astar(kg, q, h_fn=h_manual, max_expansions=budget_n)
    if method == "A*_GA":
        return astar(kg, q, h_fn=h_ga, max_expansions=budget_n)
    if method == "A*_GA+rules":
        return astar(kg, q, h_fn=h_ga, max_expansions=budget_n, expert=ExpertSystem(kg), use_rules=True)
    if method == "A*_GA+ML":
        return astar(kg, q, h_fn=h_ga, max_expansions=budget_n, use_ml=True, classifier=classifier)
    if method == "A*_GA+LLM":
        adv = MockLLMAdvisor(noise=noise, seed=seed)
        return astar(
            kg, q, h_fn=h_ga, max_expansions=budget_n, advisor=adv,
            use_llm_validation=True, use_llm_reward=True,
        )
    if method == "Hybrid":
        adv = MockLLMAdvisor(noise=noise, seed=seed)
        return astar(
            kg, q, h_fn=h_ga, max_expansions=budget_n,
            expert=ExpertSystem(kg), use_rules=True,
            advisor=adv, use_llm_validation=True, use_llm_reward=True,
            use_ml=True, classifier=classifier,
        )
    if method == "MCTS":
        return mcts(
            kg, q, h_fn=h_manual, simulations=380, max_expansions=2600,
            guided_rollout=True, seed=seed,
        )
    if method == "MCTS+LLM":
        adv = MockLLMAdvisor(noise=noise, seed=seed)
        return mcts(
            kg, q, h_fn=h_ga, simulations=380, max_expansions=2600,
            guided_rollout=True, seed=seed, advisor=adv,
            use_llm_validation=True, use_llm_reward=True,
        )
    raise ValueError(method)


def evaluate_methods(
    kg: KnowledgeGraph,
    queries: Sequence[Query],
    weights_ga: Sequence[float],
    classifier: Optional[PathClassifier],
    methods: Sequence[str],
    *,
    noise: float = 0.0,
    max_failures: int = 4,
    budget: Optional[int] = None,
) -> Dict[str, object]:
    rows_by_method: Dict[str, List[Dict[str, object]]] = {}
    failures: Dict[str, List[Dict[str, object]]] = {}
    for mi, method in enumerate(methods):
        rows: List[Dict[str, object]] = []
        fails: List[Dict[str, object]] = []
        t0 = time.perf_counter()
        for qi, q in enumerate(queries):
            r = run_one(
                method, kg, q, weights_ga=weights_ga, classifier=classifier,
                noise=noise, seed=1000 * (mi + 1) + qi, budget=budget,
            )
            row = record_result(method, q, r)
            rows.append(row)
            if not row["correct"] and len(fails) < max_failures:
                fails.append({
                    "qid": q.qid,
                    "question": q.question,
                    "pattern": q.pattern,
                    "hops": q.hops,
                    "gold_answers": q.gold_answers,
                    "answer": row["answer"],
                    "search_success": row["search_success"],
                    "expanded": row["expanded"],
                    "pruned": row["pruned"],
                    "path": row["path"],
                    "relations": row["relations"],
                    "rule_hits": row["rule_hits"],
                })
        rows_by_method[method] = rows
        failures[method] = fails
        print(f"  [{method}] {summarize(rows)['accuracy']:.3f} acc, "
              f"{summarize(rows)['avg_expanded']:.1f} exp, "
              f"{(time.perf_counter()-t0):.1f}s", flush=True)
    return {
        "rows": {m: rows for m, rows in rows_by_method.items()},
        "summary": {m: summarize(rows) for m, rows in rows_by_method.items()},
        "failures": failures,
    }


def build_classifier(kg: KnowledgeGraph, train: Sequence[Query], val: Sequence[Query]) -> tuple[PathClassifier, Dict[str, object]]:
    print("  building classifier dataset...", flush=True)
    X, y, stats = build_dataset(kg, train)
    clf = PathClassifier()
    clf.fit(X, y)
    Xv, yv, vstats = build_dataset(kg, val)
    metrics = evaluate_classifier(clf, Xv, yv)
    clf.save(DATA / "path_classifier.json")
    payload = {
        "train": {"n": int(len(y)), "positives": stats["positives"], "negatives": stats["negatives"]},
        "val": {"n": int(len(yv)), "positives": vstats["positives"], "negatives": vstats["negatives"]},
        "metrics": {
            "accuracy": metrics.accuracy,
            "auc": metrics.auc,
            "precision": metrics.precision,
            "recall": metrics.recall,
        },
    }
    (DATA / "classifier_metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  classifier AUC={metrics.auc:.3f} acc={metrics.accuracy:.3f}", flush=True)
    return clf, payload


def select_tree_samples(kg: KnowledgeGraph, queries: Sequence[Query], weights_ga: Sequence[float], classifier) -> List[Dict[str, object]]:
    """Pick two test questions where BFS and A* differ most, then record trees."""
    candidates = []
    for q in queries:
        h = Heuristic(kg, q, weights_ga)
        rb = bfs(kg, q, max_expansions=2000)
        ra = astar(kg, q, h_fn=h, max_expansions=2000)
        if is_correct(ra, q):
            candidates.append((rb.expanded - ra.expanded, q, rb, ra))
    candidates.sort(key=lambda x: -x[0])
    picked = []
    seen_patterns = set()
    for diff, q, rb, ra in candidates:
        if q.pattern in seen_patterns and len(picked) < 2:
            continue
        seen_patterns.add(q.pattern)
        picked.append((q, rb, ra))
        if len(picked) >= 3:
            break
    samples = []
    for q, rb, ra in picked:
        rm = run_one("MCTS", kg, q, weights_ga=weights_ga, classifier=classifier, seed=99)
        samples.append({
            "qid": q.qid,
            "question": q.question,
            "pattern": q.pattern,
            "hops": q.hops,
            "gold_answers": q.gold_answers,
            "gold_path": q.gold_path,
            "methods": {
                "BFS": {"path": rb.path, "relations": rb.relations, "expanded": rb.expanded, "tree": rb.tree},
                "A*_GA": {"path": ra.path, "relations": ra.relations, "expanded": ra.expanded, "tree": ra.tree, "h": [row.get("h") for row in ra.tree]},
                "MCTS": {"path": rm.path, "relations": rm.relations, "expanded": rm.expanded, "tree": rm.tree},
            },
        })
    return samples


def main(quick: bool = False, skip_ga: bool = False) -> None:
    t_all = time.perf_counter()
    kg, qs = load_benchmark()
    splits = split_queries(qs)
    print("KG", kg.stats(), flush=True)
    print("questions", len(qs), {s: len(v) for s, v in splits.items()}, flush=True)

    clf, clf_payload = build_classifier(kg, splits["train"], splits["val"])

    ga_path = RESULTS / "ga_result.json"
    if skip_ga and ga_path.exists():
        ga = json.loads(ga_path.read_text(encoding="utf-8"))
    else:
        cfg = GAConfig(
            population=10 if quick else 24,
            generations=4 if quick else 24,
            max_expansions=400 if quick else 800,
        )
        print("running GA...", flush=True)
        ga = GeneticOptimizer(kg, splits["train"], splits["val"], cfg).run(test=splits["test"])
        (RESULTS / "ga_result.json").write_text(json.dumps(ga, ensure_ascii=False, indent=2), encoding="utf-8")
    weights_ga = ga["best_weights"]
    print("GA best", [round(x, 3) for x in weights_ga], flush=True)

    methods = ["BFS", "A*_manual", "A*_GA", "A*_GA+LLM", "A*_GA+rules", "A*_GA+ML", "Hybrid", "MCTS", "MCTS+LLM"]
    if quick:
        methods = ["BFS", "A*_manual", "A*_GA", "Hybrid", "MCTS", "MCTS+LLM"]
    eval_queries = splits["test"] if not quick else (splits["val"][:4] + splits["test"][:4])
    print("evaluating methods on", len(eval_queries), "questions", flush=True)
    main_eval = evaluate_methods(kg, eval_queries, weights_ga, clf, methods)

    # Equal-budget stress test: 60 expanded nodes for best-first methods.
    # MCTS is excluded because its expansion counter includes rollouts.
    budget_methods = ["BFS", "A*_manual", "A*_GA", "A*_GA+LLM", "A*_GA+rules", "A*_GA+ML", "Hybrid"]
    budget_eval = evaluate_methods(
        kg, splits["test"], weights_ga, clf, budget_methods, budget=60,
    )

    # fixed vs GA comparison on all three splits
    ratio = {}
    for split_name in ("train", "val", "test"):
        manual = evaluate_weights(kg, splits[split_name], MANUAL_WEIGHTS, max_expansions=1200)
        opt = evaluate_weights(kg, splits[split_name], weights_ga, max_expansions=1200)
        ratio[split_name] = {"manual": manual.to_dict(), "ga": opt.to_dict()}

    # LLM hallucination curve (test set)
    noise_rows = []
    for noise in (0.0, 0.10, 0.20, 0.35, 0.50):
        rows = []
        for qi, q in enumerate(splits["test"]):
            r = run_one("A*_GA+LLM", kg, q, weights_ga=weights_ga, classifier=clf, noise=noise, seed=7000 + qi)
            rows.append(record_result("A*_GA+LLM", q, r))
        s = summarize(rows)
        noise_rows.append({"noise": noise, **{k: s[k] for k in ("accuracy", "avg_expanded", "avg_steps", "total_pruned", "total_llm_calls")}})
        print(f"  noise={noise:.2f} acc={s['accuracy']:.3f} exp={s['avg_expanded']:.1f}", flush=True)

    tree_samples = select_tree_samples(kg, eval_queries, weights_ga, clf) if not quick else []
    payload = {
        "meta": {
            "domain": "respiratory disease diagnosis",
            "kg": kg.stats(),
            "relation_counts": kg.relation_counts(),
            "questions": len(qs),
            "splits": {k: len(v) for k, v in splits.items()},
            "patterns": {p: sum(q.pattern == p for q in qs) for p in sorted({q.pattern for q in qs})},
            "elapsed_sec": 0.0,
        },
        "classifier": clf_payload,
        "ga": ga,
        "weights_ga": weights_ga,
        "manual_vs_ga": ratio,
        "main": {
            "summary": main_eval["summary"],
            "rows": main_eval["rows"],
            "failures": main_eval["failures"],
        },
        "budget": {
            "budget": 60,
            "summary": budget_eval["summary"],
            "rows": budget_eval["rows"],
            "failures": budget_eval["failures"],
        },
        "llm_noise": noise_rows,
        "tree_samples": tree_samples,
    }
    payload["meta"]["elapsed_sec"] = time.perf_counter() - t_all
    (RESULTS / "experiment.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "summary.json").write_text(json.dumps({
        "meta": payload["meta"],
        "classifier": clf_payload,
        "manual_vs_ga": ratio,
        "summary": main_eval["summary"],
        "budget": budget_eval["summary"],
        "llm_noise": noise_rows,
        "ga_weights": weights_ga,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", RESULTS / "experiment.json", f"in {payload['meta']['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-ga", action="store_true")
    args = parser.parse_args()
    main(quick=args.quick, skip_ga=args.skip_ga)
