"""Genetic optimisation of the A* heuristic weights."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Dict, List, Sequence, Tuple

from .heuristic import MANUAL_WEIGHTS, WEIGHT_BOUNDS, Heuristic
from .kg_data import KnowledgeGraph
from .questions import Query
from .search import astar


@dataclass
class GAConfig:
    population: int = 24
    generations: int = 24
    tournament: int = 3
    crossover_rate: float = 0.9
    mutation_rate: float = 0.25
    mutation_sigma: float = 0.22
    elitism: int = 2
    seed: int = 42
    max_expansions: int = 800


@dataclass
class EvalSummary:
    success_rate: float
    avg_expanded: float
    avg_steps: float
    avg_redundant: float
    n: int

    def to_dict(self) -> Dict[str, float]:
        return {
            "success_rate": self.success_rate,
            "avg_expanded": self.avg_expanded,
            "avg_steps": self.avg_steps,
            "avg_redundant": self.avg_redundant,
            "n": float(self.n),
        }


def evaluate_weights(
    kg: KnowledgeGraph,
    queries: Sequence[Query],
    weights: Sequence[float],
    *,
    max_expansions: int = 800,
    **kwargs,
) -> EvalSummary:
    results = []
    for q in queries:
        h = Heuristic(kg, q, weights)
        results.append(astar(kg, q, h_fn=h, max_expansions=max_expansions, **kwargs))
    n = max(1, len(results))
    return EvalSummary(
        success_rate=sum(1 for r in results if r.success) / n,
        avg_expanded=sum(r.expanded for r in results) / n,
        avg_steps=sum(max(0, len(r.path) - 1) for r in results) / n,
        avg_redundant=sum(r.redundant_expansions / max(1, r.expanded) for r in results) / n,
        n=len(results),
    )


def fitness(summary: EvalSummary) -> float:
    # Success is primary; expansions / steps / redundancy break ties and
    # implement the "reasoning cost" part of the task's fitness definition.
    return (
        100.0 * summary.success_rate
        - 0.030 * summary.avg_expanded
        - 0.80 * summary.avg_steps
        - 5.0 * summary.avg_redundant
    )


class GeneticOptimizer:
    def __init__(self, kg: KnowledgeGraph, train: Sequence[Query], val: Sequence[Query], config: GAConfig | None = None) -> None:
        self.kg = kg
        self.train = list(train)
        self.val = list(val)
        self.cfg = config or GAConfig()
        self.rng = random.Random(self.cfg.seed)
        self.history: List[Dict[str, object]] = []

    def _clip(self, weights: Sequence[float]) -> List[float]:
        return [max(lo, min(hi, float(w))) for w, (lo, hi) in zip(weights, WEIGHT_BOUNDS)]

    def _random_individual(self) -> List[float]:
        base = list(MANUAL_WEIGHTS)
        return self._clip([w + self.rng.gauss(0, 0.55) for w in base])

    def _tournament(self, population: List[List[float]], scores: List[float]) -> List[float]:
        idx = self.rng.sample(range(len(population)), min(self.cfg.tournament, len(population)))
        best = max(idx, key=lambda i: scores[i])
        return population[best][:]

    def _crossover(self, a: Sequence[float], b: Sequence[float]) -> Tuple[List[float], List[float]]:
        if self.rng.random() > self.cfg.crossover_rate:
            return list(a), list(b)
        c1, c2 = [], []
        for x, y in zip(a, b):
            if self.rng.random() < 0.5:
                c1.append(x)
                c2.append(y)
            else:
                c1.append(y)
                c2.append(x)
        return c1, c2

    def _mutate(self, weights: Sequence[float]) -> List[float]:
        out = []
        for w, (lo, hi) in zip(weights, WEIGHT_BOUNDS):
            if self.rng.random() < self.cfg.mutation_rate:
                w = w + self.rng.gauss(0, self.cfg.mutation_sigma)
            out.append(max(lo, min(hi, w)))
        return out

    def run(self, test: Sequence[Query] | None = None) -> Dict[str, object]:
        cfg = self.cfg
        population = [list(MANUAL_WEIGHTS)] + [self._random_individual() for _ in range(cfg.population - 1)]
        cache: Dict[Tuple[float, ...], Tuple[float, EvalSummary]] = {}
        best_weights = list(MANUAL_WEIGHTS)
        best_fit = -1e9

        for gen in range(cfg.generations):
            summaries: List[EvalSummary] = []
            scores: List[float] = []
            for ind in population:
                key = tuple(round(x, 5) for x in ind)
                if key not in cache:
                    s = evaluate_weights(self.kg, self.val, ind, max_expansions=cfg.max_expansions)
                    cache[key] = (fitness(s), s)
                f, s = cache[key]
                scores.append(f)
                summaries.append(s)
                if f > best_fit:
                    best_fit = f
                    best_weights = ind[:]

            order = sorted(range(len(population)), key=lambda i: scores[i], reverse=True)
            row = {
                "generation": gen,
                "best_fitness": scores[order[0]],
                "mean_fitness": mean(scores),
                "val_success": summaries[order[0]].success_rate,
                "val_expanded": summaries[order[0]].avg_expanded,
                "val_steps": summaries[order[0]].avg_steps,
                "best_weights": population[order[0]],
            }
            if gen % 5 == 0 or gen == cfg.generations - 1:
                train_s = evaluate_weights(self.kg, self.train, population[order[0]], max_expansions=cfg.max_expansions)
                row["train_success"] = train_s.success_rate
                row["train_expanded"] = train_s.avg_expanded
                if test is not None:
                    test_s = evaluate_weights(self.kg, test, population[order[0]], max_expansions=cfg.max_expansions)
                    row["test_success"] = test_s.success_rate
                    row["test_expanded"] = test_s.avg_expanded
            self.history.append(row)

            elite = [population[i][:] for i in order[: cfg.elitism]]
            next_pop = elite[:]
            while len(next_pop) < cfg.population:
                p1 = self._tournament(population, scores)
                p2 = self._tournament(population, scores)
                c1, c2 = self._crossover(p1, p2)
                next_pop.append(self._mutate(c1))
                if len(next_pop) < cfg.population:
                    next_pop.append(self._mutate(c2))
            population = next_pop

        return {
            "best_weights": best_weights,
            "best_fitness": best_fit,
            "history": self.history,
            "config": cfg.__dict__,
            "manual_weights": list(MANUAL_WEIGHTS),
        }


def save_ga_result(result: Dict[str, object], path: str | Path) -> None:
    Path(path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
