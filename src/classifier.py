"""A small path-value classifier trained on successful / failed search paths."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .kg_data import KnowledgeGraph
from .questions import Query
from .search import Problem, State

FEATURE_KEYS = [
    "type_dist",
    "anchor_dist",
    "progress_gap",
    "degree",
    "visited_ratio",
    "next_anchor",
    "is_target",
]


def vectorize(features: Dict[str, float]) -> List[float]:
    return [float(features.get(k, 0.0)) for k in FEATURE_KEYS]


@dataclass
class ClassificationMetrics:
    accuracy: float
    auc: float
    precision: float
    recall: float
    positives: int
    negatives: int


class PathClassifier:
    def __init__(self) -> None:
        self.mean = np.zeros(len(FEATURE_KEYS), dtype=float)
        self.std = np.ones(len(FEATURE_KEYS), dtype=float)
        self.weights = np.zeros(len(FEATURE_KEYS), dtype=float)
        self.bias = 0.0
        self.trained = False

    def _design(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 700, lr: float = 0.08, l2: float = 0.01) -> None:
        if len(X) == 0:
            return
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        Z = self._design(X)
        n, d = Z.shape
        pos = max(1, int(y.sum()))
        neg = max(1, n - pos)
        pos_weight = neg / pos
        sw = np.where(y > 0.5, pos_weight, 1.0)
        self.weights = np.zeros(d, dtype=float)
        self.bias = 0.0
        for _ in range(epochs):
            logits = Z @ self.weights + self.bias
            pred = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            err = (pred - y) * sw
            grad_w = (Z.T @ err) / n + l2 * self.weights
            grad_b = float(err.mean())
            self.weights -= lr * grad_w
            self.bias -= lr * grad_b
        self.trained = True

    def predict_proba(self, features: Dict[str, float] | Sequence[float] | np.ndarray) -> float:
        if not self.trained:
            return 0.5
        if isinstance(features, dict):
            x = np.array(vectorize(features), dtype=float)
        else:
            x = np.asarray(features, dtype=float)
        z = float(((x - self.mean) / self.std) @ self.weights + self.bias)
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def to_dict(self) -> Dict[str, object]:
        return {
            "feature_keys": FEATURE_KEYS,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "trained": self.trained,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "PathClassifier":
        obj = cls()
        obj.mean = np.array(d["mean"], dtype=float)
        obj.std = np.array(d["std"], dtype=float)
        obj.weights = np.array(d["weights"], dtype=float)
        obj.bias = float(d["bias"])
        obj.trained = bool(d["trained"])
        return obj

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PathClassifier":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _collect_states(kg: KnowledgeGraph, query: Query, max_states: int = 900) -> List[State]:
    """BFS over the state space, retaining all states for supervised labels."""
    problem = Problem(kg, query)
    start = State.initial(query.start, query.must_visit)
    frontier = [start]
    seen = {start.key()}
    states: List[State] = [start]
    while frontier and len(states) < max_states:
        state = frontier.pop(0)
        if state.depth >= query.max_hops:
            continue
        for act in problem.actions(state):
            nxt = problem.apply(state, act)
            if nxt.key() in seen:
                continue
            seen.add(nxt.key())
            states.append(nxt)
            frontier.append(nxt)
            if len(states) >= max_states:
                break
    return states


def build_dataset(kg: KnowledgeGraph, queries: Sequence[Query], max_states: int = 900) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    X: List[List[float]] = []
    y: List[float] = []
    pos = neg = 0
    for q in queries:
        problem = Problem(kg, q)
        states = _collect_states(kg, q, max_states=max_states)
        # label states from which at least one goal is reachable in the local
        # state graph; this is the "successful reasoning path" signal.
        children: Dict[Tuple[str, int], List[Tuple[str, int]]] = {}
        by_key = {s.key(): s for s in states}
        for s in states:
            children.setdefault(s.key(), [])
            for act in problem.actions(s):
                ns = problem.apply(s, act)
                if ns.key() in by_key:
                    children[s.key()].append(ns.key())
        goal_keys = {s.key() for s in states if problem.is_goal(s)}
        reverse: Dict[Tuple[str, int], List[Tuple[str, int]]] = {}
        for a, bs in children.items():
            for b in bs:
                reverse.setdefault(b, []).append(a)
        positive_keys = set(goal_keys)
        stack = list(goal_keys)
        while stack:
            cur = stack.pop()
            for par in reverse.get(cur, []):
                if par not in positive_keys:
                    positive_keys.add(par)
                    stack.append(par)
        for s in states:
            X.append(vectorize(problem.state_features(s)))
            label = 1.0 if s.key() in positive_keys else 0.0
            y.append(label)
            if label > 0:
                pos += 1
            else:
                neg += 1
    return np.array(X, dtype=float), np.array(y, dtype=float), {"positives": pos, "negatives": neg}


def auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true > 0.5]
    neg = scores[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # rank-based AUC
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    sorted_scores = scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            avg = (i + 1 + j) / 2.0
            for k in range(i, j):
                ranks[order[k]] = avg
        i = j
    rank_sum_pos = ranks[y_true > 0.5].sum()
    n_pos = len(pos)
    n_neg = len(neg)
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def evaluate_classifier(clf: PathClassifier, X: np.ndarray, y: np.ndarray) -> ClassificationMetrics:
    if len(X) == 0:
        return ClassificationMetrics(0.0, 0.5, 0.0, 0.0, 0, 0)
    scores = np.array([clf.predict_proba(x) for x in X])
    pred = (scores >= 0.5).astype(float)
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    precision = tp / max(1.0, tp + fp)
    recall = tp / max(1.0, tp + fn)
    return ClassificationMetrics(
        accuracy=float((pred == y).mean()),
        auc=auc_score(y, scores),
        precision=precision,
        recall=recall,
        positives=int(y.sum()),
        negatives=int((y == 0).sum()),
    )
