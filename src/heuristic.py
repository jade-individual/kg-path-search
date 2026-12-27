"""Parameterised heuristic, type-distance helper, and lightweight expert rules."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set, Tuple

from .kg_data import KnowledgeGraph
from .questions import Query
from .search import Action, State

FEATURE_NAMES = [
    "type_dist",
    "anchor_dist",
    "progress_gap",
    "degree",
    "visited_ratio",
    "next_anchor",
    "is_target",
]

# Hand-designed starting point.  The last two weights are negative because
# reaching an anchor / the target type should reduce the estimated cost.
MANUAL_WEIGHTS = [1.15, 1.00, 0.90, 0.25, 0.15, -0.45, -0.35]
WEIGHT_BOUNDS = [(0.0, 3.0), (0.0, 3.0), (0.0, 3.0), (0.0, 2.0), (0.0, 1.0), (-2.0, 0.5), (-2.0, 0.5)]


def build_type_distances(kg: KnowledgeGraph) -> Dict[Tuple[str, str], float]:
    types = sorted(set(kg.entity_type.values()))
    graph: Dict[str, Set[str]] = {t: set() for t in types}
    for s, _, o in kg.triples:
        graph.setdefault(kg.type_of(s), set()).add(kg.type_of(o))
    dist: Dict[Tuple[str, str], float] = {}
    for src in types:
        d = {src: 0}
        q = deque([src])
        while q:
            cur = q.popleft()
            for nxt in graph.get(cur, ()):  # type: ignore[arg-type]
                if nxt not in d:
                    d[nxt] = d[cur] + 1
                    q.append(nxt)
        for dst in types:
            dist[(src, dst)] = float(d.get(dst, 6))
    return dist


class Heuristic:
    def __init__(self, kg: KnowledgeGraph, query: Query, weights: Sequence[float]) -> None:
        self.kg = kg
        self.query = query
        self.weights = list(weights)
        self.type_dist = build_type_distances(kg)
        self.degree_max = max((len(kg.outgoing(e)) for e in kg.entity_type), default=1)

    def features(self, state: State) -> List[float]:
        q = self.query
        target_dist = self.type_dist.get((self.kg.type_of(state.current), q.target_type), 3.0)
        if state.must_ptr < len(q.must_visit):
            anchor = q.must_visit[state.must_ptr]
            anchor_dist = self.type_dist.get((self.kg.type_of(state.current), self.kg.type_of(anchor)), 3.0)
        else:
            anchor_dist = target_dist
        progress = state.must_ptr / max(1, len(q.must_visit))
        degree = len(self.kg.outgoing(state.current)) / max(1, self.degree_max)
        return [
            target_dist,
            anchor_dist,
            1.0 - progress,
            degree,
            len(state.visited) / max(1, len(self.kg.entity_type)),
            1.0 if state.must_ptr < len(q.must_visit) and state.current == q.must_visit[state.must_ptr] else 0.0,
            1.0 if self.kg.type_of(state.current) == q.target_type else 0.0,
        ]

    def __call__(self, state: State) -> float:
        feats = self.features(state)
        value = sum(w * f for w, f in zip(self.weights, feats))
        return max(0.0, value)

    def to_dict(self) -> Dict[str, object]:
        return {"weights": self.weights, "features": FEATURE_NAMES}


@dataclass
class RuleDecision:
    allowed: bool
    reasons: List[str] = field(default_factory=list)
    risk: float = 0.0


class ExpertSystem:
    """Small, auditable rule layer for high-risk branches.

    The rules are intentionally conservative and mostly structural.  They are
    not a domain ontology reasoner; they protect the search from cycles,
    impossible type transitions and known contraindications.
    """

    def __init__(self, kg: KnowledgeGraph) -> None:
        self.type_dist = build_type_distances(kg)

    def check(self, query: Query, state: State, action: Action, kg: KnowledgeGraph) -> RuleDecision:
        reasons: List[str] = []
        risk = 0.0
        remaining = query.max_hops - (state.depth + 1)
        target_type = query.target_type
        at = action.target_type

        if action.target in state.visited:
            return RuleDecision(False, ["R_CYCLE"], 1.0)
        if remaining < 0:
            return RuleDecision(False, ["R_DEPTH"], 1.0)

        # A goal of the requested type must still be type-reachable.
        if self.type_dist.get((at, target_type), 6.0) > remaining:
            return RuleDecision(False, ["R_UNREACHABLE_TARGET"], 0.9)

        # If a required anchor has not been visited, it must remain reachable
        # before the target type is reached.
        if state.must_ptr < len(query.must_visit):
            anchor = query.must_visit[state.must_ptr]
            anchor_type = kg.type_of(anchor)
            d_anchor = self.type_dist.get((at, anchor_type), 6.0)
            d_after = self.type_dist.get((anchor_type, target_type), 6.0)
            if d_anchor + d_after > remaining:
                return RuleDecision(False, ["R_ANCHOR_UNREACHABLE"], 0.8)
            if action.target == anchor:
                risk -= 0.2
            elif d_anchor == 0 and action.target != anchor:
                risk += 0.2

        # Contraindication check on any disease already on the path.
        if at == "Drug":
            for ent in state.visited:
                if kg.type_of(ent) == "Disease":
                    if (action.target, "contraindicated_for", ent) in kg.triples:
                        return RuleDecision(False, ["R_CONTRAINDICATION"], 1.0)

        # Hub penalty: high-degree nodes are often symptoms / risk factors that
        # do not advance the clinical chain.
        if len(kg.outgoing(action.target)) >= 9 and action.target not in query.must_visit:
            if at not in {target_type, "Complication", "Drug"}:
                risk += 0.25

        # Answer-type gate: do not expand a terminal answer type unless an
        # anchor is still missing.
        if kg.type_of(state.current) == target_type and state.must_ptr >= len(query.must_visit):
            if at != target_type:
                risk += 0.2

        return RuleDecision(risk <= 0.8, reasons, risk)
