"""Generate a multi-hop QA benchmark from the respiratory-disease KG.

Each question is a constrained path query:
  start entity --...--> target entity of a given type,
  with a set of required entities that must appear in order.

The natural-language question does not reveal relation names, only the
clinically meaningful anchors.  The solver receives a structured Query.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .kg_data import (
    COMPLICATION_DRUGS,
    DISEASE_CONFIG,
    DISEASES,
    DRUGS,
    GENE_DRUGS,
    GENES,
    RISK_FACTORS,
    SYMPTOMS,
    KnowledgeGraph,
    build_kg,
)


@dataclass
class Query:
    qid: str
    question: str
    start: str
    target_type: str
    must_visit: List[str]
    max_hops: int
    gold_answers: List[str]
    gold_path: List[str]
    pattern: str
    hops: int
    split: str = "train"
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "Query":
        return cls(**d)  # type: ignore[arg-type]


def _drug_classes(drugs: Sequence[str]) -> List[str]:
    return sorted({DRUGS[d][1] for d in drugs if d in DRUGS})


def _make_candidates(kg: KnowledgeGraph) -> Dict[str, List[Query]]:
    out: Dict[str, List[Query]] = {p: [] for p in ["P2", "P3", "P4a", "P4b", "P4c", "P3gene"]}

    # P2: disease -> complication -> drug (2 hops)
    for d, cfg in DISEASE_CONFIG.items():
        for c in cfg["complications"]:
            drugs = COMPLICATION_DRUGS.get(c, [])
            if not drugs:
                continue
            drug = sorted(drugs)[0]
            out["P2"].append(
                Query(
                    qid=f"P2_{d}_{c}",
                    question=(
                        f"患者确诊为{DISEASES[d]}，并出现并发症{kg.label(c)}。"
                        f"治疗该并发症可选用下列哪些药物？"
                    ),
                    start=d,
                    target_type="Drug",
                    must_visit=[c],
                    max_hops=2,
                    gold_answers=sorted(set(drugs)),
                    gold_path=[d, c, drug],
                    pattern="P2",
                    hops=2,
                    metadata={"complication": c},
                )
            )

    # P3: disease -> complication -> drug -> class (3 hops)
    for d, cfg in DISEASE_CONFIG.items():
        for c in cfg["complications"]:
            drugs = COMPLICATION_DRUGS.get(c, [])
            classes = _drug_classes(drugs)
            if not classes:
                continue
            drug = sorted(drugs)[0]
            out["P3"].append(
                Query(
                    qid=f"P3_{d}_{c}",
                    question=(
                        f"患者确诊为{DISEASES[d]}，并出现并发症{kg.label(c)}。"
                        f"治疗该并发症的药物属于下列哪一类？"
                    ),
                    start=d,
                    target_type="DrugClass",
                    must_visit=[c],
                    max_hops=3,
                    gold_answers=classes,
                    gold_path=[d, c, drug, DRUGS[drug][1]],
                    pattern="P3",
                    hops=3,
                    metadata={"complication": c},
                )
            )

    # P4a: gene -> associated disease -> complication -> drug -> class (4 hops)
    for g, gcfg in GENES.items():
        for d in sorted({d for d, cfg in DISEASE_CONFIG.items() if g in cfg["genes"]}):
            for c in DISEASE_CONFIG[d]["complications"]:
                drugs = COMPLICATION_DRUGS.get(c, [])
                classes = _drug_classes(drugs)
                if not classes:
                    continue
                drug = sorted(drugs)[0]
                out["P4a"].append(
                    Query(
                        qid=f"P4a_{g}_{d}_{c}",
                        question=(
                            f"与基因{gcfg}相关的疾病{DISEASES[d]}若并发{kg.label(c)}，"
                            f"治疗该并发症的药物属于下列哪一类？"
                        ),
                        start=g,
                        target_type="DrugClass",
                        must_visit=[d, c],
                        max_hops=4,
                        gold_answers=classes,
                        gold_path=[g, d, c, drug, DRUGS[drug][1]],
                        pattern="P4a",
                        hops=4,
                        metadata={"disease": d, "complication": c},
                    )
                )

    # P4b: risk factor -> caused disease -> complication -> drug -> class (4 hops)
    for r, rlabel in RISK_FACTORS.items():
        for d, cfg in DISEASE_CONFIG.items():
            if r not in cfg["risks"]:
                continue
            for c in cfg["complications"]:
                drugs = COMPLICATION_DRUGS.get(c, [])
                classes = _drug_classes(drugs)
                if not classes:
                    continue
                drug = sorted(drugs)[0]
                out["P4b"].append(
                    Query(
                        qid=f"P4b_{r}_{d}_{c}",
                        question=(
                            f"由危险因素{rlabel}引起的疾病{DISEASES[d]}若并发{kg.label(c)}，"
                            f"治疗该并发症的药物属于下列哪一类？"
                        ),
                        start=r,
                        target_type="DrugClass",
                        must_visit=[d, c],
                        max_hops=4,
                        gold_answers=classes,
                        gold_path=[r, d, c, drug, DRUGS[drug][1]],
                        pattern="P4b",
                        hops=4,
                        metadata={"disease": d, "complication": c},
                    )
                )

    # P4c: symptom -> indicated disease -> complication -> drug -> class (4 hops)
    for s, slabel in SYMPTOMS.items():
        for d, cfg in DISEASE_CONFIG.items():
            if s not in cfg["symptoms"]:
                continue
            for c in cfg["complications"]:
                drugs = COMPLICATION_DRUGS.get(c, [])
                classes = _drug_classes(drugs)
                if not classes:
                    continue
                drug = sorted(drugs)[0]
                out["P4c"].append(
                    Query(
                        qid=f"P4c_{s}_{d}_{c}",
                        question=(
                            f"以{slabel}为主要表现的疾病{DISEASES[d]}若并发{kg.label(c)}，"
                            f"治疗该并发症的药物属于下列哪一类？"
                        ),
                        start=s,
                        target_type="DrugClass",
                        must_visit=[d, c],
                        max_hops=4,
                        gold_answers=classes,
                        gold_path=[s, d, c, drug, DRUGS[drug][1]],
                        pattern="P4c",
                        hops=4,
                        metadata={"disease": d, "complication": c},
                    )
                )

    # P3gene: disease -> target gene -> targeted drug -> class (3 hops)
    for d, cfg in DISEASE_CONFIG.items():
        for g in cfg["genes"]:
            drugs = GENE_DRUGS.get(g, [])
            classes = _drug_classes(drugs)
            if not classes:
                continue
            drug = sorted(drugs)[0]
            out["P3gene"].append(
                Query(
                    qid=f"P3gene_{d}_{g}",
                    question=(
                        f"疾病{DISEASES[d]}的靶点基因{GENES[g]}所对应的靶向药"
                        f"属于下列哪一类？"
                    ),
                    start=d,
                    target_type="DrugClass",
                    must_visit=[g],
                    max_hops=3,
                    gold_answers=classes,
                    gold_path=[d, g, drug, DRUGS[drug][1]],
                    pattern="P3gene",
                    hops=3,
                    metadata={"gene": g},
                )
            )

    for p in out:
        out[p].sort(key=lambda q: q.qid)
    return out


def build_benchmark(
    seed: int = 2024,
    per_pattern: Optional[Dict[str, int]] = None,
) -> Tuple[KnowledgeGraph, List[Query]]:
    kg = build_kg()
    candidates = _make_candidates(kg)
    if per_pattern is None:
        per_pattern = {"P2": 24, "P3": 24, "P4a": 12, "P4b": 12, "P4c": 12, "P3gene": 6}
    rng = random.Random(seed)
    selected: List[Query] = []
    for pattern, n in per_pattern.items():
        pool = candidates[pattern][:]
        rng.shuffle(pool)
        selected.extend(pool[:n])

    # stratified split by pattern: 60% train, 20% val, 20% test
    by_pattern: Dict[str, List[Query]] = {}
    for q in selected:
        by_pattern.setdefault(q.pattern, []).append(q)
    final: List[Query] = []
    for pattern, qs in by_pattern.items():
        rng.shuffle(qs)
        n = len(qs)
        n_test = max(1, round(n * 0.2))
        n_val = max(1, round(n * 0.2))
        for i, q in enumerate(qs):
            if i < n_test:
                q.split = "test"
            elif i < n_test + n_val:
                q.split = "val"
            else:
                q.split = "train"
            final.append(q)

    final.sort(key=lambda q: (q.pattern, q.qid))
    return kg, final


def save_questions(queries: Sequence[Query], path: str | Path) -> None:
    Path(path).write_text(
        json.dumps([q.to_dict() for q in queries], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_questions(path: str | Path) -> List[Query]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Query.from_dict(d) for d in data]


if __name__ == "__main__":
    kg, queries = build_benchmark()
    print(json.dumps(kg.stats(), ensure_ascii=False, indent=2))
    print("questions", len(queries))
    for q in queries[:6]:
        print(q.qid, q.split, q.hops, q.question, q.gold_answers)
    print("by split", {s: sum(q.split == s for q in queries) for s in ["train", "val", "test"]})
    print("by pattern", {p: sum(q.pattern == p for q in queries) for p in ["P2", "P3", "P4a", "P4b", "P4c", "P3gene"]})
