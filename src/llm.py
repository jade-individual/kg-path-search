"""LLM as a search assistant, never as an answer generator.

The advisor returns only:
  * action legality verdicts,
  * node / partial-path rewards in [0, 1],
  * a natural-language explanation of a path found by the search kernel.

The final answer is always read from the search goal state.  Prompts explicitly
forbid the model from emitting an answer, and the parser ignores any such field.
"""
from __future__ import annotations

import json
import math
import os
import random
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, Optional

from .kg_data import KnowledgeGraph
from .questions import Query
from .search import Action, State

REL_LABELS = {
    "has_symptom": "表现为",
    "symptom_indicates": "提示疾病",
    "has_complication": "并发",
    "complication_of": "是下列疾病的并发症",
    "first_line_drug": "一线治疗",
    "first_line_for": "被用于一线治疗",
    "alternative_drug": "备选治疗",
    "alternative_for": "被用作备选治疗",
    "risk_factor": "危险因素为",
    "risk_factor_for": "可引起",
    "diagnosed_by": "通过下列检查诊断",
    "diagnoses": "可诊断",
    "department": "就诊科室",
    "department_of": "收治",
    "target_gene": "靶点基因",
    "associated_disease": "相关疾病",
    "targeted_by": "靶向药物",
    "targets_gene": "靶向基因",
    "treated_by": "治疗药物",
    "treats_complication": "可治疗并发症",
    "drug_class": "属于药物类别",
    "class_contains": "包含药物",
    "contraindicated_for": "禁用于",
}


@dataclass
class Verdict:
    allowed: bool
    confidence: float
    reason: str = ""


class BaseAdvisor:
    name = "base"

    def validate_action(self, query: Query, state: State, action: Action, kg: KnowledgeGraph) -> Verdict:
        return Verdict(True, 0.5, "abstain")

    def score_path(self, query: Query, state: State, kg: KnowledgeGraph) -> float:
        return 0.5

    def explain(self, query: Query, state: State, kg: KnowledgeGraph) -> str:
        return ""

    @property
    def calls(self) -> int:
        return 0


class MockLLMAdvisor(BaseAdvisor):
    """Deterministic, schema-aware proxy for an LLM node evaluator.

    It is intentionally noisy-capable.  The noise parameter flips validity
    verdicts and randomises rewards, which lets us study hallucination-induced
    search failures without a paid API.  The interface is identical to the
    OpenAI adapter, so swapping providers changes only the scoring source.
    """

    name = "mock"

    def __init__(self, noise: float = 0.0, seed: int = 11) -> None:
        self.noise = max(0.0, min(0.9, noise))
        self.rng = random.Random(seed)

    def _semantic_fit(self, query: Query, state: State, action: Action) -> float:
        target = query.target_type
        at = action.target_type
        if state.must_ptr < len(query.must_visit):
            anchor = query.must_visit[state.must_ptr]
            if action.target == anchor:
                return 1.0
            if at == "Complication":
                return 0.9
            if at in {"Drug", "DrugClass"}:
                return 0.55
            if at in {"Symptom", "RiskFactor", "Test", "Department"}:
                return 0.15
            return 0.4
        if at == target:
            return 1.0
        if target == "DrugClass" and at == "Drug":
            return 0.8
        if target == "Drug" and at == "DrugClass":
            return 0.5
        return 0.3

    def validate_action(self, query: Query, state: State, action: Action, kg: KnowledgeGraph) -> Verdict:
        base_allowed = True
        reason = "schema-compatible"
        fit = self._semantic_fit(query, state, action)
        if action.target in state.visited:
            base_allowed = False
            reason = "cycle"
        elif state.depth + 1 > query.max_hops:
            base_allowed = False
            reason = "max-depth"
        elif fit < 0.25:
            base_allowed = False
            reason = "semantic-mismatch"
        confidence = 0.55 + 0.35 * (1.0 - fit) if not base_allowed else 0.55 + 0.3 * fit

        if self.noise > 0 and self.rng.random() < self.noise:
            base_allowed = not base_allowed
            confidence = 0.62
            reason = "noisy-llm-hallucination"
        return Verdict(base_allowed, min(1.0, confidence), reason)

    def score_path(self, query: Query, state: State, kg: KnowledgeGraph) -> float:
        progress = state.must_ptr / max(1, len(query.must_visit))
        if kg.type_of(state.current) == query.target_type:
            target_dist = 0.0
        elif state.must_ptr < len(query.must_visit):
            target_dist = 1.0
        else:
            target_dist = 2.0
        degree = len(kg.outgoing(state.current)) / max(1, max(len(kg.outgoing(e)) for e in kg.entity_type))
        score = 0.55 * progress + 0.30 * (1.0 - target_dist / 3.0) + 0.15 * (1.0 - degree)
        score = max(0.0, min(1.0, score))
        if self.noise > 0 and self.rng.random() < self.noise:
            score = 1.0 - score if self.rng.random() < 0.7 else self.rng.random()
        return score

    def explain(self, query: Query, state: State, kg: KnowledgeGraph) -> str:
        if not state.nodes:
            return ""
        pieces = [f"从{kg.label(state.nodes[0])}出发"]
        for rel, nxt in zip(state.relations, state.nodes[1:]):
            pieces.append(f"沿“{REL_LABELS.get(rel, rel)}”关系到达{kg.label(nxt)}")
        answer = kg.label(state.current)
        return "，".join(pieces) + f"。搜索目标类型为{query.target_type}，最终节点为{answer}。"


class OpenAIAdvisor(BaseAdvisor):
    """Minimal OpenAI-compatible chat adapter.

    The model is asked for a JSON object containing scores only.  The final
    answer is still read from the search state; any answer field is ignored.
    """

    name = "openai"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 20.0,
        fallback: Optional[BaseAdvisor] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.fallback = fallback or MockLLMAdvisor()
        self._calls = 0

    @property
    def calls(self) -> int:
        return self._calls

    def _chat(self, prompt: str) -> Dict[str, object]:
        self._calls += 1
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an LLM assistant inside a graph search algorithm. "
                        "You only score actions, partial paths and clues. "
                        "Never output a final answer, entity answer, or chain-of-thought. "
                        "Return one JSON object only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = body["choices"][0]["message"]["content"]
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                return json.loads(text[start : end + 1])
        except Exception:
            return {}
        return {}

    def validate_action(self, query: Query, state: State, action: Action, kg: KnowledgeGraph) -> Verdict:
        prompt = json.dumps(
            {
                "task": "judge whether this single graph-search action is legal and useful",
                "question": query.question,
                "target_type": query.target_type,
                "required_in_order": query.must_visit,
                "current_path": state.nodes,
                "current_type": kg.type_of(state.current),
                "action": {"relation": action.relation, "target": action.target, "target_type": action.target_type},
                "output_schema": {"allowed": "boolean", "confidence": "0..1", "reason": "short"},
                "constraint": "Do NOT return an answer entity. Only evaluate the action.",
            },
            ensure_ascii=False,
        )
        obj = self._chat(prompt)
        if "allowed" not in obj:
            return self.fallback.validate_action(query, state, action, kg)
        return Verdict(bool(obj.get("allowed")), float(obj.get("confidence", 0.5)), str(obj.get("reason", "")))

    def score_path(self, query: Query, state: State, kg: KnowledgeGraph) -> float:
        prompt = json.dumps(
            {
                "task": "score this partial reasoning path for promise, from 0 to 1",
                "question": query.question,
                "target_type": query.target_type,
                "required_in_order": query.must_visit,
                "path": [kg.label(n) for n in state.nodes],
                "relations": state.relations,
                "output_schema": {"score": "0..1", "reason": "short"},
                "constraint": "Do NOT return an answer entity. Return only a score.",
            },
            ensure_ascii=False,
        )
        obj = self._chat(prompt)
        if "score" not in obj:
            return self.fallback.score_path(query, state, kg)
        return max(0.0, min(1.0, float(obj.get("score", 0.5))))

    def explain(self, query: Query, state: State, kg: KnowledgeGraph) -> str:
        prompt = json.dumps(
            {
                "task": "explain the already-found search path in natural language",
                "question": query.question,
                "path": [kg.label(n) for n in state.nodes],
                "relations": state.relations,
                "constraint": "The search has already chosen the answer. Do not change or add an answer.",
            },
            ensure_ascii=False,
        )
        obj = self._chat(prompt)
        if "explanation" in obj:
            return str(obj["explanation"])
        return self.fallback.explain(query, state, kg)


def build_advisor(provider: str = "auto", noise: float = 0.0, seed: int = 11) -> BaseAdvisor:
    if provider == "mock":
        return MockLLMAdvisor(noise=noise, seed=seed)
    if provider == "openai" or (provider == "auto" and os.environ.get("OPENAI_API_KEY")):
        key = os.environ.get("OPENAI_API_KEY", "")
        if key:
            return OpenAIAdvisor(
                base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                api_key=key,
                model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                fallback=MockLLMAdvisor(noise=noise, seed=seed),
            )
    return MockLLMAdvisor(noise=noise, seed=seed)
