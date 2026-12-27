"""State-space search kernels for constrained multi-hop KG question answering.

State  : (current entity, visited entities, ordered constraint progress, depth)
Action : follow one typed KG edge to an unvisited entity
Goal   : current entity has the requested type and all required anchors were
         visited in the requested order.

The module is deliberately dependency-free (standard library only) so that the
search kernels can be read and reused independently of the experiment layer.
"""
from __future__ import annotations

import heapq
import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .kg_data import KnowledgeGraph
from .questions import Query


@dataclass(frozen=True)
class Action:
    relation: str
    target: str
    target_type: str


@dataclass(frozen=True)
class State:
    nodes: Tuple[str, ...]
    relations: Tuple[str, ...]
    current: str
    depth: int
    visited: FrozenSet[str]
    must_ptr: int

    @classmethod
    def initial(cls, start: str, must_visit: Sequence[str]) -> "State":
        ptr = 0
        # The start entity is not counted as an intermediate anchor.
        return cls((start,), tuple(), start, 0, frozenset({start}), ptr)

    def key(self) -> Tuple[str, int]:
        """Dominance key for best-first graph search.

        Two paths that reach the same entity with the same ordered-constraint
        progress are interchangeable for existence; the shorter path dominates.
        """
        return (self.current, self.must_ptr)


@dataclass
class SearchResult:
    method: str
    qid: str
    success: bool
    answer: Optional[str]
    path: List[str]
    relations: List[str]
    expanded: int
    generated: int
    pruned: int
    cycle_actions: int
    redundant_expansions: int
    elapsed_ms: float
    llm_calls: int = 0
    rule_hits: Dict[str, int] = field(default_factory=dict)
    explanation: str = ""
    tree: List[Dict[str, object]] = field(default_factory=list)
    extra: Dict[str, object] = field(default_factory=dict)

    def metrics(self) -> Dict[str, object]:
        denom = max(1, self.expanded)
        return {
            "method": self.method,
            "qid": self.qid,
            "success": self.success,
            "answer": self.answer,
            "path": self.path,
            "relations": self.relations,
            "expanded": self.expanded,
            "generated": self.generated,
            "pruned": self.pruned,
            "steps": max(0, len(self.path) - 1),
            "redundant_expansions": self.redundant_expansions,
            "redundant_ratio": self.redundant_expansions / denom,
            "cycle_rate": self.cycle_actions / max(1, self.generated),
            "elapsed_ms": self.elapsed_ms,
            "llm_calls": self.llm_calls,
            "rule_hits": self.rule_hits,
            "explanation": self.explanation,
            "tree": self.tree,
            "extra": self.extra,
        }


class Problem:
    def __init__(
        self,
        kg: KnowledgeGraph,
        query: Query,
        *,
        h_fn: Optional[Callable[[State], float]] = None,
        expert=None,
        advisor=None,
        use_rules: bool = False,
        use_llm_validation: bool = False,
        use_ml: bool = False,
        classifier=None,
        use_llm_reward: bool = False,
    ) -> None:
        self.kg = kg
        self.query = query
        self.h_fn = h_fn
        self.expert = expert
        self.advisor = advisor
        self.use_rules = use_rules
        self.use_llm_validation = use_llm_validation
        self.use_ml = use_ml
        self.classifier = classifier
        self.use_llm_reward = use_llm_reward
        self.llm_calls = 0
        self.rule_hits: Dict[str, int] = {}
        self._degree_max = max((len(kg.outgoing(e)) for e in kg.entity_type), default=1)
        self._type_dist = _build_type_distances(kg)

    # -- state transitions -------------------------------------------------
    def is_goal(self, state: State) -> bool:
        return (
            state.current != self.query.start
            and self.kg.type_of(state.current) == self.query.target_type
            and state.must_ptr >= len(self.query.must_visit)
            and state.depth <= self.query.max_hops
        )

    def actions(self, state: State) -> List[Action]:
        out: List[Action] = []
        if state.depth >= self.query.max_hops:
            return out
        for relation, target in self.kg.outgoing(state.current):
            if target in state.visited:
                continue
            action = Action(relation, target, self.kg.type_of(target))
            if self.use_rules and self.expert is not None:
                decision = self.expert.check(self.query, state, action, self.kg)
                if not decision.allowed:
                    self._bump(decision.reasons)
                    continue
            if self.use_llm_validation and self.advisor is not None:
                verdict = self.advisor.validate_action(self.query, state, action, self.kg)
                self.llm_calls += 1
                if not verdict.allowed and verdict.confidence >= 0.55:
                    self._bump(["llm_veto"])
                    continue
            out.append(action)
        return out

    def apply(self, state: State, action: Action) -> State:
        ptr = state.must_ptr
        if ptr < len(self.query.must_visit) and action.target == self.query.must_visit[ptr]:
            ptr += 1
        return State(
            nodes=state.nodes + (action.target,),
            relations=state.relations + (action.relation,),
            current=action.target,
            depth=state.depth + 1,
            visited=state.visited | {action.target},
            must_ptr=ptr,
        )

    def h(self, state: State) -> float:
        if self.h_fn is None:
            return 0.0
        return float(self.h_fn(state))

    def state_features(self, state: State) -> Dict[str, float]:
        q = self.query
        target_dist = self._type_dist.get((self.kg.type_of(state.current), q.target_type), 3.0)
        if state.must_ptr < len(q.must_visit):
            anchor = q.must_visit[state.must_ptr]
            anchor_dist = self._type_dist.get((self.kg.type_of(state.current), self.kg.type_of(anchor)), 3.0)
        else:
            anchor_dist = target_dist
        progress = state.must_ptr / max(1, len(q.must_visit))
        degree = len(self.kg.outgoing(state.current)) / max(1, self._degree_max)
        return {
            "type_dist": float(target_dist),
            "anchor_dist": float(anchor_dist),
            "progress_gap": 1.0 - progress,
            "degree": float(degree),
            "visited_ratio": len(state.visited) / max(1, len(self.kg.entity_type)),
            "next_anchor": 1.0
            if state.must_ptr < len(q.must_visit) and state.current == q.must_visit[state.must_ptr]
            else 0.0,
            "is_target": 1.0 if self.kg.type_of(state.current) == q.target_type else 0.0,
        }

    def score_state(self, state: State) -> float:
        """Optional learned / LLM score in [0, 1]; 0.0 when disabled."""
        if self.use_ml and self.classifier is not None:
            return float(self.classifier.predict_proba(self.state_features(state)))
        return 0.0

    def llm_reward(self, state: State) -> float:
        if not self.use_llm_reward or self.advisor is None:
            return 0.0
        score = self.advisor.score_path(self.query, state, self.kg)
        self.llm_calls += 1
        return float(score)

    def reconstruct(self, state: State) -> Tuple[List[str], List[str]]:
        return list(state.nodes), list(state.relations)

    def _bump(self, reasons: Sequence[str]) -> None:
        for r in reasons:
            self.rule_hits[r] = self.rule_hits.get(r, 0) + 1


def _build_type_distances(kg: KnowledgeGraph) -> Dict[Tuple[str, str], float]:
    """Shortest type-level distance induced by the relation schema."""
    import collections

    types = sorted(set(kg.entity_type.values()))
    graph: Dict[str, Set[str]] = {t: set() for t in types}
    for s, _, o in kg.triples:
        ts, to = kg.type_of(s), kg.type_of(o)
        graph.setdefault(ts, set()).add(to)
    dist: Dict[Tuple[str, str], float] = {}
    for src in types:
        d = {src: 0}
        dq = collections.deque([src])
        while dq:
            cur = dq.popleft()
            for nxt in graph.get(cur, ()):  # type: ignore[arg-type]
                if nxt not in d:
                    d[nxt] = d[cur] + 1
                    dq.append(nxt)
        for dst in types:
            dist[(src, dst)] = float(d.get(dst, 6))
    return dist


# ---------------------------------------------------------------------------
# BFS
# ---------------------------------------------------------------------------
def bfs(kg: KnowledgeGraph, query: Query, *, max_expansions: int = 2000, **kw) -> SearchResult:
    t0 = time.perf_counter()
    problem = Problem(kg, query, **kw)
    start = State.initial(query.start, query.must_visit)
    frontier: List[State] = [start]
    parent: Dict[Tuple[str, int], Tuple[Optional[Tuple[str, int]], Optional[Action], State]] = {
        start.key(): (None, None, start)
    }
    seen: Set[Tuple[str, int]] = {start.key()}
    expanded = 0
    generated = 1
    pruned = 0
    cycles = 0
    expanded_keys: List[Tuple[str, int]] = []
    tree: List[Dict[str, object]] = []

    while frontier and expanded < max_expansions:
        state = frontier.pop(0)
        expanded += 1
        expanded_keys.append(state.key())
        if problem.is_goal(state):
            return _finish(
                "BFS", query, problem, state, parent, expanded, generated, pruned,
                cycles, expanded_keys, t0, tree,
            )
        for act in problem.actions(state):
            generated += 1
            nxt = problem.apply(state, act)
            k = nxt.key()
            if k in seen:
                cycles += 1
                continue
            seen.add(k)
            parent[k] = (state.key(), act, nxt)
            frontier.append(nxt)
            if len(tree) < 300:
                tree.append(_tree_row(nxt, state.key(), act, 0.0, 0.0, 0.0, "frontier"))

    # failure: return the deepest explored state for diagnostics
    best = max(expanded_keys, key=lambda k: parent[k][2].depth) if expanded_keys else start.key()
    return _finish(
        "BFS", query, problem, parent[best][2], parent, expanded, generated, pruned,
        cycles, expanded_keys, t0, tree, forced_failure=True,
    )


# ---------------------------------------------------------------------------
# A* / weighted A*
# ---------------------------------------------------------------------------
def astar(
    kg: KnowledgeGraph,
    query: Query,
    *,
    max_expansions: int = 2000,
    h_fn: Optional[Callable[[State], float]] = None,
    use_llm_reward: bool = False,
    **kw,
) -> SearchResult:
    t0 = time.perf_counter()
    problem = Problem(kg, query, h_fn=h_fn, use_llm_reward=use_llm_reward, **kw)
    start = State.initial(query.start, query.must_visit)
    h0 = problem.h(start)
    counter = 0
    open_heap: List[Tuple[float, float, int, State]] = [(h0, h0, counter, start)]
    parent: Dict[Tuple[str, int], Tuple[Optional[Tuple[str, int]], Optional[Action], State]] = {
        start.key(): (None, None, start)
    }
    best_g: Dict[Tuple[str, int], float] = {start.key(): 0.0}
    closed: Set[Tuple[str, int]] = set()
    expanded = 0
    generated = 1
    pruned = 0
    cycles = 0
    expanded_keys: List[Tuple[str, int]] = []
    tree: List[Dict[str, object]] = []

    while open_heap and expanded < max_expansions:
        f, neg_h, _, state = heapq.heappop(open_heap)
        k = state.key()
        if k in closed:
            continue
        closed.add(k)
        expanded += 1
        expanded_keys.append(k)
        h = problem.h(state)
        if problem.is_goal(state):
            return _finish(
                "A*", query, problem, state, parent, expanded, generated, pruned,
                cycles, expanded_keys, t0, tree,
            )
        for act in problem.actions(state):
            generated += 1
            nxt = problem.apply(state, act)
            nk = nxt.key()
            if nxt.current in state.visited:
                cycles += 1
                continue
            g2 = state.depth + 1
            if nk in closed and g2 >= best_g.get(nk, math.inf):
                continue
            if g2 >= best_g.get(nk, math.inf):
                continue
            best_g[nk] = g2
            parent[nk] = (k, act, nxt)
            h2 = problem.h(nxt)
            if use_llm_reward:
                h2 += 0.8 * (1.0 - problem.llm_reward(nxt))
            if problem.use_ml:
                h2 += 0.8 * (1.0 - problem.score_state(nxt))
            counter += 1
            heapq.heappush(open_heap, (g2 + h2, -h2, counter, nxt))
            if len(tree) < 300:
                tree.append(_tree_row(nxt, k, act, g2, h2, g2 + h2, "frontier"))

    if expanded_keys:
        best = max(expanded_keys, key=lambda kk: parent[kk][2].depth)
        fail_state = parent[best][2]
    else:
        fail_state = start
    return _finish(
        "A*", query, problem, fail_state, parent, expanded, generated, pruned,
        cycles, expanded_keys, t0, tree, forced_failure=True,
    )


# ---------------------------------------------------------------------------
# MCTS with UCT
# ---------------------------------------------------------------------------
class _MCTSNode:
    __slots__ = ("state", "parent", "action", "children", "visits", "value", "untried", "depth")

    def __init__(self, state: State, parent=None, action: Optional[Action] = None) -> None:
        self.state = state
        self.parent = parent
        self.action = action
        self.children: List["_MCTSNode"] = []
        self.visits = 0
        self.value = 0.0
        self.depth = state.depth
        self.untried: Optional[List[Action]] = None


def mcts(
    kg: KnowledgeGraph,
    query: Query,
    *,
    simulations: int = 240,
    max_expansions: int = 3000,
    c: float = 1.25,
    rollout_horizon: int = 4,
    seed: int = 7,
    h_fn: Optional[Callable[[State], float]] = None,
    use_llm_reward: bool = False,
    guided_rollout: bool = True,
    **kw,
) -> SearchResult:
    t0 = time.perf_counter()
    problem = Problem(kg, query, h_fn=h_fn, use_llm_reward=use_llm_reward, **kw)
    rng = random.Random(seed)
    root = _MCTSNode(State.initial(query.start, query.must_visit))
    expanded = 0
    generated = 1
    pruned = 0
    cycles = 0
    tree: List[Dict[str, object]] = []
    goal_node: Optional[_MCTSNode] = None
    node_index: Dict[int, int] = {id(root): 0}
    tree.append({
        "id": 0, "parent": None, "key": f"{root.state.current}@0", "entity": root.state.current,
        "relation": "", "depth": 0, "g": 0, "h": 0, "f": 0,
        "visits": 0, "value": 0.0, "status": "root",
    })

    def collect_actions(node: _MCTSNode) -> List[Action]:
        nonlocal generated, pruned
        if node.untried is None:
            acts = problem.actions(node.state)
            generated += len(acts)
            node.untried = acts
        return node.untried

    def select(node: _MCTSNode) -> _MCTSNode:
        while True:
            if problem.is_goal(node.state):
                return node
            actions = collect_actions(node)
            if actions:
                return node
            if not node.children:
                return node
            node = max(
                node.children,
                key=lambda ch: (ch.value / max(1, ch.visits))
                + c * math.sqrt(math.log(max(1, node.visits)) / max(1, ch.visits)),
            )

    def expand(node: _MCTSNode) -> _MCTSNode:
        nonlocal expanded
        acts = collect_actions(node)
        if not acts:
            return node
        act = acts.pop(rng.randrange(len(acts)))
        nxt_state = problem.apply(node.state, act)
        child = _MCTSNode(nxt_state, node, act)
        node.children.append(child)
        expanded += 1
        idx = len(tree)
        node_index[id(child)] = idx
        parent_idx = node_index.get(id(node))
        h = problem.h(nxt_state)
        tree.append({
            "id": idx, "parent": parent_idx, "key": f"{nxt_state.current}@{nxt_state.must_ptr}", "entity": nxt_state.current,
            "relation": act.relation, "depth": nxt_state.depth,
            "g": nxt_state.depth, "h": h, "f": nxt_state.depth + h,
            "visits": 0, "value": 0.0,
            "status": "goal" if problem.is_goal(nxt_state) else "expanded",
        })
        return child

    def rollout(node: _MCTSNode) -> float:
        nonlocal expanded
        state = node.state
        best_partial = 0.0
        for _ in range(max(1, rollout_horizon)):
            if problem.is_goal(state):
                return 1.0
            acts = problem.actions(state)
            if not acts:
                break
            if guided_rollout and h_fn is not None:
                scores = []
                for a in acts:
                    ns = problem.apply(state, a)
                    scores.append(-problem.h(ns) / 2.0)
                mx = max(scores)
                exps = [math.exp(s - mx) for s in scores]
                total = sum(exps)
                probs = [e / total for e in exps]
                r = rng.random()
                acc = 0.0
                chosen = acts[-1]
                for a, p in zip(acts, probs):
                    acc += p
                    if r <= acc:
                        chosen = a
                        break
            else:
                chosen = acts[rng.randrange(len(acts))]
            state = problem.apply(state, chosen)
            expanded += 1
            if h_fn is not None:
                best_partial = max(best_partial, min(0.4, 1.0 / (1.0 + problem.h(state))))
        reward = 1.0 if problem.is_goal(state) else best_partial
        if use_llm_reward:
            reward = 0.75 * reward + 0.25 * problem.llm_reward(state)
        return reward

    def backprop(node: _MCTSNode, reward: float) -> None:
        while node is not None:
            node.visits += 1
            node.value += reward
            if id(node) in node_index and len(tree) > node_index[id(node)]:
                row = tree[node_index[id(node)]]
                row["visits"] = node.visits
                row["value"] = node.value / max(1, node.visits)
            node = node.parent

    for _ in range(simulations):
        if expanded >= max_expansions:
            break
        leaf = select(root)
        if not problem.is_goal(leaf.state):
            leaf = expand(leaf)
        reward = rollout(leaf)
        backprop(leaf, reward)
        if problem.is_goal(leaf.state) and (goal_node is None or leaf.state.depth < goal_node.state.depth):
            goal_node = leaf

    if goal_node is not None:
        state = goal_node.state
        # find the shallowest goal anywhere in the tree
        best_goal = goal_node
        stack = [root]
        while stack:
            n = stack.pop()
            if problem.is_goal(n.state) and n.state.depth < best_goal.state.depth:
                best_goal = n
            stack.extend(n.children)
        state = best_goal.state
        path, rels = problem.reconstruct(state)
        parent = _parent_map_from_root(root)
        return _finish(
            "MCTS", query, problem, state, parent, expanded, generated, pruned,
            cycles, [state.key()], t0, tree,
        )

    # failure: deepest node visited
    all_nodes = [root]
    stack = [root]
    while stack:
        n = stack.pop()
        all_nodes.extend(n.children)
        stack.extend(n.children)
    deepest = max(all_nodes, key=lambda n: n.state.depth)
    parent = _parent_map_from_root(root)
    return _finish(
        "MCTS", query, problem, deepest.state, parent, expanded, generated, pruned,
        cycles, [deepest.state.key()], t0, tree, forced_failure=True,
    )


def _parent_map_from_root(root: _MCTSNode):
    parent: Dict[Tuple[str, int], Tuple[Optional[Tuple[str, int]], Optional[Action], State]] = {
        root.state.key(): (None, None, root.state)
    }
    stack = [root]
    while stack:
        node = stack.pop()
        for ch in node.children:
            parent[ch.state.key()] = (node.state.key(), ch.action, ch.state)
            stack.append(ch)
    return parent


def _tree_row(state: State, parent_key, action: Optional[Action], g: float, h: float, f: float, status: str) -> Dict[str, object]:
    return {
        "key": f"{state.current}@{state.must_ptr}",
        "parent": f"{parent_key[0]}@{parent_key[1]}" if parent_key else None,
        "entity": state.current,
        "relation": action.relation if action else "",
        "depth": state.depth,
        "g": g, "h": h, "f": f, "visits": 0, "value": 0.0, "status": status,
    }


def _finish(
    method: str,
    query: Query,
    problem: Problem,
    state: State,
    parent,
    expanded: int,
    generated: int,
    pruned: int,
    cycles: int,
    expanded_keys: Sequence[Tuple[str, int]],
    t0: float,
    tree: List[Dict[str, object]],
    forced_failure: bool = False,
) -> SearchResult:
    elapsed = (time.perf_counter() - t0) * 1000.0
    success = problem.is_goal(state) and not forced_failure
    path, relations = problem.reconstruct(state)
    # mark which expanded states lie on the returned path
    on_path: Set[Tuple[str, int]] = set()
    cur = state.key()
    guard: Set[Tuple[str, int]] = set()
    while cur is not None and cur in parent and cur not in guard:
        guard.add(cur)
        on_path.add(cur)
        prev = parent[cur][0]
        if prev is None:
            break
        cur = prev
    redundant = max(0, len(set(expanded_keys)) - len(on_path & set(expanded_keys)))
    if forced_failure:
        redundant = len(set(expanded_keys))
    if method in {"BFS", "A*"} and expanded_keys:
        rebuilt = []
        for k in expanded_keys[:120]:
            pkey, action, st = parent.get(k, (None, None, state))
            h = problem.h(st)
            rebuilt.append(_tree_row(st, pkey, action, float(st.depth), h, float(st.depth) + h, "expanded"))
        tree = rebuilt
    path_strings = {f"{e}@{p}" for e, p in on_path}
    for row in tree:
        key = row.get("key")
        if key in path_strings:
            row["status"] = "goal_path"
    pruned = max(pruned, sum(problem.rule_hits.values()))
    answer = state.current if success else None
    explanation = ""
    if success and problem.advisor is not None:
        try:
            explanation = problem.advisor.explain(query, state, problem.kg)
            problem.llm_calls += 1
        except Exception:
            explanation = ""
    return SearchResult(
        method=method,
        qid=query.qid,
        success=success,
        answer=answer,
        path=path,
        relations=relations,
        expanded=expanded,
        generated=generated,
        pruned=pruned,
        cycle_actions=cycles,
        redundant_expansions=redundant,
        elapsed_ms=elapsed,
        llm_calls=problem.llm_calls,
        rule_hits=dict(problem.rule_hits),
        explanation=explanation,
        tree=tree,
        extra={"max_expansions_reached": expanded >= 2000},
    )


def format_path(kg: KnowledgeGraph, path: Sequence[str], relations: Sequence[str]) -> str:
    if not path:
        return ""
    parts = [kg.label(path[0])]
    for rel, nxt in zip(relations, path[1:]):
        parts.append(f" --{rel}--> {kg.label(nxt)}")
    return "".join(parts)
