"""Render experiment figures with Pillow (no matplotlib dependency)."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from .kg_data import build_kg

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
FONT_FALLBACK = "C:/Windows/Fonts/arial.ttf"
COLORS = {
    "bg": "#fbfbfd",
    "ink": "#1f2937",
    "muted": "#6b7280",
    "grid": "#e5e7eb",
    "blue": "#2563eb",
    "green": "#059669",
    "orange": "#d97706",
    "red": "#dc2626",
    "purple": "#7c3aed",
    "teal": "#0f766e",
    "gray": "#94a3b8",
    "goal": "#16a34a",
    "path": "#22c55e",
    "frontier": "#cbd5e1",
}


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in (FONT_PATH, FONT_FALLBACK):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _text(draw: ImageDraw.ImageDraw, xy, s: str, size: int = 16, fill: str = COLORS["ink"], anchor: str = "la") -> None:
    draw.text(xy, s, font=_font(size), fill=fill, anchor=anchor)


def render_schema(kg=None) -> Path:
    kg = kg or build_kg()
    W, H = 1280, 760
    img = Image.new("RGB", (W, H), COLORS["bg"])
    d = ImageDraw.Draw(img)
    _text(d, (40, 28), "Respiratory disease KG schema", 28, COLORS["ink"])
    _text(d, (40, 66), f"{kg.stats()['entities']} entities / {kg.stats()['triples']} triples / {kg.stats()['relations']} relation types", 15, COLORS["muted"])
    boxes = {
        "Disease": (80, 220, 250, 90, "#dbeafe", "#1d4ed8"),
        "Symptom": (80, 470, 210, 74, "#fce7f3", "#be185d"),
        "RiskFactor": (80, 590, 220, 74, "#fef3c7", "#b45309"),
        "Complication": (410, 220, 250, 90, "#fee2e2", "#b91c1c"),
        "Drug": (760, 220, 210, 90, "#dcfce7", "#15803d"),
        "DrugClass": (1050, 220, 190, 90, "#ede9fe", "#6d28d9"),
        "Gene": (410, 470, 190, 74, "#e0f2fe", "#0369a1"),
        "Test": (760, 470, 190, 74, "#f3e8ff", "#7e22ce"),
    }
    for name, (x, y, w, h, fill, stroke) in boxes.items():
        d.rounded_rectangle((x, y, x + w, y + h), radius=16, fill=fill, outline=stroke, width=3)
        _text(d, (x + w / 2, y + h / 2 - 8), name, 22, stroke, "mm")

    def arrow(p1, p2, label, color="#475569", curve=0):
        x1, y1 = p1
        x2, y2 = p2
        d.line((x1, y1, x2, y2), fill=color, width=3)
        ang = math.atan2(y2 - y1, x2 - x1)
        for da in (0.45, -0.45):
            ax = x2 - 12 * math.cos(ang + da)
            ay = y2 - 12 * math.sin(ang + da)
            d.line((x2, y2, ax, ay), fill=color, width=3)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        _text(d, (mx, my - 16), label, 13, color, "mm")

    arrow((330, 265), (410, 265), "complication")
    arrow((660, 265), (760, 265), "treated_by")
    arrow((970, 265), (1050, 265), "drug_class")
    arrow((205, 310), (205, 470), "has_symptom")
    arrow((205, 590), (205, 545), "risk_factor")
    arrow((410, 507), (410, 310), "associated_disease")
    arrow((600, 507), (760, 310), "targeted_by")
    arrow((330, 310), (410, 470), "target_gene")
    arrow((250, 310), (760, 470), "diagnosed_by")
    _text(d, (40, 690), "Goal: find a typed terminal node satisfying ordered anchors; relations are not given to the solver.", 15, COLORS["muted"])
    out = FIGURES / "kg_schema.png"
    img.save(out)
    return out


def _bar_panel(d, x, y, w, h, values, labels, title, color, max_value=None, value_fmt="{:.2f}"):
    _text(d, (x, y), title, 20, COLORS["ink"])
    max_value = max_value or max(max(values), 1e-9)
    n = len(values)
    row_h = h / max(1, n)
    for i, (v, label) in enumerate(zip(values, labels)):
        yy = y + 40 + i * row_h
        bw = (w - 230) * (v / max_value) if max_value else 0
        d.rounded_rectangle((x + 200, yy, x + 200 + max(2, bw), yy + row_h * 0.55), radius=6, fill=color)
        _text(d, (x + 190, yy + 3), label, 13, COLORS["muted"], "ra")
        _text(d, (x + 210 + max(2, bw), yy + 3), value_fmt.format(v), 13, COLORS["ink"], "la")


def render_methods(summary: Dict[str, dict]) -> Path:
    methods = ["BFS", "A*_manual", "A*_GA", "A*_GA+LLM", "A*_GA+rules", "A*_GA+ML", "Hybrid", "MCTS", "MCTS+LLM"]
    methods = [m for m in methods if m in summary]
    labels = [m.replace("_", " ") for m in methods]
    acc = [summary[m]["accuracy"] * 100 for m in methods]
    exp = [summary[m]["avg_expanded"] for m in methods]
    W, H = 1500, 760
    img = Image.new("RGB", (W, H), COLORS["bg"])
    d = ImageDraw.Draw(img)
    _text(d, (40, 24), "Search-kernel comparison on the held-out test split", 26, COLORS["ink"])
    _text(d, (40, 62), "Accuracy (left) and average expanded nodes (right); lower is better on the right.", 15, COLORS["muted"])
    _bar_panel(d, 50, 110, 650, 560, acc, labels, "Answer accuracy (%)", COLORS["blue"], 100, "{:.1f}")
    _bar_panel(d, 790, 110, 650, 560, exp, labels, "Average expanded nodes", COLORS["orange"], max(exp) * 1.1, "{:.1f}")
    out = FIGURES / "method_comparison.png"
    img.save(out)
    return out


def render_budget(summary: Dict[str, dict]) -> Path:
    methods = ["BFS", "A*_manual", "A*_GA", "A*_GA+LLM", "A*_GA+rules", "A*_GA+ML", "Hybrid"]
    methods = [m for m in methods if m in summary]
    labels = [m.replace("_", " ") for m in methods]
    acc = [summary[m]["accuracy"] * 100 for m in methods]
    exp = [summary[m]["avg_expanded"] for m in methods]
    W, H = 1450, 650
    img = Image.new("RGB", (W, H), COLORS["bg"])
    d = ImageDraw.Draw(img)
    _text(d, (40, 24), "Equal-budget stress test: 60 expanded nodes", 26, COLORS["ink"])
    _text(d, (40, 62), "Blind BFS runs out of budget on deeper questions; heuristic A* still reaches the goal.", 15, COLORS["muted"])
    _bar_panel(d, 50, 110, 650, 450, acc, labels, "Answer accuracy (%)", COLORS["blue"], 100, "{:.1f}")
    _bar_panel(d, 790, 110, 600, 450, exp, labels, "Average expanded nodes (cap 60)", COLORS["orange"], 60, "{:.1f}")
    out = FIGURES / "budget_comparison.png"
    img.save(out)
    return out


def _line_plot(d, x, y, w, h, xs, series, colors, title, y_max=None, y_label="", y_min=0.0):
    _text(d, (x, y), title, 19, COLORS["ink"])
    d.rectangle((x, y + 40, x + w, y + 40 + h), outline=COLORS["grid"], width=2)
    y_max = y_max or max(max([v for v in s if v is not None] or [1]) for s in series) * 1.1
    y_min = min(y_min, y_max - 1e-6)
    for gi in range(5):
        yy = y + 40 + h * gi / 4
        d.line((x, yy, x + w, yy), fill=COLORS["grid"], width=1)
        _text(d, (x - 8, yy), f"{y_min + (y_max-y_min) * (1 - gi / 4):.2f}", 12, COLORS["muted"], "rm")
    xmin, xmax = min(xs), max(xs) if len(xs) > 1 else min(xs) + 1
    for s, color in zip(series, colors):
        points = []
        for xx, yy in zip(xs, s):
            if yy is None:
                continue
            px = x + (xx - xmin) / max(1e-9, xmax - xmin) * w
            py = y + 40 + h * (1 - (yy - y_min) / max(1e-9, y_max - y_min))
            points.append((px, py))
        if len(points) > 1:
            d.line(points, fill=color, width=3)
        for p in points:
            d.ellipse((p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4), fill=color)
    if y_label:
        _text(d, (x + w / 2, y + h + 62), y_label, 13, COLORS["muted"], "mm")


def render_ga(ga: Dict[str, object]) -> Path:
    hist = ga.get("history", [])
    xs = [int(r["generation"]) for r in hist]
    fit = [float(r["best_fitness"]) for r in hist]
    success = [float(r["val_success"]) * 100 for r in hist]
    train_s = [float(r["train_success"]) * 100 if "train_success" in r else None for r in hist]
    test_s = [float(r["test_success"]) * 100 if "test_success" in r else None for r in hist]
    exp = [float(r["val_expanded"]) for r in hist]
    test_exp = [float(r["test_expanded"]) if "test_expanded" in r else None for r in hist]
    W, H = 1500, 700
    img = Image.new("RGB", (W, H), COLORS["bg"])
    d = ImageDraw.Draw(img)
    _text(d, (40, 24), "GA evolution of A* heuristic weights", 26, COLORS["ink"])
    _text(d, (40, 62), "Fitness = 100 x success - expanded-node penalty - step penalty - redundancy penalty.", 15, COLORS["muted"])
    _line_plot(d, 90, 110, 650, 430, xs, [fit], [COLORS["purple"]], "Best fitness (validation)", max(fit) + 0.2, "generation", y_min=min(fit) - 0.2)
    _line_plot(d, 820, 110, 620, 430, xs, [exp, test_exp], [COLORS["green"], COLORS["orange"]], "Expanded nodes: validation / test", max(exp) * 1.15, "generation")
    _text(d, (820, 590), "val expanded", 14, COLORS["green"])
    _text(d, (970, 590), "test expanded", 14, COLORS["orange"])
    out = FIGURES / "ga_evolution.png"
    img.save(out)
    return out


def render_noise(rows: Sequence[dict]) -> Path:
    xs = [float(r["noise"]) * 100 for r in rows]
    acc = [float(r["accuracy"]) * 100 for r in rows]
    exp = [float(r["avg_expanded"]) for r in rows]
    W, H = 1300, 620
    img = Image.new("RGB", (W, H), COLORS["bg"])
    d = ImageDraw.Draw(img)
    _text(d, (40, 24), "LLM hallucination stress test", 26, COLORS["ink"])
    _text(d, (40, 62), "Mock-LLM noise flips action validity and path rewards; search answer comes from the goal node.", 15, COLORS["muted"])
    _line_plot(d, 90, 110, 520, 390, xs, [acc], [COLORS["red"]], "Accuracy (%)", 100, "LLM noise (%)")
    _line_plot(d, 720, 110, 520, 390, xs, [exp], [COLORS["orange"]], "Average expanded nodes", max(exp) * 1.1, "LLM noise (%)")
    out = FIGURES / "llm_noise.png"
    img.save(out)
    return out


def _tree_layout(tree: Sequence[dict], max_nodes: int = 70):
    rows = []
    for row in tree:
        nid = row.get("key", row.get("id"))
        if nid is None:
            continue
        rows.append((nid, row))
    # keep goal-path nodes and a prefix of the remaining tree
    chosen = []
    seen = set()
    for nid, row in rows:
        if row.get("status") in ("goal_path", "goal") and nid not in seen:
            chosen.append((nid, row)); seen.add(nid)
    for nid, row in rows:
        if len(chosen) >= max_nodes:
            break
        if nid not in seen:
            chosen.append((nid, row)); seen.add(nid)
    ids = {nid for nid, _ in chosen}
    nodes = {nid: dict(row) for nid, row in chosen}
    children: Dict[object, List[object]] = {nid: [] for nid in ids}
    roots = []
    for nid, row in nodes.items():
        p = row.get("parent")
        if p in ids and p != nid:
            children[p].append(nid)
        else:
            roots.append(nid)
    # deterministic order
    for k in children:
        children[k].sort(key=lambda x: str(x))
    roots.sort(key=lambda x: str(x))
    return nodes, children, roots


def _draw_tree(nodes, children, roots, kg, title: str, subtitle: str, out: Path, max_depth: int = 5) -> Path:
    # compact layered grid: each depth wraps into rows of at most 7 nodes.
    groups: Dict[int, List[object]] = {}
    for nid, row in nodes.items():
        groups.setdefault(int(row.get("depth", 0)), []).append(nid)
    max_cols = min(7, max((len(v) for v in groups.values()), default=1))
    W = 1500
    xstep = (W - 180) / max_cols
    rowstep = 82
    depth_y: Dict[int, float] = {}
    y = 150.0
    for dep in sorted(groups):
        rows = (len(groups[dep]) + max_cols - 1) // max_cols
        depth_y[dep] = y
        y += rows * rowstep + 45
    H = max(560, int(y + 50))
    pos: Dict[object, Tuple[float, float]] = {}
    for dep, ns in groups.items():
        ns = sorted(ns, key=lambda n: (str(nodes[n].get("parent", "")), str(n)))
        for i, n in enumerate(ns):
            col = i % max_cols
            row = i // max_cols
            pos[n] = (90 + (col + 0.5) * xstep, depth_y[dep] + row * rowstep)

    img = Image.new("RGB", (W, H), COLORS["bg"])
    d = ImageDraw.Draw(img)
    _text(d, (40, 24), title, 25, COLORS["ink"])
    _text(d, (40, 58), subtitle[:130], 14, COLORS["muted"])

    def screen(n):
        return pos[n]

    for nid, row in nodes.items():
        p = row.get("parent")
        if p in pos and p != nid:
            p1, p2 = screen(p), screen(nid)
            d.line((p1[0], p1[1] + 18, p2[0], p2[1] - 18), fill="#94a3b8", width=2)
    for nid, row in nodes.items():
        x, y = screen(nid)
        status = row.get("status", "expanded")
        color = COLORS["path"] if status == "goal_path" else COLORS["goal"] if status == "goal" else COLORS["frontier"] if status == "frontier" else "#dbeafe"
        outline = COLORS["green"] if status in ("goal_path", "goal") else COLORS["blue"] if status == "expanded" else COLORS["gray"]
        r = 19
        d.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=outline, width=3)
        label = kg.label(str(row.get("entity", ""))) if kg else str(row.get("entity", ""))
        if len(label) > 10:
            label = label[:9] + "…"
        _text(d, (x, y + 23), label, 11, COLORS["ink"], "ma")
        extra = ""
        if "visits" in row and row.get("visits"):
            extra = f"N={row['visits']}"
        elif "h" in row:
            extra = f"h={float(row.get('h', 0)):.1f}"
        if extra:
            _text(d, (x, y - 31), extra, 10, COLORS["muted"], "ma")
    _text(d, (40, H - 28), "Green: returned goal path. Blue: expanded. Grey: frontier.", 13, COLORS["muted"])
    img.save(out)
    return out


def render_trees(samples: Sequence[dict], kg) -> List[Path]:
    outs: List[Path] = []
    for si, sample in enumerate(samples):
        for method in ("BFS", "A*_GA", "MCTS"):
            m = sample["methods"].get(method)
            if not m:
                continue
            tree = m.get("tree", [])
            if not tree:
                continue
            nodes, children, roots = _tree_layout(tree, max_nodes=30 if method in ("BFS", "MCTS") else 24)
            title = f"{method} search tree — {sample['qid']}"
            subtitle = (
                f"{sample['question']}  |  expanded={m.get('expanded')}  |  "
                f"gold={'/'.join(sample.get('gold_answers', []))}"
            )
            out = FIGURES / f"tree_{si+1}_{method.replace('*','star').replace('+','plus')}.png"
            _draw_tree(nodes, children, roots, kg, title, subtitle, out, max_depth=5)
            outs.append(out)
            if si == 0:
                copy = FIGURES / f"search_tree_{method.replace('*','star').replace('+','plus')}.png"
                shutil.copyfile(out, copy)
                outs.append(copy)
    return outs


def render_architecture() -> Path:
    W, H = 1300, 620
    img = Image.new("RGB", (W, H), COLORS["bg"])
    d = ImageDraw.Draw(img)
    _text(d, (40, 24), "Hybrid architecture: rules + learned value + heuristic search", 25, COLORS["ink"])
    _text(d, (40, 60), "The LLM only scores actions / partial paths; the answer is always read from the search goal state.", 14, COLORS["muted"])

    def box(x, y, w, h, title, body, fill, stroke):
        d.rounded_rectangle((x, y, x + w, y + h), radius=14, fill=fill, outline=stroke, width=3)
        _text(d, (x + w / 2, y + 26), title, 19, stroke, "mm")
        _text(d, (x + 20, y + 58), body, 13, COLORS["ink"], "la")

    box(40, 130, 260, 120, "Question", "entities + target type\nordered anchors", "#dbeafe", "#1d4ed8")
    box(360, 130, 260, 120, "State space", "current node\nvisited / progress / depth", "#e0f2fe", "#0369a1")
    box(680, 130, 260, 120, "Search kernel", "BFS / A* / MCTS\nf = g + h", "#dcfce7", "#15803d")
    box(1000, 130, 250, 120, "Answer", "goal node + path\nNL explanation", "#ede9fe", "#6d28d9")
    box(360, 360, 260, 120, "Expert rules", "cycle / depth / anchor\ncontraindication", "#fef3c7", "#b45309")
    box(680, 360, 260, 120, "ML path value", "logistic regression\np(success | state)", "#fce7f3", "#be185d")
    box(1000, 360, 250, 120, "LLM advisor", "action legality\npath reward; no answer", "#fee2e2", "#b91c1c")

    def arr(p1, p2):
        d.line((p1[0], p1[1], p2[0], p2[1]), fill="#64748b", width=3)
        import math as _m
        ang = _m.atan2(p2[1] - p1[1], p2[0] - p1[0])
        for da in (0.45, -0.45):
            d.line((p2[0], p2[1], p2[0] - 12 * _m.cos(ang + da), p2[1] - 12 * _m.sin(ang + da)), fill="#64748b", width=3)

    arr((300, 190), (360, 190))
    arr((620, 190), (680, 190))
    arr((940, 190), (1000, 190))
    arr((490, 360), (490, 250))
    arr((810, 360), (810, 250))
    arr((1125, 360), (1125, 250))
    arr((620, 420), (680, 420))
    _text(d, (40, 560), "Rules prune; ML adds a value prior; LLM re-ranks branches; GA tunes the heuristic weights.", 14, COLORS["muted"])
    out = FIGURES / "hybrid_architecture.png"
    img.save(out)
    return out


def main() -> None:
    data = json.loads((RESULTS / "experiment.json").read_text(encoding="utf-8"))
    kg = build_kg()
    outs = [render_schema(kg), render_architecture()]
    if "main" in data:
        outs.append(render_methods(data["main"]["summary"]))
    if data.get("budget"):
        outs.append(render_budget(data["budget"]["summary"]))
    if "ga" in data:
        outs.append(render_ga(data["ga"]))
    if data.get("llm_noise"):
        outs.append(render_noise(data["llm_noise"]))
    if data.get("tree_samples"):
        outs.extend(render_trees(data["tree_samples"], kg))
    print("rendered", len(outs), "figures")
    for p in outs:
        print(p.name)


if __name__ == "__main__":
    main()
