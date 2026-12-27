"""Generate the Chinese experiment report in Markdown, HTML and DOCX."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Dict, List, Sequence

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from docx.oxml.ns import qn

from .kg_data import build_kg
from .questions import load_questions

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
FIG = ROOT / "figures"
REPORT.mkdir(parents=True, exist_ok=True)


def load_json(name: str):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def f1(x: float) -> str:
    return f"{x:.1f}"


def f2(x: float) -> str:
    return f"{x:.2f}"


def f3(x: float) -> str:
    return f"{x:.3f}"


def md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def figure(name: str, caption: str) -> str:
    return f"![{caption}](../figures/{name})\n\n*图：{caption}*"


def path_text(kg, path: Sequence[str], rels: Sequence[str]) -> str:
    if not path:
        return "（无路径）"
    parts = [kg.label(path[0])]
    for rel, nxt in zip(rels, path[1:]):
        parts.append(f" --{rel}--> {kg.label(nxt)}")
    return "".join(parts)


def build_markdown() -> str:
    data = load_json("experiment.json")
    stability = load_json("ga_stability.json")
    cases = load_json("case_studies.json")
    kg = build_kg()
    questions = load_questions(ROOT / "data" / "questions.json")

    meta = data["meta"]
    main = data["main"]
    budget = data["budget"]
    ga = data["ga"]
    clf = data["classifier"]
    noise = data["llm_noise"]
    weights = ga["best_weights"]
    manual = ga["manual_weights"]
    features = ["type_dist", "anchor_dist", "progress_gap", "degree", "visited_ratio", "next_anchor", "is_target"]

    kg_stats = meta["kg"]
    splits = meta["splits"]
    patterns = meta["patterns"]
    rel_counts = meta["relation_counts"]

    # method table
    method_names = ["BFS", "A*_manual", "A*_GA", "A*_GA+LLM", "A*_GA+rules", "A*_GA+ML", "Hybrid", "MCTS", "MCTS+LLM"]
    method_rows = []
    for m in method_names:
        s = main["summary"][m]
        method_rows.append([
            m,
            pct(s["accuracy"]),
            f1(s["avg_expanded"]),
            f2(s["avg_steps"]),
            pct(s["avg_redundant_ratio"]),
            pct(s["avg_cycle_rate"]),
            f2(s["avg_ms"]),
            s["total_llm_calls"],
            s["total_pruned"],
        ])

    budget_rows = []
    for m in ["BFS", "A*_manual", "A*_GA", "A*_GA+LLM", "A*_GA+rules", "A*_GA+ML", "Hybrid"]:
        s = budget["summary"][m]
        budget_rows.append([m, pct(s["accuracy"]), f1(s["avg_expanded"]), f2(s["avg_steps"])])

    # by-hop budget
    hop_rows = []
    for m in ["BFS", "A*_manual", "A*_GA"]:
        s = budget["summary"][m]
        row = [m]
        for hop in ("2", "3", "4"):
            h = s["by_hop"].get(hop)
            row.append(pct(h["accuracy"]) if h else "-")
        hop_rows.append(row)

    split_rows = []
    for split_name in ("train", "val", "test"):
        man = data["manual_vs_ga"][split_name]["manual"]
        opt = data["manual_vs_ga"][split_name]["ga"]
        ratio = man["avg_expanded"] / max(1e-9, opt["avg_expanded"])
        split_rows.append([
            split_name,
            pct(man["success_rate"]),
            f1(man["avg_expanded"]),
            pct(opt["success_rate"]),
            f1(opt["avg_expanded"]),
            f1(ratio) + "x",
        ])

    weight_rows = [[name, f3(m), f3(g)] for name, m, g in zip(features, manual, weights)]

    stability_rows = []
    for run in stability["runs"]:
        stability_rows.append([
            run["seed"],
            f1(run["test"]["avg_expanded"]),
            pct(run["test"]["success_rate"]),
            "[" + ", ".join(f2(x) for x in run["weights"]) + "]",
        ])

    noise_rows = []
    for r in noise:
        noise_rows.append([
            f"{r['noise'] * 100:.0f}%",
            pct(r["accuracy"]),
            f1(r["avg_expanded"]),
            f2(r["avg_steps"]),
            r["total_pruned"],
            r["total_llm_calls"],
        ])

    rel_rows = [[r, c] for r, c in list(rel_counts.items())[:14]]

    # question examples
    examples = []
    for pattern in ["P2", "P3", "P4a", "P4b", "P4c", "P3gene"]:
        q = next((x for x in questions if x.pattern == pattern), None)
        if q:
            examples.append([
                pattern,
                q.hops,
                q.question[:62] + ("..." if len(q.question) > 62 else ""),
                "/".join(kg.label(a) for a in q.gold_answers),
            ])

    # failures
    fail_lines = []
    for m, fs in main["failures"].items():
        for f in fs:
            fail_lines.append(
                f"- **{m}** 在 {f['qid']} 上失败：返回 {f['answer'] or '空'}，"
                f"标准答案 {', '.join(kg.label(a) for a in f['gold_answers'])}；"
                f"扩展 {f['expanded']} 个节点，路径为 {path_text(kg, f['path'], f['relations'])}。"
            )
    for m, fs in budget["failures"].items():
        for f in fs[:2]:
            fail_lines.append(
                f"- **{m}（60 节点预算）** 在 {f['qid']} 上失败：返回空；"
                f"标准答案 {', '.join(kg.label(a) for a in f['gold_answers'])}；"
                f"预算耗尽前扩展 {f['expanded']} 个节点。"
            )
    nf = cases.get("noise_failure")
    if nf:
        fail_lines.append(
            f"- **LLM 噪声 35%** 在 {nf['qid']} 上失败：搜索走到 "
            f"{path_text(kg, nf['path'], nf['relations'])} 后无目标；标准答案为 "
            f"{', '.join(kg.label(a) for a in nf['gold_answers'])}；"
            f"共发生 {nf['rule_hits'].get('llm_veto', 0)} 次 LLM 否决，说明合法分支被幻觉误杀。"
        )

    exp_sample = cases.get("explanation_sample")
    expl = exp_sample["explanation"] if exp_sample else ""

    # classifier
    cm = clf["metrics"]
    classifier_rows = [
        ["训练状态样本", clf["train"]["n"], clf["train"]["positives"], clf["train"]["negatives"]],
        ["验证状态样本", clf["val"]["n"], clf["val"]["positives"], clf["val"]["negatives"]],
        ["验证集准确率 / AUC", f2(cm["accuracy"]), "AUC", f3(cm["auc"])],
        ["验证集 precision / recall", f3(cm["precision"]), f3(cm["recall"]), "-"],
    ]

    rule_a = main["summary"]["A*_GA+rules"]["rule_hits"]
    rule_h = main["summary"]["Hybrid"]["rule_hits"]
    rule_rows = [
        ["R_CYCLE", "动作回到已访问实体", "硬剪枝", 0, 0],
        ["R_DEPTH", "超过最大跳数", "硬剪枝", 0, 0],
        ["R_UNREACHABLE_TARGET", "类型层不可达目标", "硬剪枝", rule_a.get("R_UNREACHABLE_TARGET", 0), rule_h.get("R_UNREACHABLE_TARGET", 0)],
        ["R_ANCHOR_UNREACHABLE", "剩余步数不足以经过锚点", "硬剪枝", rule_a.get("R_ANCHOR_UNREACHABLE", 0), rule_h.get("R_ANCHOR_UNREACHABLE", 0)],
        ["R_CONTRAINDICATION", "药物禁用于路径上的疾病", "硬剪枝", rule_a.get("R_CONTRAINDICATION", 0), rule_h.get("R_CONTRAINDICATION", 0)],
        ["HUB_RISK", "高分支节点/偏离答案类型", "软惩罚", "-", "-"],
    ]

    best_gen = ga["history"][-1]
    parts: List[str] = []
    add = parts.append

    add("# 基于知识图谱的多跳问答：启发式搜索、GA、LLM 与混合专家系统")
    add("")
    add("**实验报告｜呼吸系统疾病诊疗小图谱｜2026-12-25**")
    add("")
    add("项目源码 https://github.com/jade-individual/kg-path-search （公开）。\n\n## 摘要")
    add("")
    add(
        f"本工作构建了一个自包含的呼吸系统疾病诊疗知识图谱（{kg_stats['entities']} 个实体、"
        f"{kg_stats['triples']} 条三元组、{kg_stats['relations']} 种关系），并生成 "
        f"{meta['questions']} 个 2–4 跳问答（训练/验证/测试 = "
        f"{splits['train']}/{splits['val']}/{splits['test']}）。将多跳问答建模为带有序锚点约束的状态空间搜索，"
        "实现 BFS、A* 与 MCTS 三套内核；用 7 维特征参数化启发函数，以验证集成功率和搜索步数为适应度，"
        "用遗传算法自动调参；再使用规则模拟 LLM，进行动作合法性校验、路径 reward 与自然语言解释，"
        "并训练逻辑回归路径价值分类器、搭建轻量专家规则，形成规则+学习+搜索的混合架构。"
    )
    add("")
    add(
        f"主要结果：无预算限制时所有最佳优先方法在测试集上准确率均为 100%，但平均扩展节点数从 BFS 的 "
        f"{f1(main['summary']['BFS']['avg_expanded'])} 降到手工 A* 的 "
        f"{f1(main['summary']['A*_manual']['avg_expanded'])}、GA-A* 的 "
        f"{f1(main['summary']['A*_GA']['avg_expanded'])}。在相同 60 节点预算下，"
        f"BFS 准确率仅 {pct(budget['summary']['BFS']['accuracy'])}，手工 A* 为 "
        f"{pct(budget['summary']['A*_manual']['accuracy'])}，GA-A* 为 "
        f"{pct(budget['summary']['A*_GA']['accuracy'])}。模拟评分使 MCTS 多答对 1 题（"
        f"{pct(main['summary']['MCTS']['accuracy'])} → {pct(main['summary']['MCTS+LLM']['accuracy'])}），"
        f"但在已经很强的 A* 上没有额外准确率收益；当模拟噪声从 0 升到 50% 时，"
        f"A*-LLM 准确率从 {pct(noise[0]['accuracy'])} 降到 {pct(noise[-1]['accuracy'])}，"
        f"平均扩展节点从 {f1(noise[0]['avg_expanded'])} 升到 {f1(noise[-1]['avg_expanded'])}。"
        "本实验未调用真实模型。结构化启发式减少了扩展量，模拟建议的收益依赖搜索方法。"
    )
    add("")
    add("**关键词**：知识图谱问答；多跳推理；A*；MCTS；遗传算法；大语言模型；专家系统；混合智能")
    add("")
    add("---")
    add("")
    add("## 1. 领域图谱与多跳问答集")
    add("")
    add("### 1.1 为什么选呼吸系统疾病诊疗")
    add("")
    add(
        "该领域天然包含“症状—疾病—并发症—药物—药物类别”和“基因—疾病—靶向药”等链式结构，"
        "2–4 跳路径在临床语义上可解释；同时实体类型清晰，适合做类型约束与可审计的搜索。"
        "图谱为教学/研究用人工整理子集，事实以图谱内部为准，不构成临床建议。"
    )
    add("")
    add(figure("kg_schema.png", "呼吸系统疾病诊疗图谱的模式层与主要关系"))
    add("")
    add(
        f"图谱包含 {kg_stats['diseases']} 个疾病、{kg_stats['symptoms']} 个症状、"
        f"{kg_stats['complications']} 个并发症、{kg_stats['drugs']} 个药物、"
        f"{kg_stats['drug_classes']} 个药物类别、{kg_stats['genes']} 个基因、"
        f"{kg_stats['risk_factors']} 个危险因素、{kg_stats['tests']} 个检查。"
        "关系表如下（截取前 14 类）："
    )
    add("")
    add(md_table(["关系", "三元组数"], rel_rows))
    add("")
    add("### 1.2 问题模式")
    add("")
    add(
        "问题不向求解器暴露关系名，只给出起点、目标类型和必须按顺序经过的锚点实体。"
        "例如“与基因 EGFR 相关的疾病肺癌若并发胸腔积液，治疗该并发症的药物属于哪一类？”"
        "对应起点 EGFR、目标类型 DrugClass、锚点 [LungCancer, pleural_effusion]、最大 4 跳。"
        "这种表示保留了多跳约束，但把自然语言解析留给上层模块。"
    )
    add("")
    add(md_table(["模式", "跳数", "问题示例（截断）", "标准答案"], examples))
    add("")
    add(
        f"共 {meta['questions']} 题：P2 24 题（2 跳，疾病→并发症→药物），P3 24 题（3 跳，"
        "疾病→并发症→药物→类别），P4a/P4b/P4c 各 12 题（4 跳，分别从基因/危险因素/症状出发），"
        "P3gene 6 题（3 跳，疾病→靶点基因→靶向药→类别）。"
        "按模式分层切分为训练/验证/测试，避免某一跳数只出现在一个 split。"
    )
    add("")
    add("### 1.3 标准答案与路径")
    add("")
    add(
        "每个问题保存一条 gold path 和一个答案集合。答案集合由目标节点在同一语义位置上所有合法取值构成"
        "（例如同一并发症的多种药物/多个药物类别），因此只要搜索返回其中任意一个合法答案即判对。"
        "这种判定避免把“多答案问题”误判为单答案。"
    )
    add("")
    add("---")
    add("")
    add("## 2. 状态空间建模")
    add("")
    add("### 2.1 形式化定义")
    add("")
    add(
        "状态定义为五元组 S = (v, P, V, k, d)：v 是当前实体；P 是从起点到 v 的实体/关系路径；"
        "V 是已访问实体集合；k 是有序锚点进度（已按顺序满足的锚点数）；d 是当前跳数。"
        "初始状态为 (start, [start], {start}, 0, 0)。"
    )
    add("")
    add(
        "动作 A = (r, t) 表示沿图谱中的一条有向边从 v 走到 t，关系为 r。转移规则："
        "若 t 未访问、d + 1 ≤ max_hops，且专家规则/LLM 未否决，则新状态为 "
        "(t, P+[t], V∪{t}, k+1 若 t 是下一个锚点否则 k, d+1)。"
        "终止条件：当前实体类型等于目标类型，且 k 等于锚点总数；或达到最大跳数/扩展预算。"
    )
    add("")
    add(
        "对最佳优先搜索，用 (v, k) 作为状态支配键：同一实体、同一锚点进度下，较短路径支配较长路径。"
        "MCTS 则保留完整状态，以便树节点对应不同的已访问集合。"
    )
    add("")
    add("### 2.2 搜索复杂度与难点")
    add("")
    add(
        "若平均分支因子为 b、最大深度为 d，朴素树搜索的节点规模为 O(b^d)。本图谱中疾病节点可连出"
        "症状、并发症、药物、基因、危险因素、检查、科室等十余类边，4 跳时盲搜会迅速膨胀。"
        "但问题给出的目标类型和有序锚点提供了强约束：正确的下一跳通常只有一类，"
        "这正是启发函数可以压缩搜索空间的原因。"
    )
    add("")
    add("---")
    add("")
    add("## 3. 三套搜索内核")
    add("")
    add("### 3.1 BFS")
    add("")
    add(
        "BFS 使用 FIFO 队列，按跳数逐层扩展，第一次弹出目标状态时得到最短跳数解。"
        "它不需要启发函数，是“盲目搜索”基线；缺点是会扩展大量与答案类型无关的节点，"
        "在 4 跳问题上尤其明显。"
    )
    add("")
    add("### 3.2 A* 与加权 A*")
    add("")
    add(
        "A* 维护优先队列，按 f(n) = g(n) + h(n) 排序，g 为已走跳数，h 为参数化启发值。"
        "本实现使用加权 A*（h 可大于真实剩余代价），因此不保证最优跳数，但能显著减少扩展；"
        "目标测试在节点弹出时执行。"
    )
    add("")
    add("### 3.3 MCTS")
    add("")
    add(
        "MCTS 使用 UCT：选择阶段最大化 Q/N + c√(ln N_parent / N_child)，"
        "扩展阶段加入未尝试动作，模拟阶段进行最多 4 步的 guided rollout，回传阶段更新访问数与价值。"
        "rollout 以启发值的 softmax 作为动作概率，避免纯随机模拟在 4 跳空间里几乎找不到目标。"
        "MCTS 的扩展计数包含树节点与 rollout 节点，因此与 BFS/A* 的“弹出节点数”不是同一口径。"
    )
    add("")
    add(figure("search_tree_Astar_GA.png", "GA-A* 在 4 跳问题上的搜索树：只扩展目标路径"))
    add("")
    add(figure("search_tree_BFS.png", "同一问题上的 BFS 片段：大量同层节点被扩展"))
    add("")
    add(
        "图中绿色为最终返回路径，蓝色为已扩展节点。A* 的 h 把正确锚点分支排到队首，"
        "因此只扩展路径上的 5 个节点；BFS 需要逐层扫描，图中只能截取前 30 个节点作为示意。"
    )
    add("")
    add("---")
    add("")
    add("## 4. 启发函数与遗传算法优化")
    add("")
    add("### 4.1 特征设计")
    add("")
    add(
        "h(n) = Σ w_i φ_i(n)，7 个特征为：到目标类型的类型距离、到下一个锚点的类型距离、"
        "锚点进度缺口、当前出度、已访问比例、是否正好到达下一个锚点、当前是否已是目标类型。"
        "类型距离由关系模式图上的 BFS 计算，是对真实剩余跳数的松弛下界。"
    )
    add("")
    add(md_table(["特征", "手工权重", "GA 权重"], weight_rows))
    add("")
    add("### 4.2 GA 设置")
    add("")
    add(
        "染色体为 7 维实数向量；种群 24，迭代 24 代；锦标赛选择（k=3）、均匀交叉、"
        "高斯变异（σ=0.22，概率 0.25）、精英保留 2 个。适应度在验证集上计算："
        "100×成功率 − 0.03×平均扩展节点 − 0.8×平均步数 − 5×冗余比例。"
        "成功率是主项，后三项用于在准确率饱和时压缩推理成本。"
    )
    add("")
    add(figure("ga_evolution.png", "GA 适应度与扩展节点随代数的变化"))
    add("")
    add("### 4.3 固定手工 h 与 GA h 的对比")
    add("")
    add(md_table(["Split", "手工 h 准确率", "手工 h 扩展节点", "GA h 准确率", "GA h 扩展节点", "扩展下降"], split_rows))
    add("")
    add(
        f"GA 将平均扩展节点从手工 h 的 {f1(data['manual_vs_ga']['test']['manual']['avg_expanded'])} "
        f"降到 {f1(data['manual_vs_ga']['test']['ga']['avg_expanded'])}（约 "
        f"{f1(data['manual_vs_ga']['test']['manual']['avg_expanded'] / max(1e-9, data['manual_vs_ga']['test']['ga']['avg_expanded']))} 倍），"
        "准确率保持 100%。最优权重明显提高了 progress_gap 的权重（0.90 → 2.67），"
        "同时降低了类型距离和出度权重：学到的策略是“优先沿有序锚点前进，少管类型距离和分支大小”。"
        "这在当前模板化问题上非常有效，也提示了过拟合风险。"
    )
    add("")
    add("### 4.4 过拟合与稳定性")
    add("")
    add(md_table(["随机种子", "测试集平均扩展", "测试集准确率", "最终权重"], stability_rows))
    add("")
    add(
        "三次独立 GA 的测试准确率都保持 100%，但平均扩展在 4.06–6.65 之间波动，权重差异很大。"
        "这说明适应度曲面在“准确率饱和”区域比较平坦，多个权重向量都能取得相近的训练/验证表现，"
        "搜索成本成为主要区分信号。风险在于：验证集只有 17 题，且问题模板高度规律，"
        "GA 可能学到“模板捷径”而非可迁移的启发知识。"
        "更稳健的做法是：在训练集上优化、验证集早停/选择、测试集只评估一次；"
        "加入权重正则、多种子集成、跨图谱/跨模板验证，并报告置信区间。"
    )
    add("")
    add("---")
    add("")
    add("## 5. LLM 作为搜索辅助")
    add("")
    add("### 5.1 接口与约束")
    add("")
    add(
        "LLM 只承担三件事：动作合法性校验（allowed/confidence）、部分路径 reward（0–1）、"
        "已找到路径的自然语言解释。提示词明确要求“不得输出答案实体或思维链”，"
        "解析器只读取 allowed/confidence/score/explanation 字段；最终答案始终来自搜索目标节点。"
        "实现上提供 MockLLMAdvisor（离线、确定性、可注入噪声）与 OpenAI 兼容适配器；"
        "主实验固定使用模拟器，真实接口需单独接入和验证。"
    )
    add("")
    add(figure("hybrid_architecture.png", "规则专家系统 + 学习评估器 + 启发搜索的混合架构"))
    add("")
    add("### 5.2 对搜索的影响")
    add("")
    add(
        f"A*-GA+LLM 与 A*-GA 的测试准确率同为 100%，扩展节点同为 "
        f"{f1(main['summary']['A*_GA+LLM']['avg_expanded'])}；LLM 主要是在已经很强的 h 上重复排序，"
        "没有带来额外收益，却增加了 675 次调用和 172 次否决。"
        f"相比之下，MCTS+LLM 把准确率从 {pct(main['summary']['MCTS']['accuracy'])} 提升到 "
        f"{pct(main['summary']['MCTS+LLM']['accuracy'])}，平均扩展从 "
        f"{f1(main['summary']['MCTS']['avg_expanded'])} 降到 "
        f"{f1(main['summary']['MCTS+LLM']['avg_expanded'])}："
        "在奖励稀疏、随机 rollout 容易迷失的 MCTS 中，LLM 的路径打分更有价值。"
    )
    add("")
    add("### 5.3 幻觉压力测试")
    add("")
    add(md_table(["LLM 噪声", "准确率", "平均扩展", "平均步数", "被剪枝动作", "LLM 调用"], noise_rows))
    add("")
    add(figure("llm_noise.png", "LLM 动作校验/路径 reward 噪声对准确率与搜索成本的影响"))
    add("")
    add(
        "噪声会同时造成两类错误：假阴性把合法动作否决，直接切断通往目标的唯一路径；"
        "假阳性把无关动作放进来，增加扩展节点并稀释 rollout 奖励。"
        "噪声 20% 时准确率已降到 70.6%，噪声 50% 时只剩 23.5%。"
        "因此 LLM 适合做“有置信度的软先验”，不适合做“硬否决器”；"
        "必须保留 schema/规则兜底、弃权机制、投票一致性和搜索验证。"
    )
    add("")
    add("---")
    add("")
    add("## 6. 机器学习路径评估器与专家系统")
    add("")
    add("### 6.1 路径价值分类器")
    add("")
    add(
        "在训练集上做状态空间 BFS，收集“能到达目标的后代”状态为正样本、其余为负样本，"
        "共得到 8292 个状态（1165 正 / 7127 负）。用 7 维状态特征训练逻辑回归（标准化、L2、类别加权），"
        "在验证集上评估。"
    )
    add("")
    add(md_table(["项目", "数值 1", "数值 2", "数值 3"], classifier_rows))
    add("")
    add(
        "AUC 0.897 说明特征对“该状态是否还有希望”有较强区分力；但 precision 只有 0.457，"
        "即不少被判定为高价值的状态最终并未通向目标。搜索中把 (1−p) 以 0.8 的权重加到 h 上，"
        "A*-GA+ML 的平均扩展从 4.06 升到 5.24，准确率仍为 100%。"
        "在这个已经很容易的测试集上，学习评估器没有带来收益，反而增加了成本；"
        "它的价值应在更难、更嘈杂或手工 h 失效的图谱上验证。"
    )
    add("")
    add("### 6.2 专家规则")
    add("")
    add(md_table(["规则", "含义", "处理", "A*-GA+rules", "Hybrid"], rule_rows))
    add("")
    add(
        "规则层在 A*-GA+rules 上共剪掉 287 个动作，准确率保持 100%，说明硬约束没有误伤正确路径；"
        "Hybrid 进一步保留 LLM 否决，剪枝 306 个动作，准确率仍为 100%。"
        "规则是“可审计的安全带”：循环、超深、类型不可达、锚点不可达、药物禁忌都能在扩展前被拦截。"
        "但规则过强也会造成 OOD 漏解，因此本实现把“软风险”只作为惩罚，不直接删除分支。"
    )
    add("")
    add("---")
    add("")
    add("## 7. 对比实验与分析")
    add("")
    add("### 7.1 主结果")
    add("")
    add(md_table(["方法", "准确率", "平均扩展", "平均步数", "冗余比例", "循环率", "平均耗时/ms", "LLM 调用", "剪枝"], method_rows))
    add("")
    add(figure("method_comparison.png", "各搜索内核在测试集上的准确率与平均扩展节点"))
    add("")
    add(
        "无预算限制时，除 MCTS 外所有方法都达到 100% 准确率，说明该基准的答案可达性较好；"
        "真正拉开差距的是搜索成本。BFS 平均扩展 116.6 个节点，手工 A* 23.2，GA-A* 4.1，"
        "后者几乎只扩展目标路径。A*-GA+LLM、A*-GA+rules、Hybrid 都没有进一步降低扩展，"
        "说明在 h 已经接近完美排序时，额外模块的边际收益很小。"
    )
    add("")
    add("### 7.2 等预算压力测试")
    add("")
    add(md_table(["方法（预算 60）", "准确率", "平均扩展", "平均步数"], budget_rows))
    add("")
    add(figure("budget_comparison.png", "相同 60 节点扩展预算下的准确率对比"))
    add("")
    add(
        "等预算设置更接近真实部署：BFS 在 3/4 跳问题上经常在找到目标前耗尽预算，"
        "准确率只有 29.4%；手工 A* 为 94.1%，GA-A* 仍为 100%。"
        "这直接回答了“启发式搜索为什么比盲目搜索高效”：BFS 必须扩展所有浅层节点，"
        "而 A* 的 h 把目标类型/锚点方向的分支排在前面，等价于在有限预算内优先探索最有希望的子空间。"
    )
    add("")
    add(md_table(["方法", "2 跳", "3 跳", "4 跳"], hop_rows))
    add("")
    add(
        "按跳数看，BFS 的失败集中在 3/4 跳；手工 A* 只在 4 跳上出现 1 个预算失败；"
        "GA-A* 在三个跳数上都是 100%。随着深度增加，启发式带来的收益放大。"
    )
    add("")
    add("### 7.3 MCTS 与 LLM 引导")
    add("")
    add(
        f"纯 MCTS 为 {pct(main['summary']['MCTS']['accuracy'])} / {f1(main['summary']['MCTS']['avg_expanded'])} 节点，"
        f"MCTS+LLM 为 {pct(main['summary']['MCTS+LLM']['accuracy'])} / {f1(main['summary']['MCTS+LLM']['avg_expanded'])} 节点。"
        "MCTS 的优势是无需可微模型、能在树结构中平衡探索与利用；缺点是奖励稀疏时方差大，"
        "且本实现的扩展计数包含 rollout，成本高于 A*。LLM 的路径 reward 相当于给 MCTS 增加了稠密信号，"
        "因此提升明显；但 11193 次 LLM 调用也说明它不适合作为默认配置。"
    )
    add("")
    add("### 7.4 冗余路径")
    add("")
    add(
        "本报告把“扩展了但不在最终返回路径上”的节点比例定义为冗余路径占比。"
        "BFS 为 94.9%，手工 A* 为 75.9%，GA-A* 为 0%，"
        "与扩展节点数的趋势一致。MCTS 的冗余值接近 0 是口径问题：它的 expanded 包含 rollout，"
        "而冗余只按树路径统计，不能与 BFS/A* 直接比较。"
    )
    add("")
    add("---")
    add("")
    add("## 8. 失败案例分析")
    add("")
    add("### 8.1 案例清单")
    add("")
    if fail_lines:
        add("\n".join(fail_lines))
    else:
        add("无失败案例。")
    add("")
    add("### 8.2 典型失败一：MCTS 的稀疏奖励")
    add("")
    add(
        "P3_PE_respiratory_failure 要求从肺栓塞出发，经过呼吸衰竭，找到治疗药物的类别。"
        "纯 MCTS 在 380 次模拟、212 个扩展节点后仍未命中目标；它的 rollout 最多 4 步，"
        "随机/启发式模拟很容易停在药物节点而非药物类别节点，奖励非常稀疏。"
        "MCTS+LLM 引入路径 reward 后解决了该题，说明“给中间状态打分”比“只在终点给 1”更适合深链。"
    )
    add("")
    add("### 8.3 典型失败二：预算耗尽")
    add("")
    add(
        "BFS 在 60 节点预算下的失败几乎都是 3/4 跳问题：它先扩展完所有浅层节点，"
        "真正目标还在队列深处时预算已经用完。手工 A* 的 4 跳失败同理，只是把失败推迟到了更深的层。"
        "这不是“答案不存在”，而是“搜索策略在预算内没有把目标分支排到前面”。"
    )
    add("")
    add("### 8.4 典型失败三：LLM 幻觉误杀合法分支")
    add("")
    if nf:
        add(
            f"在 LLM 噪声 35% 的设置下，问题 {nf['qid']} 要求从过敏性鼻炎出发，"
            f"经过睡眠呼吸暂停，找到莫达非尼。搜索却走到 "
            f"{path_text(kg, nf['path'], nf['relations'])}，最终没有目标；"
            f"本应通过的睡眠呼吸暂停分支被 LLM 以 13 次 veto 误杀。"
            "这是“假阴性否决”的典型后果：动作合法性校验一旦把正确动作用高置信度判错，"
            "搜索没有任何补救机会。"
        )
    add("")
    add("### 8.5 正确路径的解释样例")
    add("")
    if expl:
        add(f"> {expl}")
    add("")
    add(
        "该解释由 LLM 在搜索完成后生成，只复述路径，不参与答案选择；"
        "即使解释文本有措辞偏差，答案仍由目标节点决定。"
    )
    add("")
    add("---")
    add("")
    add("## 9. 迁移到定理证明与规划任务")
    add("")
    add("### 9.1 定理证明")
    add("")
    add(
        "状态可映射为证明状态（已知前提、待证目标、局部上下文），动作为 tactic/lemma 应用，"
        "目标是证明项类型检查通过。启发式可用“子目标距离/可用引理匹配度”，"
        "LLM 负责前提选择与 tactic 提议，MCTS 负责多步战术搜索，专家规则负责类型/一致性检查。"
        "与图谱 QA 的关键差异是：证明动作必须可被 kernel 验证，LLM 幻觉不能直接进入答案；"
        "因此“LLM 只提议、kernel 只验证、搜索只选择”是必须坚持的分工。"
    )
    add("")
    add("### 9.2 规划任务")
    add("")
    add(
        "状态为世界状态或部分计划，动作为算子实例，目标为满足目标集合；"
        "h 可用松弛计划/landmark 距离，专家规则编码前置条件与资源约束，"
        "ML 评估器预测“从当前状态能否完成剩余目标”，LLM 负责把自然语言目标转成可验证的子目标/动作候选。"
        "MCTS/UCT 适合带随机性或大分支的规划；GA 可调 h 的权重，但必须在跨任务分布上验证，"
        "否则容易过拟合到少数模板。"
    )
    add("")
    add("### 9.3 迁移清单")
    add("")
    add("- 把实体类型系统换成证明/规划的状态schema；")
    add("- 把“有序锚点”换成子目标序列或 landmark；")
    add("- 把动作合法性换成 kernel/前置条件检查；")
    add("- 把路径 reward 换成证明检查通过/计划可执行性；")
    add("- 把答案抽取换成证明项/计划序列的构造与验证。")
    add("")
    add("---")
    add("")
    add("## 10. 复现与工程说明")
    add("")
    add("### 10.1 目录")
    add("")
    add("    kg-multihop-search/")
    add("      src/kg_data.py          图谱与三元组")
    add("      src/questions.py        90 题生成与切分")
    add("      src/search.py           State/Action/BFS/A*/MCTS")
    add("      src/heuristic.py        7 维启发式与专家规则")
    add("      src/ga.py               GA 调参")
    add("      src/llm.py              Mock/OpenAI 适配器")
    add("      src/classifier.py       逻辑回归路径价值分类器")
    add("      src/experiment.py       主实验")
    add("      src/visualize.py        图表与搜索树")
    add("      src/ga_stability.py     多种子稳定性")
    add("      src/case_studies.py     失败案例")
    add("      data/questions.json     问答集")
    add("      results/                实验 JSON")
    add("      figures/                PNG 图")
    add("      report/                 本报告")
    add("")
    add("### 10.2 运行")
    add("")
    add("    python -m src.experiment")
    add("    python -m src.ga_stability")
    add("    python -m src.case_studies")
    add("    python -m src.visualize")
    add("    python -m src.make_report")
    add("")
    add(
        "环境：Python 3.12；numpy、Pillow、python-docx。未依赖 matplotlib/sklearn，"
        "逻辑回归与图表均为本仓库实现，便于离线复现。"
    )
    add("")
    add("### 10.3 局限")
    add("")
    add(
        "（1）图谱为 199 实体/621 三元组的人工整理子集，规模远小于真实医学 KG；"
        "（2）测试集仅 17 题，准确率容易饱和，统计置信区间较宽；"
        "（3）默认使用 Mock LLM，真实 LLM 的效果/成本需用 API 重新测量；"
        "（4）MCTS 的扩展计数包含 rollout，与 BFS/A* 不完全同口径；"
        "（5）未做跨图谱/跨模板迁移实验，GA 权重的泛化性仍需验证。"
    )
    add("")
    add("---")
    add("")
    add("## 附录 A：问答样例的完整路径")
    add("")
    sample = data.get("tree_samples", [])
    if sample:
        s = sample[0]
        add(f"**问题**：{s['question']}")
        add("")
        add(f"**标准答案**：{', '.join(kg.label(a) for a in s['gold_answers'])}")
        add("")
        for m in ("BFS", "A*_GA", "MCTS"):
            v = s["methods"].get(m)
            if v:
                add(f"- {m}：{path_text(kg, v['path'], v['relations'])}（扩展 {v['expanded']}）")
    add("")
    add("## 附录 B：GA 末代指标")
    add("")
    add(
        f"末代 best fitness = {f3(best_gen['best_fitness'])}，"
        f"val success = {pct(best_gen['val_success'])}，val expanded = {f2(best_gen['val_expanded'])}，"
        f"val steps = {f2(best_gen['val_steps'])}。"
    )
    add("")
    add("## 附录 C：关键结论")
    add("")
    add(
        "1. 结构化启发式是本任务的主要效率来源：60 节点预算下 BFS 29.4% vs GA-A* 100%。\n"
        "2. GA 能显著压缩扩展（手工 23.2 → GA 4.1），但准确率已饱和，收益主要体现在成本；"
        "小验证集与模板规律带来过拟合/种子敏感风险。\n"
        "3. LLM 在 MCTS 的稀疏奖励场景中有明显价值，但在强 A* 上边际收益低；"
        "幻觉会通过假阴性否决直接破坏搜索，必须用规则、置信度和搜索验证兜底。\n"
        "4. 规则+学习+搜索的混合架构可行，但各模块的收益依赖基准难度；"
        "在更容易的数据上，额外模块可能只增加成本。"
    )
    add("")
    return "\n".join(parts)


def inline_html(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    return text


def markdown_to_html(md: str) -> str:
    lines = md.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = line[level:].strip()
            out.append(f"<h{level}>{inline_html(text)}</h{level}>")
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            parsed = []
            for row in rows:
                cells = [c.strip() for c in row.strip().strip("|").split("|")]
                if all(set(c) <= set("-: ") for c in cells):
                    continue
                parsed.append(cells)
            if parsed:
                out.append("<table>")
                out.append("<thead><tr>" + "".join(f"<th>{inline_html(c)}</th>" for c in parsed[0]) + "</tr></thead><tbody>")
                for row in parsed[1:]:
                    out.append("<tr>" + "".join(f"<td>{inline_html(c)}</td>" for c in row) + "</tr>")
                out.append("</tbody></table>")
            continue
        m = re.match(r"!\[(.*?)\]\((.*?)\)", line.strip())
        if m:
            caption = m.group(1)
            src = m.group(2)
            out.append(f'<figure><img src="{html.escape(src)}" alt="{html.escape(caption)}"><figcaption>{inline_html(caption)}</figcaption></figure>')
            i += 1
            continue
        if line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:].strip())
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline_html(x)}</li>" for x in items) + "</ul>")
            continue
        if line.startswith("    "):
            code = []
            while i < len(lines) and (lines[i].startswith("    ") or not lines[i].strip()):
                code.append(lines[i][4:] if lines[i].startswith("    ") else "")
                i += 1
            out.append("<pre><code>" + html.escape("\n".join(code).rstrip()) + "</code></pre>")
            continue
        # paragraph: collect until blank / special
        para = [line.strip()]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "- ", "    ")):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + inline_html(" ".join(para)) + "</p>")
    body = "\n".join(out)
    css = """
    body { font-family: 'Microsoft YaHei', 'Noto Sans SC', Arial, sans-serif; max-width: 1120px; margin: 32px auto; padding: 0 24px; color: #1f2937; line-height: 1.75; background: #fbfbfd; }
    h1 { font-size: 30px; border-bottom: 3px solid #2563eb; padding-bottom: 12px; }
    h2 { font-size: 23px; margin-top: 36px; border-left: 6px solid #2563eb; padding-left: 10px; }
    h3 { font-size: 18px; margin-top: 26px; color: #1d4ed8; }
    table { border-collapse: collapse; width: 100%; margin: 14px 0 22px; font-size: 13px; background: white; }
    th, td { border: 1px solid #d1d5db; padding: 7px 9px; text-align: left; vertical-align: top; }
    th { background: #eff6ff; color: #1e3a8a; }
    tr:nth-child(even) td { background: #f9fafb; }
    figure { margin: 18px 0 24px; text-align: center; }
    figure img { max-width: 100%; border: 1px solid #e5e7eb; border-radius: 8px; background: white; }
    figcaption { font-size: 13px; color: #6b7280; margin-top: 6px; }
    blockquote { border-left: 4px solid #93c5fd; margin: 12px 0; padding: 6px 14px; background: #eff6ff; color: #1e3a8a; }
    pre { background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 8px; overflow-x: auto; }
    code { font-family: Consolas, monospace; }
    hr { border: none; border-top: 1px solid #e5e7eb; margin: 28px 0; }
    strong { color: #111827; }
    """
    return f"<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>KG multi-hop search report</title><style>{css}</style></head><body>{body}</body></html>"


def add_text_runs(paragraph, text: str) -> None:
    parts = text.split("**")
    for idx, part in enumerate(parts):
        if not part:
            continue
        run = paragraph.add_run(part)
        run.bold = (idx % 2 == 1)


def markdown_to_docx(md: str, path: Path) -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    style = doc.styles["Normal"]
    style.font.name = "Microsoft YaHei"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    for level in range(1, 4):
        hs = doc.styles[f"Heading {level}"]
        hs.font.name = "Microsoft YaHei"
        hs.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        hs.font.color.rgb = RGBColor(0x1F, 0x3A, 0x8A)

    lines = md.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = line[level:].strip()
            if level == 1:
                p = doc.add_heading(level=0)
                add_text_runs(p, text)
            else:
                p = doc.add_heading(level=min(3, level))
                add_text_runs(p, text)
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            parsed = []
            for row in rows:
                cells = [c.strip() for c in row.strip().strip("|").split("|")]
                if all(set(c) <= set("-: ") for c in cells):
                    continue
                parsed.append(cells)
            if parsed:
                table = doc.add_table(rows=len(parsed), cols=len(parsed[0]))
                table.style = "Light Grid Accent 1"
                for r, row in enumerate(parsed):
                    for c, val in enumerate(row[: len(parsed[0])]):
                        cell = table.cell(r, c)
                        cell.text = ""
                        add_text_runs(cell.paragraphs[0], val)
                        for run in cell.paragraphs[0].runs:
                            run.font.size = Pt(8.5)
            doc.add_paragraph()
            continue
        m = re.match(r"!\[(.*?)\]\((.*?)\)", line.strip())
        if m:
            caption = m.group(1)
            src = (REPORT / m.group(2)).resolve()
            if src.exists():
                doc.add_picture(str(src), width=Inches(6.3))
                cap = doc.add_paragraph(caption)
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in cap.runs:
                    run.italic = True
                    run.font.size = Pt(8.5)
                doc.add_paragraph()
            i += 1
            continue
        if line.startswith("- "):
            while i < len(lines) and lines[i].startswith("- "):
                p = doc.add_paragraph(style="List Bullet")
                add_text_runs(p, lines[i][2:].strip())
                i += 1
            continue
        if line.startswith("    "):
            code_lines = []
            while i < len(lines) and (lines[i].startswith("    ") or not lines[i].strip()):
                code_lines.append(lines[i][4:] if lines[i].startswith("    ") else "")
                i += 1
            p = doc.add_paragraph()
            run = p.add_run("\n".join(code_lines).rstrip())
            run.font.name = "Consolas"
            run.font.size = Pt(8)
            continue
        p = doc.add_paragraph()
        add_text_runs(p, line.strip())
        i += 1

    doc.save(path)


def main() -> None:
    md = build_markdown()
    md_path = REPORT / "report.md"
    md_path.write_text(md, encoding="utf-8")
    (REPORT / "report.html").write_text(markdown_to_html(md), encoding="utf-8")
    markdown_to_docx(md, REPORT / "report.docx")
    print("wrote", md_path, "html", "docx")


if __name__ == "__main__":
    main()
