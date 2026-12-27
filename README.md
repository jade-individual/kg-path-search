# KG Multi-hop Hybrid Search

仓库 <https://github.com/jade-individual/kg-path-search>（公开）。

在根目录安装依赖后运行 `python -m src.demo`，打开 <http://127.0.0.1:8765/>，选择样例并点击“运行三种搜索”。程序使用已有 GA 权重，以种子 99 执行 BFS、GA-A* 和 MCTS。按 Ctrl+C 退出。直接打开 demo.html 可离线浏览。重新完成五步实验后执行 `python -m src.build_demo` 更新页面。所有 LLM 结果均为离线模拟。

面向知识图谱多跳推理的混合路径搜索框架：BFS / 加权 A* / MCTS、7 维启发式 + 遗传算法、离线模拟的 LLM 顾问、路径价值校准与专家规则的可复现课程项目。


- 离线演示页：[`demo.html`](demo.html)（浏览器直接打开；三组预计算搜索样例）
- 机器可读汇总：[`results/summary.json`](results/summary.json)；完整逐题数据：[`results/experiment.json`](results/experiment.json)

## 研究问题

在有限扩展预算下，如何把符号搜索的可靠性与数据驱动先验的效率结合，使知识图谱多跳推理既能减少无效扩展，又不让大模型幻觉改写可由图谱核验的答案？

答案始终来自搜索命中的目标节点；LLM 只提供动作合法性、路径奖励和解释；图路径是最终证据。

## 数据与任务

- 呼吸系统疾病教学知识图谱：199 个实体、621 条三元组、23 种关系（12 疾病、27 症状、22 并发症、52 药物、36 药物类别、6 基因、20 危险因素、19 检查）。
- 90 条 2—4 跳结构化问题：P2 24、P3 24、P4a 12、P4b 12、P4c 12、P3gene 6；按模式分层划分 train/val/test = 56/17/17。
- 查询定义为 `(start, target_type, must_visit, max_hops)`；这是路径搜索方法研究，不宣称端到端自然语言理解。

## 方法

1. 统一状态空间里的 BFS、加权 A* 与 UCT-MCTS。
2. 7 维启发式：类型距离、锚点距离、锚点进度缺口、出度、访问比例、命中下一锚点、到达目标类型；遗传算法（24×24，seed=42）以验证集准确率和成本为适应度优化权重。
3. 离线模拟的 LLM 顾问：只返回 allowed/confidence/score/reason；最终答案不来自 LLM。主实验使用确定性的 schema-aware `MockLLMAdvisor`，通过噪声率 0–50% 模拟语义建议失真。
4. 小样本路径价值逻辑回归（训练集 8292 个状态、验证集 2765 个状态）与保守专家规则（循环/深度/可达性/禁忌）。

## 主要结果（17 条测试问题）

| 方法 | 准确率 | 平均扩展节点 | 说明 |
|---|---:|---:|---|
| BFS | 100.0% | 116.6 | 完备但昂贵 |
| A*_manual | 100.0% | 23.2 | 手工 7 维权重 |
| A*_GA | 100.0% | 4.1 | 验证集选权重 |
| MCTS | 94.1% | 214.2 | 稀疏奖励，1 题失败 |
| MCTS+LLM | 100.0% | 136.8 | 11,193 次模拟评分，代价高 |

- 60 节点等预算：BFS 29.4%，A*_manual 94.1%，A*_GA 100.0%。
- 语义噪声 0→50%：`A*_GA+LLM` 准确率 100%→23.5%，平均扩展 4.1→35.8。
- 路径价值分类器：AUC 0.897、准确率 0.803、精确率 0.457、召回率 0.910；接入 A* 后扩展反升至 5.2。
- 规则层在 `A*_GA+rules` 中剪掉 287 个动作，准确率保持 100%。
- 多种子稳定性：3 个 seeds 的 test 准确率均 100%，平均扩展 4.06–6.65（12×12 小配置）。

> 这些是 17 题上的说明性结果；17/17 的 Wilson 95% 区间为 [81.6%,100%]。问题由模板生成，LLM 为离线 Mock，不能外推为真实大模型性能或临床用途。对比式检索增强未实现，仅列为后续工作。

## 快速开始

```bash
cd kg-multihop-search
python -m src.experiment       # 主结果、等预算、噪声、分类器（约 7 s）
python -m src.ga_stability      # 3 个 seed 稳定性
python -m src.case_studies      # 噪声失败与解释样例
python -m src.visualize         # 生成 figures/*.png
python -m src.make_report       # 生成 report/report.md/.html/.docx
```

环境：Python 3.12；依赖见 `requirements.txt`：numpy>=1.24、Pillow>=9.0、python-docx>=0.8.11。无需 GPU、网络或付费 API。5 条命令在本机实测约 14–19 秒。

可选 OpenAI 兼容适配器：设置 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL` 后可使用 `OpenAIAdvisor`；**论文中的数值均来自离线 Mock，不来自真实 API 调用**。

## 目录

```text
src/kg_data.py       实体、关系与三元组（教学型呼吸系统疾病子图）
src/questions.py     问题生成、分层切分与标准答案集合
src/search.py        State/Action、BFS、加权 A*、MCTS/UCT
src/heuristic.py     7 维启发式与专家规则
src/ga.py            遗传算法优化启发式权重
src/llm.py           LLM 顾问接口、Mock 与 OpenAI 适配器
src/classifier.py    小样本路径价值逻辑回归
src/experiment.py    主实验编排
src/ga_stability.py  多种子稳定性
src/case_studies.py  典型失败案例
src/visualize.py     图与搜索树可视化
src/make_report.py   旧版实验报告生成（Markdown/HTML/DOCX）
data/questions.json  90 个问题及其划分
results/             重跑后的 JSON 结果（含逐题行）
figures/             多方法比较、预算、噪声、架构、搜索树
demo.html            离线样例和本机搜索界面
```

## 复现与一致性

2026-12-23 在本机重新运行 5 条命令全部 exit=0；与 2026-11-17 基线对比，忽略 `avg_ms`/`elapsed_sec`/`elapsed_ms` 计时字段后，`summary.json`、`ga_result.json`、`ga_stability.json`、`case_studies.json` 完全一致。

## 学术边界

- 图谱为教学/研究用人工整理子集，不是真实患者数据，也不是临床知识库；不可用于诊断或治疗建议。
- 默认 LLM 为 `MockLLMAdvisor`，不是实际大模型。其噪声参数用于压力测试，不代表真实幻觉分布。
- 问题来自模板且求解器接收结构化查询，尚未验证自然语言到约束的转换，也未做跨图谱/跨模板迁移。

## 生成式 AI 使用声明

本项目的代码整理、实验分析、文字起草与排版使用了生成式 AI 辅助；数值由本地脚本从 `results/*.json` 计算与复核。
