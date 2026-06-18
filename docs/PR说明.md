# PR 说明：相对 `Grace-archer/AIOT_Proj3` 的功能补强与评估闭环完善

## 简介

本次改动基于原始仓库 `Grace-archer/AIOT_Proj3` 继续完善，重点不是重做原有架构，而是在保留“Streamlit + DSP + Semantic Encoder + LLM Agent”主链路的基础上，补齐课程项目真正需要交付的三部分能力：

1. 可稳定演示的前端 Demo；
2. 可在 LLM 不可用时继续工作的本地兜底能力；
3. 可复现、可量化的合成数据评估与消融实验闭环。

因此，这个版本相对于原版，更强调“可运行、可展示、可评估、可写报告”。

## 相对原项目的主要改进

### 1. 前端展示从“能跑”提升到“可演示”

原项目已经具备基本的上传与分析能力，但前端对多通道结果的展示还比较粗。

本次改动后，`app.py` 在展示层补充了更完整的 Demo 信息，包括：

- `success / no_signal / no_data` 三类状态统计；
- 各通道状态表；
- Token 单独展示区；
- 原始 JSON 展示区；
- LLM 成功 / fallback 状态提示；
- 频谱图与音频试听展示逻辑的健壮性处理。

这意味着系统不再只是“上传文件然后出一段报告”，而是可以把 DSP、Token、状态判定和最终报告完整展示出来，更适合课堂演示和录屏。

### 2. Agent 执行路径更稳，不再强依赖 LLM

原项目的 Agent 逻辑主要依赖 LLM 先做 tool-calling，再进入后续流程。这种方式在 API key 缺失、额度不足或接口异常时容易直接影响整条链路。

本次改动将流程改为“先本地完成 DSP 与语义编码，再决定如何生成报告”，具体增强包括：

- 新增本地兜底报告生成逻辑；
- 新增 `rule_only / agent / auto` 报告模式；
- 新增 `llm_status` 字段，显式标记 `success` 或 fallback 状态；
- 当 LLM 不可用时，系统仍能稳定输出 Markdown 报告，而不是中断。

这项改动的核心价值是：把“是否调用到 LLM”从系统生死依赖，降级为报告增强能力。对课程项目来说，这个改动非常关键。

### 3. DSP 处理更贴近合成数据链路

原项目的 DSP 框架已经存在，但对于课程后续补入的合成数据评估任务，还缺少几项关键适配。

本次改动主要补了以下几个点：

- 支持按正确的 SDR 基带中心频点进行通道解释，而不是直接按名义子载波解释；
- 新增通道 `presence detection`，避免空通道被强行解释成有效信号；
- 为无信号通道新增 `no_signal` 结构化结果与 Token；
- 输出每个通道的 `presence`、`features`、`interpretation` 等调试信息；
- 汇总 `status_counts` 供前端直接展示；
- 新增 `center_mode` 和 `presence_detection` 开关，直接支持后续消融实验；
- Whisper 改为按需加载，避免系统启动时因为 ASR 依赖问题卡死。

这些改动使当前版本不只是“能解调”，而是能在多通道合成数据条件下稳定区分“有信号 / 无信号 / 未接入”，与课程评估要求保持一致。

### 4. 语义趋势识别更稳

在 `tools/semantic_encoder/feature_extractor.py` 中，本次改动针对音频调制和缓慢漂移的边界情况做了修正：

- 优先识别高频周期性调制，避免将麦克风调制误判为慢漂移；
- 调整趋势斜率阈值，使不同频段下的趋势判定更稳。

这部分改动的直接效果是：合成样本中的 `modulated / rising / falling / stable` 趋势更容易与标签对齐，减少语义误判。

## 新增的功能模块

### 1. 新增合成数据生成模块

原项目没有完整的合成数据生成工具链。

本次新增：

- `tools/simulation/generator.py`
- `tools/simulation/validator.py`
- `tools/simulation/README.md`

该模块支持从“语义事件”反向生成 SDR `.bin` IQ 数据，并同步输出 ground truth `.json` 标签，用于后续评估和复现实验。

### 2. 新增标准数据集生成脚本

新增 `scripts/generate_s1_s10.py`，用于批量生成 S1-S10 标准合成数据集，覆盖：

- 全噪声；
- 单通道稳定；
- 音频调制；
- 光强上升 / 下降；
- 温度变化；
- 多通道事件；
- 弱信号场景。

这使项目从“手工找测试样本”升级为“有标准测试集可重复跑”。

### 3. 新增量化评估脚本

新增 `scripts/evaluate_synthetic.py`，可直接对 S1-S10 数据集输出以下指标：

- Presence F1
- No-signal FAR
- Trend Accuracy
- Token Accuracy
- Report Completeness
- Hallucination Rate

并自动生成：

- `results/evaluation_metrics.json`
- `results/evaluation_metrics.md`

这部分是原项目中缺失的“量化评估闭环”。

### 4. 新增消融实验脚本

新增 `scripts/run_ablation_experiments.py`，用于对比：

- `legacy` 频点 vs `auto` 频点；
- 无通道检测 vs 有通道检测；
- Rule-only 报告 vs Agent 报告。

并自动生成：

- `results/ablation_experiments.json`
- `results/ablation_experiments.md`

这使项目不仅能给出结果，还能说明“这些改进为什么有效”。

### 5. 新增图示与课程文档材料

新增或补充了以下交付材料：

- `docs/system_block_diagram.svg`
- `docs/synthetic_link_diagram.svg`
- `docs/系统框图与合成链路图.md`
- `docs/E1_E2_评估报告.md`

这些内容主要面向课程展示、答辩和最终文档整理，属于原项目之外的交付增强。

### 6. 新增测试与数据说明

新增：

- `tests/test_generator.py`
- `data/synthetic/README.md`

前者用于对合成数据生成逻辑做基本测试，后者用于说明数据集结构和使用方式，方便后续复现。

## 当前版本带来的实际效果

相较原版，本次改动带来的最直接变化有三点：

第一，项目更适合做课程 Demo。上传 `.bin` 后，前端可以完整展示频谱图、通道状态、Token、JSON 和报告，而不是只返回一个黑盒结果。

第二，项目更稳。即使 LLM 调用失败，系统仍然可以通过本地兜底报告完成展示，不会因为外部 API 状态影响主流程。

第三，项目更可验证。通过 S1-S10 数据集、指标脚本和消融实验脚本，当前版本已经具备可重复、可量化、可写入课程报告的评估能力。

## 验证情况

当前版本已完成以下验证：

- `streamlit run app.py` 可正常启动；
- 上传合成 `.bin` 后可显示频谱图；
- 可显示 `success / no_signal / no_data`；
- 可显示 Token 和 JSON；
- LLM 不可用时可显示本地兜底报告；
- 合成数据评估脚本已跑通；
- 消融实验脚本已跑通。

当前主指标结果为：

| 指标 | 数值 |
| --- | ---: |
| Presence F1 | 1.0000 |
| No-signal FAR | 0.0000 |
| Trend Accuracy | 1.0000 |
| Token Accuracy | 1.0000 |
| Report Completeness | 1.0000 |
| Hallucination Rate | 0.0000 |

## 总结

这次 PR 相对 `Grace-archer/AIOT_Proj3` 的核心价值，不在于推翻原设计，而在于把原有原型系统补强成一个真正可交付的课程项目版本。

如果概括成一句话，那么原项目更像“系统原型”，而当前版本已经进一步补齐了：

- Demo 展示能力；
- 本地兜底能力；
- 合成数据生成能力；
- 量化评估能力；
- 消融实验能力；
- 课程文档交付能力。

这也是本次 PR 的主要意义。
