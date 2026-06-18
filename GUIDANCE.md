# Guidance

## 1. 项目用途

该项目用于演示一条完整的 AIoT 射频感知链路：

1. 上传 `.bin` 射频 IQ 数据；
2. 进行多通道 DSP 解调；
3. 提取频谱图、音频、通道状态和语义 Token；
4. 输出 JSON 结果；
5. 生成 LLM 报告或本地兜底报告。

项目当前最适合的使用方式是：

- 课程 Demo 展示；
- 合成数据评估；
- 消融实验复现；
- 课程报告与答辩材料准备。

## 2. 环境要求

推荐环境：

- Python `3.10`
- `pip` 或 `conda`
- macOS / Linux

说明：

- 当前代码依赖 `openai-whisper`，首次运行语音识别时会按需加载模型；
- 若只做 DSP、前端和本地兜底报告演示，即使 LLM 暂时不可用，系统仍可运行；
- 若要运行测试，需要安装 `pytest`。

## 3. 安装步骤

### 使用 `venv`

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 使用 `conda`

```bash
conda create -n aiot_proj3 python=3.10
conda activate aiot_proj3
pip install --upgrade pip
pip install -r requirements.txt
```

## 4. `.env` 配置

在项目根目录创建 `.env`：

```env
LLM_API_KEY=你的API密钥
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus
```

如果没有可用 API key：

- 前端仍可运行；
- DSP、Token、JSON 仍可展示；
- 最终报告会自动回退为本地兜底报告。

## 5. 启动方式

### 启动前端

```bash
streamlit run app.py
```

默认访问：

```text
http://localhost:8501
```

### 运行主评估脚本

```bash
python scripts/evaluate_synthetic.py
```

输出：

- `results/evaluation_metrics.md`
- `results/evaluation_metrics.json`

### 运行消融实验

```bash
python scripts/run_ablation_experiments.py
```

输出：

- `results/ablation_experiments.md`
- `results/ablation_experiments.json`

### 生成标准合成数据集

```bash
python scripts/generate_s1_s10.py
```

如需同时做频谱验证：

```bash
python scripts/generate_s1_s10.py --validate
```

## 6. Demo 建议流程

建议优先演示以下样本：

- `data/synthetic/S1_all_noise_snr20.bin`
- `data/synthetic/S4_ch2_rising_snr20.bin`
- `data/synthetic/S9_multi_event_snr20.bin`
- `data/synthetic/S10_weak_noise_snr5.bin`

建议展示内容：

1. 频谱图；
2. `success / no_signal / no_data` 状态；
3. Token；
4. 原始 JSON；
5. LLM 报告或本地兜底报告。

## 7. 项目结构说明

关键目录如下：

```text
agent/         LLM / 报告生成逻辑
configs/       配置项
tools/dsp/     DSP 解调
tools/semantic_encoder/ 语义编码
tools/simulation/ 合成数据生成与验证
scripts/       评估与数据集脚本
docs/          图示、PR 文档、评估报告
results/       评估结果与图像输出
```

## 8. 常见问题

### 8.1 LLM 不可用

可能原因：

- API key 无效；
- 额度不足；
- 网络访问失败；
- 模型名不正确。

处理方式：

- 检查 `.env`；
- 重新确认 `LLM_BASE_URL` 和 `LLM_MODEL`；
- 先使用本地兜底报告完成演示。

### 8.2 Whisper 识别不可用

可能原因：

- `openai-whisper` 未正确安装；
- 首次加载模型失败；
- 运行环境缺少必要依赖。

处理方式：

- 重新执行 `pip install -r requirements.txt`；
- 单独测试 `python -c "import whisper"`；
- 即使 Whisper 不可用，DSP 主流程仍可继续运行。

### 8.3 频谱图不显示

优先检查：

- 上传文件是否为有效 `.bin`；
- 文件大小是否异常；
- `temp_uploads/` 和 `results/` 是否可写。

### 8.4 测试运行

```bash
pytest tests/test_generator.py
```

## 9. 推荐交付物

如果用于课程提交，建议至少保留以下内容：

- `app.py`
- `agent/`
- `configs/`
- `tools/`
- `scripts/`
- `docs/E1_E2_评估报告.md`
- `docs/PR说明.md`
- `docs/system_block_diagram.svg`
- `docs/synthetic_link_diagram.svg`

不建议把以下内容直接提交到代码仓库：

- `.env`
- `.venv`
- 大体积临时输出
- 本地缓存文件
