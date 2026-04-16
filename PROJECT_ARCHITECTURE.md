# AIoT 射频多模态感知 Agent — 项目架构文档

> 基于**模拟反向散射通信**与**大语言模型推理**的近零功耗语义感知系统
> 上海交通大学课程设计项目

---

## 一、项目总览

本项目实现了一个从射频信号采集到 AI 语义推理的端到端系统：

```
┌─────────────────┐    反向散射    ┌──────────────┐    SDR接收    ┌──────────────────────┐
│  模拟感知前端     │  ──────────→  │  RF 无线信道   │  ────────→  │  软件接收 & DSP 解调   │
│  (VCO + R/L/C)  │   零功耗传输   │              │             │  (IQ → FM解调 → 音频)  │
└─────────────────┘               └──────────────┘             └──────────┬───────────┘
                                                                          │
                                                                          ▼
                                                               ┌──────────────────────┐
                                  ┌──────────────┐             │  AI 感知层            │
                                  │  Streamlit   │  ←────────  │  Whisper ASR          │
                                  │  交互界面     │             │  + LLM Agent 推理     │
                                  └──────────────┘             └──────────────────────┘
```

---

## 二、反向散射通信原理

### 2.1 基本原理

反向散射通信（Backscatter Communication）是一种利用入射电磁波的反射来传递信息的低功耗无线通信技术。其核心思想是：

1. **发射端（Reader）**产生一个连续波（Continuous Wave, CW）射频载波信号
2. **标签端（Tag）**通过改变自身天线的负载阻抗（匹配/失配），调控对入射波的反射系数
3. 反射波携带了负载阻抗变化的信息，被接收端（SDR）捕获

```
发射天线 ──CW──→ 标签天线 ──反射──→ 接收天线
                   ↑
              阻抗切换 (R/L/C 变化)
              由传感器物理量调制
```

### 2.2 数学模型

设发射信号为：

```
s_tx(t) = A · cos(2π · f_c · t)
```

标签天线的反射系数 Γ 由负载阻抗 Z_L 和天线阻抗 Z_A 决定：

```
Γ = (Z_L - Z_A*) / (Z_L + Z_A)
```

当传感器物理量（声波、光照、温度等）引起 VCO 频率变化，进而控制射频开关的通断速率时，反射系数 Γ(t) 在两个离散状态之间切换（Γ_ON ↔ Γ_OFF），切换速率 = VCO 瞬时频率。反射信号为：

```
s_rx(t) = A · Γ(t) · cos(2π · f_c · t + φ)
```

其中 Γ(t) 是一个以 VCO 频率周期性切换的二值函数，携带了传感器信息，φ 是传播时延引入的相位偏移。

### 2.3 本课题中的模拟反向散射（VCO + 射频开关方案）

本系统采用**纯模拟**反向散射方案，无需 MCU/DAC。核心架构如下：

```
传感器物理量 ──→ VCO (压控振荡器) ──→ 频率变化的方波信号
                                            │
                                            ▼
                                      ADG902 射频开关
                                      ┌───────────┐
                                 ┌───→│ CTRL 控制端│
                                 │    └─────┬─────┘
                                 │          │ 开关通断
                                 │          ▼
                           天线阻抗匹配网络  Γ(t) 变化
                                 │
                                 ▼
                           反射系数 Γ 随方波通断而跳变
                           跳变速率 = VCO 输出频率
```

**工作原理**：

1. **传感器 → VCO 映射**：传感器（麦克风、光敏电阻、热敏电阻等）的物理量变化引起 VCO 输入控制电压变化，VCO 输出频率随之变化
2. **VCO → 射频开关**：VCO 输出的**频率变化的方波信号**直接接入 ADG902 射频开关的控制端（CTRL）
3. **开关 → 反射系数**：射频开关的通断状态直接改变天线负载网络的阻抗匹配状态，从而改变反射系数 Γ
4. **FM 调制形成**：由于开关通断的速率（即 VCO 输出频率）随传感器物理量变化，反射系数 Γ(t) 的跳变速率也随之变化——这就等效于将传感器信息以**频率调制（FM）**的形式印到了反射波上

这种方案的优势：
- **零功耗**：传感器无源，VCO 由收集的能量供电（或电池微功耗）
- **纯模拟**：无需 ADC/DAC/处理器，VCO + 开关即可实现调制
- **多路复用**：不同传感器使用不同 VCO 中心频率，实现频分多址（FDMA）
- **解调简单**：接收端只需 FM 鉴频即可恢复传感器信息

#### 2.3.1 为什么 FM 解调能恢复信号？

射频开关只有两个离散状态（通/断），但**通断切换的频率**由 VCO 输出频率决定：

```
开关状态：  ON──OFF──ON──OFF──ON──OFF──ON──OFF──...
            ↑      ↑      ↑      ↑      ↑
            切换速率 = VCO 频率 = f_0 + K_vco · V_sensor
```

当传感器物理量变化时，VCO 频率变化，开关通断的速率也跟着变化。接收端观察到的反射信号包络会呈现周期性的通断模式，**这个模式的频率就是 VCO 的瞬时频率**。

因此，接收端对反射信号进行 FM 鉴频（提取瞬时频率），即可恢复出 VCO 的频率变化轨迹，进而反推出传感器的物理量变化。

### 2.4 调制方式：VCO 频率映射 + FM 调制

#### 2.4.1 VCO 频率映射

VCO（Voltage-Controlled Oscillator，压控振荡器）是本系统的核心调制器件：

```
传感器物理量变化 ──→ 电阻/电容变化 ──→ VCO 输入电压变化 ──→ 输出频率偏移
   (ΔR, ΔC)              (ΔV_ctrl)            (Δf_out)
                          │
                          ▼
                  VCO 输出方波 (频率 f_out)
                          │
                          ▼
                  ADG902 射频开关 CTRL 端
                          │
                          ▼
              开关通断速率 = f_out → Γ(t) 变化速率
```

VCO 的输出频率与输入电压的关系：

```
f_out = f_0 + K_vco · V_ctrl
```

其中：
- f_0：VCO 中心频率（无信号时的振荡频率，对应各传感器的子载波中心）
- K_vco：VCO 灵敏度（Hz/V）
- V_ctrl：由传感器分压网络产生的控制电压

**关键点**：VCO 输出的方波信号直接驱动 ADG902 射频开关的控制端。开关只有通/断两个状态，但**通断切换的速率**等于 VCO 的瞬时频率。因此传感器物理量的变化被编码为开关通断速率的变化，即反射系数 Γ(t) 的调制频率变化。

#### 2.4.2 FM 调制

在本系统中，FM 调制是通过「VCO 频率 → 开关通断速率 → 反射系数周期性切换」这一链路自然形成的：

```
传感器信号 m(t) ──→ VCO 频率 f(t) = f_0 + K_vco·m(t)
                         │
                         ▼
                  方波频率 = f(t)
                         │
                         ▼
              ADG902 开关通断速率 = f(t)
                         │
                         ▼
            反射系数 Γ(t) 以 f(t) 的速率在
            Γ_ON 和 Γ_OFF 之间切换
                         │
                         ▼
          反射信号包络的周期性变化频率 = f(t)
          = 以传感器信号 m(t) 为调制量的 FM 信号
```

反射信号可以表示为：

```
s_rx(t) = A · Γ_sq(t, f(t)) · cos(2π · f_c · t + φ)
```

其中 Γ_sq(t, f(t)) 是一个以频率 f(t) 周期性切换的二值方波函数。该方波包含基频 f(t) 及其谐波分量，接收端通过低通滤波提取基频成分后，即可通过 FM 鉴频恢复 f(t)，从而得到 m(t)。

FM 调制的特点：
- 幅度恒定（开关只有通/断两态），抗幅度干扰能力强
- 频率偏移量与调制信号幅度成正比
- 在反向散射场景中，频率变化比幅度变化更可靠（幅度受距离/多径影响大）

### 2.5 信号解调原理

接收端（SDR）对反向散射信号进行解调，恢复传感器信息：

```
IQ 原始数据 → 数字下变频(DDC) → 低通滤波 → FM 鉴频 → 频率序列 → 语义编码
```

1. **数字下变频（DDC）**：将目标子载波混频到基带（0 Hz）
   ```
   s_baseband(t) = s_rx(t) · exp(-j·2π·f_sub·t)
   ```
2. **低通滤波**：提取信道带宽内的信号，抑制相邻信道干扰
3. **FM 鉴频**：通过相邻采样点的相位差提取瞬时频率
   ```
   dphi[t] = angle(x[t] · conj(x[t+1]))
   f_inst[t] = dphi[t] · fs / (2π)
   ```
4. **语义编码**：将频率序列翻译为结构化语义 Token

---

## 三、目录结构

```
My_aiot_proj/
├── app.py                          # Streamlit Web 入口
├── .env                            # API Key / 模型地址等环境变量
├── .gitignore                      # Git 忽略规则
├── requirements.txt                # Python 依赖
│
├── agent/                          # LLM Agent 模块
│   ├── core.py                     # Agent 核心逻辑 (Tool Calling + 两轮对话)
│   └── prompts/
│       └── system.txt              # System Prompt (推理逻辑 + 物理常识)
│
├── configs/
│   └── settings.py                 # 集中配置 (LLM / DSP 参数 / 通道定义 / 路径)
│
├── data/                           # 测试数据目录
│   └── *.bin                       # RF 信号原始 IQ 数据文件
│
├── temp_uploads/                   # 用户上传文件的临时存储
│   └── *.bin / *_spec.png / *_ch1_audio.wav 等
│
├── docs/                           # 设计文档与参考资料
│   ├── 语义编码器设计文档.md         # 语义编码器模块的详细设计文档
│   └── ref_pictures/               # 参考图片（演示幻灯片）
│
├── tools/                          # 工具模块
│   ├── registry.py                 # 工具注册表 (Tool schema 管理)
│   │
│   ├── dsp/                        # DSP 信号处理模块
│   │   └── rf_demod.py             # RF 解调 (IQ读取 → DDC → LPF → FM鉴频 → 语义编码 → Whisper ASR)
│   │
│   ├── rag/                        # RAG 知识库 (预留扩展)
│   │
│   └── semantic_encoder/           # 语义编码器模块
│       ├── semantic_encoder.py     # 统一入口: SemanticEncoder 类
│       ├── feature_extractor.py    # 特征提取: 趋势/方差/周期性/异常检测
│       ├── sensor_registry.py      # 传感器特性注册表 (标定数据 + 物理解释规则)
│       ├── physical_mapper.py      # 物理解释: 频率特征 → 物理量变化
│       ├── semantic_translator.py  # 语义翻译: 特征 + 物理解释 → 结构化 Token
│       └── channel_fuser.py        # 多通道融合: 跨通道关联分析与联合报告
```

---

## 四、各模块职责说明

### 4.1 `app.py` — Web 交互层

- **框架**: Streamlit
- **职责**:
  - 提供文件上传界面（支持 `.bin` 格式 RF 信号文件）
  - 触发 Agent 分析流程（调用 `agent.core.process_file_with_agent`）
  - 双栏布局：左栏为物理层感知数据（频谱图 + 音频播放器 + 指标卡片 + 多通道 Token 展示），右栏为 Agent 诊断报告（CSS 卡片渲染）
  - 多通道状态概览栏：可视化显示各通道是否接入
  - 侧边栏显示系统状态（Whisper/ DSP / 多通道状态）

### 4.2 `agent/core.py` — Agent 推理层

- **核心流程**: 两轮对话模式
  1. **第一轮（决策）**: 将用户请求 + System Prompt 发送给 LLM，LLM 决定调用哪个工具
  2. **第二轮（执行+总结）**: 执行工具调用，将 JSON 结果回填给 LLM，生成 Markdown 格式诊断报告
- **工具调度**: 通过 `TOOL_DISPATCH` 字典映射工具名称到实际函数
- **LLM 接入**: 使用 OpenAI-compatible API（当前配置为 `qwen-plus`，.env 中可设为 `qwen3.5-plus`）
- **System Prompt**: 从 `agent/prompts/system.txt` 加载

### 4.3 `agent/prompts/system.txt` — System Prompt

- 定义 LLM Agent 的角色定位（RF 与多模态环境感知专家）
- 说明 FDMA 系统架构（5 个子频段分配方案）
- 定义可用的多模态数据类型（语音/频谱图/语义 Token/多通道融合报告）
- 规定推理逻辑优先级（语音 > 环境音 > 多通道态势 > 异常检测）
- 物理常识参考（温漂判断、天气模式识别、信号质量评估、多通道关联规则）
- 规定输出报告结构（语音内容 → 各传感器状态 → 多通道关联分析 → 环境事件判断 → 信号质量评估 → 建议）

### 4.4 `configs/settings.py` — 配置中心

#### LLM 配置
| 配置项 | 值 | 说明 |
|--------|-----|------|
| `LLM_API_KEY` | 环境变量 | DashScope API Key |
| `LLM_BASE_URL` | DashScope | 阿里通义千问兼容接口 |
| `LLM_MODEL` | qwen-plus | 默认模型 (.env 中可覆盖为 qwen3.5-plus) |

#### RF/DSP 参数
| 配置项 | 值 | 说明 |
|--------|-----|------|
| `SAMPLE_RATE` | 2 MHz | SDR 采样率 |
| `TX_FREQ` | 920 MHz | 发射频率（反向散射激励源） |
| `RX_FREQ` | 921 MHz | SDR 接收中心频率 |
| `LO_OFFSET` | 1 MHz | 本振频偏 (RX - TX) |
| `AUDIO_SAMPLE_RATE` | 32 kHz | 解调后音频输出采样率 |
| `WHISPER_MODEL_SIZE` | base | Whisper 模型大小 |

#### 多通道频段规划（FDMA）

频带设计基于**保护带 ≥ 30kHz** 原则，避免相邻信道干扰：

| 通道 | 传感器 | 子载波 | 频段范围 | 带宽 | FM 频偏 | 音频输出 | 默认状态 |
|------|--------|--------|----------|------|---------|---------|---------|
| ch1_audio | 麦克风 (capacitive) | 230 kHz | 200-260 kHz | 60 kHz | ±20 kHz | 是 | 启用 |
| ch2_light | 光敏电阻 (resistive) | 325 kHz | 300-350 kHz | 50 kHz | ±25 kHz | 否 | 启用 |
| ch3_temp | 热敏电阻 NTC (resistive) | 400 kHz | 380-420 kHz | 40 kHz | ±20 kHz | 否 | 启用 |
| ch4_humidity | 湿敏电容 (capacitive) | 500 kHz | 480-520 kHz | 40 kHz | ±20 kHz | 否 | 预留 |
| ch5_pressure | 压阻元件 (resistive) | 580 kHz | 560-600 kHz | 40 kHz | ±20 kHz | 否 | 预留 |

### 4.5 `tools/registry.py` — 工具注册表

- 管理 Agent 可调用的工具 schema（JSON Schema 格式）
- 当前注册 `analyze_rf_signal` 工具：全能多通道射频分析（频谱图 + 并行 FM 解调 + Whisper ASR + 语义编码 + 多通道融合 + 兜底提示）
- 后续扩展新工具只需在此文件中添加

### 4.6 `tools/dsp/rf_demod.py` — DSP 信号处理模块

#### 核心函数

| 函数 | 功能 |
|------|------|
| `design_lowpass_filter()` | 设计低通 FIR 滤波器（firwin 窗函数法），带缓存机制 |
| `demodulate_channel()` | 单通道 FM 解调：DDC → LPF → FM 鉴频 → 频率序列 |
| `generate_spectrogram_image()` | 生成频谱图，标注各通道频段 |
| `process_multi_channel()` | 多通道并行解调 + 语义编码主入口 |
| `analyze_rf_signal()` | 向后兼容接口，整合多通道结果 + Whisper ASR |

#### 全流程管线

```
.bin (IQ原始数据, float32)
    ↓ [读取] IQ → complex64 (I+jQ 交替排列)
IQ 复数序列
    ↓ [频谱图] specgram (NFFT=1024, noverlap=512, scale='dB')
_spec.png 频谱图（标注各通道频段）
    ↓
┌── 对每个启用通道循环 ──────────────────────────┐
│  [DDC]  混频到基带: vec * exp(-j·2π·f_sub·t)    │
│  [LPF]  低通 FIR 滤波 (firwin, order=128)       │
│  [FM]   鉴频: angle(x[t] * conj(x[t+1]))        │
│         → dphi (瞬时相位差)                      │
│         → freq = dphi * fs / (2π)  (Hz)         │
│  [降采样] signal.decimate(freq_series, factor)  │
│         → 语义采样率 1 kHz                       │
│  [语义编码] SemanticEncoder.encode_single_channel │
│         → Token + features + interpretation      │
│  [音频] (仅ch1) 低通滤波 + resample_poly → .wav  │
└────────────────────────────────────────────────┘
    ↓ [融合] fuse_channels() → 多通道融合报告
    ↓ [ASR] Whisper.transcribe(ch1_audio.wav) → 语音文本
    ↓ [组装] JSON 返回 {paths, perception, semantic_encoding, multi_channel}
```

#### 关键 DSP 参数

| 步骤 | 操作 | 参数 |
|------|------|------|
| DDC 混频 | `vec * exp(-j*2π*f_sub*t)` | f_sub = 子载波中心频率 |
| 低通滤波 | FIR, firwin+Hamming窗, order=128 | cutoff = 带宽/2 + 10kHz 余量 |
| FM 鉴频 | `angle(baseband[t] * conj(baseband[t+1]))` | — |
| 音频降采样 | `resample_poly(up=2, down=fs/audio_fs*2)` | 2M → 32k |
| 语义降采样 | `decimate(raw_freq, factor, ftype='fir')` | 2M → 1kHz |

### 4.7 `tools/semantic_encoder/` — 语义编码器模块

#### 定位

DSP 解调层与 LLM 推理层之间的「模态转换桥梁」，将数值频率序列翻译为结构化语义 Token。

#### 内部架构（四层流水线）

```
频率时序数据 (numpy array @ 1kHz)
    ↓
[1] feature_extractor.py  →  数值特征字典 (统计/趋势/波动/质量)
    ↓
[2] physical_mapper.py    →  物理解释字典 (物理含义/原因/警告/温漂判定)
    ↓
[3] semantic_translator.py → 结构化语义 Token
    ↓
[4] channel_fuser.py      →  多通道融合报告 (跨通道分析 + 质量汇总)
```

#### 4.7.1 `feature_extractor.py` — 特征提取层

从频率时序 `freq_series[t]` 中提取多维特征：

- **基础统计**: 均值、标准差、最小/最大值、频率跨度
- **趋势特征**: 线性回归判定方向（rising/falling/stable/oscillating/modulated）+ 漂移速率
  - 斜率 > 0.01% mean/s → rising/falling
  - 无单调趋势 + FFT 周期性 → oscillating（慢周期）或 modulated（快周期 < 100ms）
  - 大范围高频波动 + 无单调趋势 → modulated（麦克风调制特征）
- **周期性检测**: FFT 分析，峰值能量占比 > 30% 判定为周期性
- **信号质量**: SNR 估计（信号功率/噪声功率 dB）、连续性评估（大跳变占比）、异常跳变计数（3σ 差分）

#### 4.7.2 `sensor_registry.py` — 传感器特性注册表

存储 5 种传感器的标定数据与物理解释规则：

| 传感器 | 类型 | 频率范围 | 物理机制 |
|--------|------|----------|----------|
| microphone (音频) | capacitive | 200-260 kHz | 声波振动 → 电容变化 → 频率调制 |
| photoresistor (光强) | resistive | 300-350 kHz | 光照变化 → 电阻变化 → VCO 频率变化 |
| thermistor (温度) | resistive | 380-420 kHz | 温度变化 → NTC 阻值变化 → 频率上升 |
| humidity (湿度) | capacitive | 480-520 kHz | 湿度变化 → 介电常数 → 电容 → 频率 |
| pressure (气压) | resistive | 560-600 kHz | 气压变化 → 压阻元件阻值变化 → VCO 频率 |

#### 4.7.3 `physical_mapper.py` — 物理解释层

将数值特征翻译为物理含义：

- 根据传感器类型匹配解释规则（microphone 专用逻辑 vs 其他传感器通用逻辑）
- 判定是否需要温漂补偿（漂移 > 500 Hz 且速率 < 2000 Hz/s → 需补偿）
- 生成警告（快速变化 vs 缓慢漂移区分）
- 推测物理原因

关键阈值：
- `DRIFT_THRESHOLD = 500 Hz`：显著漂移判定
- `RAPID_DRIFT_RATE = 2000 Hz/s`：快速变化判定

#### 4.7.4 `semantic_translator.py` — 语义翻译层

将特征和物理解释组合为结构化语义 Token：

```
<sensor: 音频传感, Frequency: 235kHz, Range: 230-245kHz, Trend: 调制活跃,
 Quality: good, SNR: 18.5dB, Outliers: 3,
 Interpretation: 检测到声波振动，环境声源活跃>
```

趋势描述细化：
- rising/falling 根据漂移速率进一步分为「缓慢」（< 200 Hz/s）、「中等」（200-2000 Hz/s）、「快速」（> 2000 Hz/s）

#### 4.7.5 `channel_fuser.py` — 多通道融合层

跨通道关联分析：

- **共模漂移检测**: 多个通道同时缓慢漂移 → 疑似共模温漂（≥ 2 通道需补偿 → 环境温度变化）
- **天气模式识别**:
  - 光强下降 + 湿度上升 → 阴雨天气模式
  - 光强下降 + 温度下降 → 环境整体变暗变冷
- **信号质量汇总**: 平均 SNR 计算

#### 4.7.6 `semantic_encoder.py` — 统一入口

`SemanticEncoder` 类组合上述四层：

- `encode_single_channel()`: 单通道编码 → Token + features + interpretation
- `encode_multi_channel()`: 多通道融合 → 完整语义报告
- `to_prompt_context()`: 格式化为 LLM Prompt 上下文

---

## 五、核心处理流程

### 5.1 端到端数据流

```
用户 (浏览器)
    │ 1. 上传 .bin 文件
    ▼
┌─────────────┐
│  Streamlit   │  app.py
│  Web UI      │────────────────────────────────┐
└─────────────┘                                │
                                               ▼
                                    ┌────────────────────┐
                                    │  Agent (core.py)    │
                                    │                     │
                                    │  Round 1: 决策      │
                                    │  → 调用哪个工具？   │
                                    └────────┬───────────┘
                                             │ analyze_rf_signal
                                             ▼
                                    ┌────────────────────────┐
                                    │  DSP (rf_demod.py)      │
                                    │                         │
                                    │  IQ读取 → 频谱图         │
                                    │  ┌── ch1: DDC+LPF+FM    │
                                    │  ├── ch2: DDC+LPF+FM    │
                                    │  ├── ch3: DDC+LPF+FM    │
                                    │  └── ...                │
                                    │  语义编码 → Token        │
                                    │  多通道融合 → Report     │
                                    │  Whisper → 文本          │
                                    └────────┬────────────────┘
                                             │ JSON 结果
                                             ▼
                                    ┌────────────────────┐
                                    │  Agent (core.py)    │
                                    │                     │
                                    │  Round 2: 总结      │
                                    │  → 生成诊断报告      │
                                    └────────┬───────────┘
                                             │ Markdown 报告
                                             ▼
┌─────────────┐                              │
│  Streamlit   │◄─────────────────────────────┘
│  结果展示     │
│  左: 频谱图+音频+指标+Token+报告              │
│  右: AI诊断报告                               │
└─────────────┘
```

### 5.2 Agent 两轮对话流程

```
Round 1 (决策):
  System: "你是一个精通射频与多模态环境感知的 AI 专家。系统使用 FDMA 在 2MHz 基带内分配 5 个子频段..."
  User:   "分析一下 test.bin 这个文件中的多通道射频信号。告诉我每个传感器的状态..."
  LLM:    → 决定调用 analyze_rf_signal(file_path="...")

Round 2 (执行 + 总结):
  系统执行 analyze_rf_signal → 返回 JSON {
    paths: {audio, image},
    perception: {speech_content, sound_event_top},
    semantic_encoding: {token, features, interpretation},
    multi_channel: {
      report: "========== 语义感知报告 ==========\n[Token]\n<sensor: ...>\n[跨通道分析]...\n[信号质量]...\n================================",
      channels: {ch1_audio: {status, display_name, token}, ch2_light: {...}, ...}
    }
  }
  将结果作为 tool message 回填:
    System: ...
    User:   ...
    Assistant: [tool_call: analyze_rf_signal]
    Tool:     {上述 JSON}
  LLM:    → 生成综合诊断报告 (Markdown 格式)
          结构: 语音内容 → 各传感器状态 → 多通道关联分析 → 环境事件判断 → 信号质量评估 → 建议
```

### 5.3 语义编码管线（DSP 内部）

```
FM 鉴频输出 dphi (瞬时相位差序列 @ 2MHz)
    │
    │ raw_freq = dphi * fs / (2π)           # 转换为 Hz
    │ decimate(raw_freq, factor=2000)       # 2MHz → 1kHz 降采样
    ▼
freq_series @ 1kHz
    │
    ▼ extract_features(freq_series, fs=1000, sensor_type, channel_id)
{
    channel_id, sensor_type,
    freq_mean_hz, freq_std_hz, freq_min_hz, freq_max_hz, freq_range_hz,
    trend_direction (rising/falling/stable/oscillating/modulated),
    drift_rate_hz_per_s, drift_total_hz,
    variance,
    periodicity_detected, dominant_period_s,
    snr_estimate_db, continuity (good/fragmented/lost), outlier_count,
    duration_s, sample_count,
}
    │
    ▼ interpret_features(features)  [查 sensor_registry + 规则匹配]
{
    channel_id, display_name,
    physical_interpretation: "检测到声波振动，频率在 230-245kHz 范围内调制...",
    likely_cause: "声源（语音或环境噪声）",
    needs_drift_compensation: False,
    warning: None,
}
    │
    ▼ generate_token(features, interpretation)
"<sensor: 音频传感, Frequency: 235kHz, Range: 230-245kHz,
 Trend: 调制活跃, Quality: good, SNR: 18.5dB, Outliers: 3,
 Interpretation: 检测到声波振动，环境声源活跃>"
```

---

## 六、技术栈

| 层次 | 技术 | 用途 |
|------|------|------|
| **Web** | Streamlit | 交互式 Web 界面 |
| **DSP** | NumPy, SciPy | 信号处理 (FIR 滤波、FFT、降采样、FM 鉴频、I/Q 解析) |
| **可视化** | Matplotlib | 频谱图绘制 (specgram) |
| **ASR** | OpenAI Whisper (base) | 语音识别 |
| **LLM** | Qwen (通义千问) via DashScope | Tool Calling + 推理总结 |
| **配置** | python-dotenv | 环境变量管理 |
| **渲染** | markdown | Markdown → HTML 报告渲染 |
| **API** | openai SDK | OpenAI-compatible 接口调用 |

---

## 七、DSP 关键参数汇总

| 参数 | 值 | 说明 |
|------|-----|------|
| SDR 采样率 | 2 MHz | IQ 数据采样率 |
| 发射频率 | 920 MHz | 反向散射激励源频率 |
| 接收频率 | 921 MHz | SDR 接收中心频率 |
| 本振频偏 | 1 MHz | RX - TX = LO offset |
| FIR 滤波器阶数 | 128 | Hamming 窗函数法 |
| LPF 截止频率 | 带宽/2 + 10kHz | 依通道带宽而定 |
| 音频采样率 | 32 kHz | 解调后音频输出 (仅 ch1) |
| 语义采样率 | 1 kHz | 语义编码专用降采样率 |
| 漂移阈值 | 500 Hz | 显著漂移判定 |
| 快速漂移阈值 | 2000 Hz/s | 快速变化判定 |
| 周期性判定 | 峰值能量 > 30% | FFT 峰值占比 |
| 异常跳变 | 3σ 差分 | 相邻差分超过 3 倍标准差 |
| SNR 估计 | 信号功率/噪声功率 | 噪声由相邻差分方差估计 |

---

## 八、传感器物理特性

### 8.1 传感器-频率映射关系

各传感器通过 VCO 将物理量映射到不同频段（FDMA）：

| 传感器 | 传感类型 | 物理量变化 → 电参数变化 → VCO 频率变化 | 频偏特性 |
|--------|---------|---------------------------------------|---------|
| 麦克风 | 电容式 | 声波振动 → 膜片位移 → 电容变化 → VCO 频率调制 | ±20 kHz, 音频段 |
| 光敏电阻 | 电阻式 | 光照增强 → 阻值减小 → VCO 频率变化 | ±25 kHz, 慢变 |
| NTC 热敏电阻 | 电阻式 | 温度升高 → 阻值减小 → VCO 频率上升 | ±20 kHz, 慢变 |
| 湿敏电容 | 电容式 | 湿度升高 → 介电常数增大 → 电容增大 → 频率变化 | ±20 kHz, 慢变 |
| 压阻元件 | 电阻式 | 气压升高 → 阻值变化 → VCO 频率变化 | ±20 kHz, 慢变 |

### 8.2 温漂特性

- **NTC 热敏电阻**: 温度升高 → 阻值减小 → 频率**上升**（负温度系数）
- **光敏电阻**: 阻值受温度影响，低温下阻值偏高，需结合温度通道判断温漂
- **共模温漂**: 多个传感器同时出现缓慢同向漂移 → 环境温度变化引起
- **麦克风**: 通常不受温漂影响（声学信号变化速率远快于温漂）

---

## 九、扩展方向（预留）

1. **多传感器全通道**: 当前 ch4_humidity 和 ch5_pressure 为预留状态（enabled=False），后续接入传感器即可启用
2. **RAG 知识库**: `tools/rag/` 目录已预留，后续可接入传感器校准数据的向量检索，替代硬编码的 sensor_registry
3. **真实 AST 模型**: 当前环境声音事件分类为模拟实现（`Speech` / `Static Noise`），可接入真实音频分类模型
4. **实时流式处理**: 当前为离线批处理模式，可扩展为实时 SDR 流接入
5. **自动传感器校准**: 通过 RAG 或在线学习自动更新传感器频率-物理量映射曲线
