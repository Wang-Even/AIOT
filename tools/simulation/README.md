# tools/simulation — 合成 IQ 数据生成器

按"语义事件 → VCO/FM 调制 → 反向散射等效基带 → SDR IQ"逆流程生成合成数据，
输出 I/Q 交替 float32 `.bin` 文件和配套 ground truth `.json` 标签。

## 快速开始

```python
from tools.simulation.generator import generate_and_save

generate_and_save(
    channel_events={"ch1_audio": "modulated", "ch2_light": "no_signal", "ch3_temp": "no_signal"},
    output_dir="data/synthetic",
    sample_id="my_sample",
)
# 输出: data/synthetic/my_sample.bin + my_sample.json
```

## 参数说明

### channel_events（必填）

`dict[str, str]`，键为通道 ID，值为事件类型。

| 通道 ID | 传感器 | 子载波频率 | 基带中心频率 |
|----------|--------|------------|--------------|
| `ch1_audio` | 麦克风 | 230 kHz | -770 kHz |
| `ch2_light` | 光敏电阻 | 325 kHz | -675 kHz |
| `ch3_temp` | 热敏电阻 | 400 kHz | -600 kHz |
| `ch4_humidity` | 湿度（预留） | 500 kHz | -500 kHz |
| `ch5_pressure` | 气压（预留） | 580 kHz | -420 kHz |

#### 事件类型

| 值 | 含义 | delta_f(t) 公式 |
|----|------|-----------------|
| `"no_signal"` | 不生成该通道 | — |
| `"stable"` | 稳定载波 | delta_f = 0 |
| `"rising"` | 缓慢上升 | delta_f = k * t |
| `"falling"` | 快速下降 | delta_f = -k * t |
| `"modulated"` | FM 正弦调制 | delta_f = A * sin(2*pi*f_mod*t) |
| `"step"` | 阶跃突变 | 在 t0 时刻跳变至 delta_f |

#### 用法示例

```python
channel_events = {
    "ch1_audio": "modulated",    # 音频 FM 调制
    "ch2_light": "rising",       # 光强缓慢上升
    "ch3_temp": "stable",        # 温度稳定
}
```

### snr_db（可选，默认 20）

`float`，信噪比，单位 dB。

```python
generate_and_save(..., snr_db=20)   # 高信噪比，信号清晰
generate_and_save(..., snr_db=10)   # 中等噪声
generate_and_save(..., snr_db=0)    # 信号与噪声功率相等
generate_and_save(..., snr_db=-5)   # 信号弱于噪声
```

### duration_s（可选，默认 0.5）

`float`，样本时长，单位秒。采样点数 = 2,000,000 × duration_s（2 MHz 采样率）。

```python
generate_and_save(..., duration_s=2.0)   # 2 秒，适合慢漂移信号
generate_and_save(..., duration_s=0.1)   # 0.1 秒短样本
```

### event_params（可选，默认 None）

`dict[str, dict[str, float]] | None`，逐通道自定义事件参数。

```python
generate_and_save(
    channel_events={"ch1_audio": "modulated", "ch2_light": "rising"},
    event_params={
        "ch1_audio": {"A": 500, "f_mod": 100},   # 弱调制
        "ch2_light": {"k": 200},                   # 更慢的上升
    },
    ...
)
```

| 事件 | 参数 | 默认值 | 含义 |
|------|------|--------|------|
| `rising` | `k` | 1000 | 上升斜率 (Hz/s) |
| `falling` | `k` | 3000 | 下降斜率 (Hz/s) |
| `modulated` | `A` | 1000 | 调制幅度 (Hz) |
| `modulated` | `f_mod` | 300 | 调制频率 (Hz) |
| `step` | `t0` | 0.25 | 跳变时刻 (s) |
| `step` | `delta_f` | 3000 | 跳变幅度 (Hz) |

### seed（可选，默认 None）

`int | None`，随机种子。相同种子生成完全相同的输出（含噪声）。

```python
generate_and_save(..., seed=42)   # 可复现
generate_and_save(..., seed=None) # 每次不同
```

---

## 三种调用方式

### 方式 1：生成并保存

```python
from tools.simulation.generator import generate_and_save

bin_path, json_path = generate_and_save(
    channel_events={"ch1_audio": "modulated", "ch2_light": "no_signal", "ch3_temp": "no_signal"},
    output_dir="data/synthetic",
    sample_id="my_sample",
    duration_s=0.5,
    snr_db=15,
    seed=42,
)
print(bin_path)   # data/synthetic/my_sample.bin
print(json_path)  # data/synthetic/my_sample.json
```

### 方式 2：获取原始数据（不写文件）

```python
from tools.simulation.generator import synthesize_sample

raw_iq, labels = synthesize_sample(
    channel_events={"ch1_audio": "modulated"},
    duration_s=0.5,
    snr_db=20,
    seed=42,
)
# raw_iq:  numpy float32 数组, shape = (2 * 2000000 * duration_s,)
# labels:  dict, 包含 ground truth 信息
```

### 方式 3：批量生成 S1-S10

```bash
python scripts/generate_s1_s10.py             # 生成全部
python scripts/generate_s1_s10.py --validate  # 生成 + 频谱验证
```

---

## 输出文件

### .bin 格式

I/Q 交替 float32：

```
[I0, Q0, I1, Q1, I2, Q2, ...]
```

读取方式：

```python
import numpy as np
raw = np.fromfile("sample.bin", dtype=np.float32)
x = raw[0::2] + 1j * raw[1::2]  # 复基带信号
```

### .json 标签示例

```json
{
  "sample_id": "my_sample",
  "generator": "backscatter_equivalent_baseband_v1",
  "fs": 2000000,
  "duration_s": 0.5,
  "tx_freq_hz": 920000000,
  "rx_freq_hz": 921000000,
  "snr_db": 20,
  "channels": {
    "ch1_audio": {
      "present": true,
      "expected_status": "success",
      "expected_trend": "modulated",
      "f_sub_hz": 230000.0,
      "baseband_center_hz": -770000.0,
      "delta_f_min_hz": -1000.0,
      "delta_f_max_hz": 1000.0
    },
    "ch2_light": {
      "present": false,
      "expected_status": "no_signal",
      "expected_trend": "no_signal"
    }
  }
}
```

---

## 频谱验证

```python
from tools.simulation.validator import validate_spectrum, plot_spectrum

# 验证峰值频点
result = validate_spectrum("sample.bin", "sample.json")
print(result["all_passed"])  # True / False

# 生成带标注的频谱图
plot_spectrum(
    "sample.bin",
    "results/figures/sample_spectrum.png",
    title="Sample Spectrum",
    annotate_hz=[-770000, -675000, -600000],
    annotate_labels=["ch1 (-770k)", "ch2 (-675k)", "ch3 (-600k)"],
)
```

---

## 模块结构

```
tools/simulation/
├── README.md          # 本文件
├── __init__.py        # 包初始化，导出公共 API
├── generator.py       # 核心生成逻辑
└── validator.py       # 频谱验证工具
```
