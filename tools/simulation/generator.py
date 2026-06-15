"""
合成 IQ 数据生成器核心逻辑。

按当前系统 DSP 解调流程的"逆过程"生成合成数据：
    语义事件 → VCO/FM 调制 → 反向散射等效基带 → SDR IQ .bin

参考：系统评估指标与实验方案 §3-7
"""

import json
import os
from typing import Any

import numpy as np

from configs.settings import (
    SAMPLE_RATE,
    TX_FREQ,
    RX_FREQ,
    CHANNEL_DEFS,
)

# ---------------------------------------------------------------------------
# 支持的事件类型
# ---------------------------------------------------------------------------
EVENT_TYPES = ("no_signal", "stable", "rising", "falling", "modulated", "step")

# 默认事件参数
_DEFAULT_PARAMS: dict[str, dict[str, float]] = {
    "rising":    {"k": 1000.0},
    "falling":   {"k": 3000.0},
    "modulated": {"A": 1000.0, "f_mod": 300.0},
    "step":      {"t0": 0.25, "delta_f": 3000.0},
}

# 从 CHANNEL_DEFS 提取通道映射（所有通道均可用于生成，不受 enabled 限制）
_ALL_CHANNELS: dict[str, dict[str, Any]] = {}
for _ch_id, _ch_cfg in CHANNEL_DEFS.items():
    _ALL_CHANNELS[_ch_id] = {
        "f_sub": _ch_cfg["subcarrier_center"],
        "amp": 1.0 if _ch_id == "ch1_audio" else 0.8,
        "baseband_center": TX_FREQ + _ch_cfg["subcarrier_center"] - RX_FREQ,
    }


def _get_rng(seed: int | None) -> np.random.Generator:
    """Return a seeded or unseeded NumPy Generator."""
    return np.random.default_rng(seed)


def make_delta_f(
    event_type: str,
    t: np.ndarray,
    **params: float,
) -> np.ndarray:
    """
    根据事件类型生成频率偏移 Δf(t)。

    Args:
        event_type: 事件类型
        t: 时间轴 (秒), shape (N,)
        **params: 覆盖默认参数

    Returns:
        Δf(t) 数组 (Hz), shape (N,)
    """
    if event_type == "stable":
        return np.zeros_like(t)

    if event_type == "rising":
        k = params.get("k", _DEFAULT_PARAMS["rising"]["k"])
        return k * t

    if event_type == "falling":
        k = params.get("k", _DEFAULT_PARAMS["falling"]["k"])
        return -k * t

    if event_type == "modulated":
        A = params.get("A", _DEFAULT_PARAMS["modulated"]["A"])
        f_mod = params.get("f_mod", _DEFAULT_PARAMS["modulated"]["f_mod"])
        return A * np.sin(2 * np.pi * f_mod * t)

    if event_type == "step":
        t0 = params.get("t0", _DEFAULT_PARAMS["step"]["t0"])
        delta_f = params.get("delta_f", _DEFAULT_PARAMS["step"]["delta_f"])
        return np.where(t >= t0, delta_f, 0.0)

    raise ValueError(
        f"Unknown event_type: '{event_type}'. Supported types: {EVENT_TYPES}"
    )


def synthesize_sample(
    channel_events: dict[str, str],
    duration_s: float = 0.5,
    snr_db: float = 20.0,
    seed: int | None = None,
    event_params: dict[str, dict[str, float]] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    生成单个合成 IQ 样本（反向散射等效基带模型）。

    流程：
        1. 时间轴生成
        2. 逐通道：f_sem = f_sub + Δf(t) → VCO 相位积分 → 反向散射基带
        3. 多通道叠加
        4. 复高斯噪声注入
        5. I/Q 交替 float32 序列化
        6. 构建 ground truth labels

    Args:
        channel_events: 通道→事件映射
        duration_s: 样本时长 (秒)
        snr_db: 信噪比 (dB)
        seed: 随机种子
        event_params: 可选的逐通道事件参数，
            e.g. {"ch3_temp": {"k": 150.0}} 用于慢漂移

    Returns:
        (raw_iq, labels): raw_iq shape (2*N,), labels dict
    """
    rng = _get_rng(seed)
    fs = SAMPLE_RATE
    N = int(fs * duration_s)
    t = np.arange(N) / fs

    # 校验输入
    for ch_name, event_type in channel_events.items():
        if ch_name not in _ALL_CHANNELS:
            raise ValueError(
                f"Unknown channel: '{ch_name}'. "
                f"Available: {list(_ALL_CHANNELS.keys())}"
            )
        if event_type not in EVENT_TYPES:
            raise ValueError(
                f"Unknown event_type '{event_type}' for channel '{ch_name}'. "
                f"Supported: {EVENT_TYPES}"
            )

    x = np.zeros(N, dtype=np.complex128)
    labels: dict[str, Any] = {
        "sample_id": "",
        "generator": "backscatter_equivalent_baseband_v1",
        "fs": int(fs),
        "duration_s": duration_s,
        "tx_freq_hz": int(TX_FREQ),
        "rx_freq_hz": int(RX_FREQ),
        "snr_db": snr_db,
        "channels": {},
    }

    lo_phase = 2 * np.pi * (TX_FREQ - RX_FREQ) * t

    for ch_name, event_type in channel_events.items():
        ch_cfg = _ALL_CHANNELS[ch_name]
        f_sub = ch_cfg["f_sub"]

        if event_type == "no_signal":
            labels["channels"][ch_name] = {
                "present": False,
                "expected_status": "no_signal",
                "expected_trend": "no_signal",
            }
            continue

        amp = ch_cfg["amp"]

        # Step 3: Δf(t) — 支持自定义事件参数
        params = (event_params or {}).get(ch_name, {})
        delta_f = make_delta_f(event_type, t, **params)

        # Step 4: VCO 语义频率
        f_sem = f_sub + delta_f

        # Step 5: VCO 相位积分
        phi_vco = 2 * np.pi * np.cumsum(f_sem) / fs

        # Step 6: 反向散射等效基带通道
        phase_offset = rng.uniform(0, 2 * np.pi)
        x_ch = amp * np.exp(1j * (lo_phase + phi_vco + phase_offset))
        x += x_ch

        labels["channels"][ch_name] = {
            "present": True,
            "expected_status": "success",
            "expected_trend": event_type,
            "f_sub_hz": float(f_sub),
            "baseband_center_hz": float(ch_cfg["baseband_center"]),
            "delta_f_min_hz": float(np.min(delta_f)),
            "delta_f_max_hz": float(np.max(delta_f)),
        }

    # Step 8: 复高斯噪声
    sig_power = np.mean(np.abs(x) ** 2)
    if sig_power > 0:
        noise_power = sig_power / (10 ** (snr_db / 10))
    else:
        noise_power = 1e-4
    noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(N) + 1j * rng.standard_normal(N)
    )
    x = x + noise

    # Step 10: I/Q 交替 float32
    raw = np.empty(N * 2, dtype=np.float32)
    raw[0::2] = x.real.astype(np.float32)
    raw[1::2] = x.imag.astype(np.float32)

    return raw, labels


def generate_and_save(
    channel_events: dict[str, str],
    output_dir: str,
    sample_id: str,
    duration_s: float = 0.5,
    snr_db: float = 20.0,
    seed: int | None = None,
    event_params: dict[str, dict[str, float]] | None = None,
) -> tuple[str, str]:
    """
    生成合成样本并保存为 .bin + .json。

    Args:
        channel_events: 通道→事件映射
        output_dir: 输出目录
        sample_id: 样本标识符
        duration_s: 时长 (秒)
        snr_db: SNR (dB)
        seed: 随机种子
        event_params: 可选的逐通道事件参数

    Returns:
        (bin_path, json_path): 输出文件绝对路径
    """
    raw, labels = synthesize_sample(
        channel_events=channel_events,
        duration_s=duration_s,
        snr_db=snr_db,
        seed=seed,
        event_params=event_params,
    )

    labels["sample_id"] = sample_id

    os.makedirs(output_dir, exist_ok=True)

    bin_path = os.path.join(output_dir, f"{sample_id}.bin")
    json_path = os.path.join(output_dir, f"{sample_id}.json")

    raw.tofile(bin_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    return bin_path, json_path
