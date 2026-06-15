"""
合成数据频谱验证工具。

对生成的 .bin 文件做 FFT 频谱分析，验证各通道峰值是否出现在预期基带频点。
"""

import json
import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from configs.settings import SAMPLE_RATE


def _read_bin(bin_path: str) -> np.ndarray:
    """读取 I/Q 交替 float32 .bin，返回复基带信号。"""
    raw = np.fromfile(bin_path, dtype=np.float32)
    return raw[0::2] + 1j * raw[1::2]


def _compute_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """计算功率谱密度 (dB)。"""
    N = len(x)
    window = np.hamming(N)
    X = np.fft.fftshift(np.fft.fft(x * window))
    freq = np.fft.fftshift(np.fft.fftfreq(N, d=1.0 / fs))
    psd = np.abs(X) ** 2 / (N * fs)
    psd_db = 10 * np.log10(psd + 1e-20)
    return freq, psd_db


def _find_peak_near(freq: np.ndarray, psd_db: np.ndarray,
                    target_hz: float, tolerance_hz: float = 5000.0) -> dict[str, Any]:
    """在 target_hz ± tolerance_hz 范围内查找最高峰。"""
    mask = (freq >= target_hz - tolerance_hz) & (freq <= target_hz + tolerance_hz)
    if not np.any(mask):
        return {"found": False, "target_hz": target_hz, "peak_hz": None, "peak_db": None}

    idx = np.argmax(psd_db[mask])
    return {
        "found": True,
        "target_hz": target_hz,
        "peak_hz": float(freq[mask][idx]),
        "peak_db": float(psd_db[mask][idx]),
    }


def validate_spectrum(
    bin_path: str,
    json_path: str,
    tolerance_hz: float = 5000.0,
) -> dict[str, Any]:
    """
    验证 .bin 频谱中各通道是否出现在预期基带频点 ±tolerance。

    Returns:
        {"sample_id": str, "results": [...], "all_passed": bool}
    """
    x = _read_bin(bin_path)
    freq, psd_db = _compute_spectrum(x, SAMPLE_RATE)

    with open(json_path, "r", encoding="utf-8") as f:
        labels = json.load(f)

    results = []
    for ch_name, ch_info in labels.get("channels", {}).items():
        if not ch_info.get("present"):
            results.append({
                "channel": ch_name,
                "expected_hz": None,
                "found": None,
                "peak_hz": None,
                "peak_db": None,
                "offset_hz": None,
                "note": "channel marked as no_signal",
            })
            continue

        expected_hz = ch_info["baseband_center_hz"]
        peak = _find_peak_near(freq, psd_db, expected_hz, tolerance_hz)
        offset_hz = peak["peak_hz"] - expected_hz if peak["peak_hz"] is not None else None

        results.append({
            "channel": ch_name,
            "expected_hz": expected_hz,
            "found": peak["found"],
            "peak_hz": peak["peak_hz"],
            "peak_db": peak["peak_db"],
            "offset_hz": offset_hz,
        })

    all_passed = all(
        r["found"] is None or r["found"] is True for r in results
    )

    return {
        "sample_id": labels.get("sample_id", os.path.basename(bin_path)),
        "results": results,
        "all_passed": all_passed,
    }


def plot_spectrum(
    bin_path: str,
    output_png: str,
    title: str | None = None,
    xlim_hz: tuple[float, float] = (-1_000_000, 0),
    annotate_hz: list[float] | None = None,
    annotate_labels: list[str] | None = None,
) -> str:
    """
    生成 .bin 文件的频谱图 PNG。

    Args:
        bin_path: .bin 文件路径
        output_png: 输出 PNG 路径
        title: 图表标题
        xlim_hz: 频率轴范围 (Hz)
        annotate_hz: 标注频率列表 (Hz)，红色虚线标出
        annotate_labels: 标注文本标签列表

    Returns:
        output_png 路径
    """
    x = _read_bin(bin_path)
    freq, psd_db = _compute_spectrum(x, SAMPLE_RATE)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(freq, psd_db, linewidth=0.5, color="#1f77b4", label="PSD")
    ax.set_xlim(xlim_hz)
    ax.set_xlabel("Baseband Frequency (Hz)")
    ax.set_ylabel("Power Spectral Density (dB)")
    ax.set_title(title or f"Spectrum: {os.path.basename(bin_path)}")
    ax.grid(True, alpha=0.3)

    # 标注预期频点
    if annotate_hz:
        labels = annotate_labels or [f"{h / 1e3:.0f} kHz" for h in annotate_hz]
        colors = ["#d62728", "#ff7f0e", "#2ca02c"]  # red, orange, green
        for i, (hz, label) in enumerate(zip(annotate_hz, labels)):
            color = colors[i % len(colors)]
            ax.axvline(hz, color=color, linestyle="--", linewidth=1.2, alpha=0.8)
            ax.annotate(
                label,
                xy=(hz, ax.get_ylim()[1] * 0.92),
                xytext=(hz + 8000, ax.get_ylim()[1] * 0.95),
                color=color, fontsize=9, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=color, lw=0.8),
            )

    os.makedirs(os.path.dirname(output_png) or ".", exist_ok=True)
    fig.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output_png
