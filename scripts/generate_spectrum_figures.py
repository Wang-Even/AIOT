"""
生成 S1-S10 标注频谱图 + 汇总对比图。

Usage:
    python scripts/generate_spectrum_figures.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.simulation.validator import plot_spectrum, _read_bin, _compute_spectrum
from configs.settings import SAMPLE_RATE

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "figures",
)
DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "synthetic",
)

ANNOTATE_HZ = [-770_000, -675_000, -600_000]
ANNOTATE_LABELS = ["ch1: -770k", "ch2: -675k", "ch3: -600k"]

# 每类选 1 个代表性 SNR 版本
SAMPLES = [
    ("S1_all_noise",          "S1_all_noise_snr20"),
    ("S2_ch1_stable",         "S2_ch1_stable_snr20"),
    ("S3_ch1_modulated",      "S3_ch1_modulated_snr20"),
    ("S4_ch2_rising",         "S4_ch2_rising_snr20"),
    ("S5_ch2_falling",        "S5_ch2_falling_snr20"),
    ("S6_ch3_rising",         "S6_ch3_rising_snr20"),
    ("S7_ch3_slow_drift",     "S7_ch3_slow_drift_snr20"),
    ("S8_multi_drift",        "S8_multi_drift_snr20"),
    ("S9_multi_event",        "S9_multi_event_snr20"),
    ("S10_weak_noise",        "S10_weak_noise_snr5"),
]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- 单样本标注频谱图 ----
    print("Generating individual spectrum plots...")
    for _title_prefix, sample_id in SAMPLES:
        bin_path = os.path.join(DATA_DIR, f"{sample_id}.bin")
        png_path = os.path.join(OUT_DIR, f"{sample_id}_annotated.png")
        plot_spectrum(
            bin_path, png_path,
            title=f"{sample_id}\nExpected: ch1=-770k  ch2=-675k  ch3=-600k",
            annotate_hz=ANNOTATE_HZ,
            annotate_labels=ANNOTATE_LABELS,
        )
        print(f"  {sample_id}.png")

    # ---- 汇总对比图 (5x2) ----
    print("\nGenerating summary comparison figure...")
    fig, axes = plt.subplots(5, 2, figsize=(16, 22))
    axes = axes.flatten()

    for idx, (_title_prefix, sample_id) in enumerate(SAMPLES):
        ax = axes[idx]
        bin_path = os.path.join(DATA_DIR, f"{sample_id}.bin")
        x = _read_bin(bin_path)
        freq, psd_db = _compute_spectrum(x, SAMPLE_RATE)

        ax.plot(freq, psd_db, linewidth=0.5, color="#1f77b4")
        ax.set_xlim(-1_000_000, 0)
        ax.set_title(sample_id, fontsize=10, fontweight="bold")
        ax.set_xlabel("Baseband Frequency (Hz)")
        ax.set_ylabel("PSD (dB)")
        ax.grid(True, alpha=0.3)

        colors = ["#d62728", "#ff7f0e", "#2ca02c"]
        labels = ["ch1(-770k)", "ch2(-675k)", "ch3(-600k)"]
        for hz, color, label in zip(ANNOTATE_HZ, colors, labels):
            ax.axvline(hz, color=color, linestyle="--", linewidth=0.8, alpha=0.7)
            ax.annotate(
                label, xy=(hz, ax.get_ylim()[1] * 0.85),
                xytext=(hz + 12000, ax.get_ylim()[1] * 0.9),
                color=color, fontsize=7, fontweight="bold",
            )

    fig.suptitle(
        "Synthetic IQ Spectrum Summary (S1-S10)\n"
        "ch1: -770kHz (red)  |  ch2: -675kHz (orange)  |  ch3: -600kHz (green)",
        fontsize=14, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    summary_path = os.path.join(OUT_DIR, "S1-S10_spectrum_summary.png")
    fig.savefig(summary_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {summary_path}")

    print(f"\nDone: {len(SAMPLES) + 1} figures saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
