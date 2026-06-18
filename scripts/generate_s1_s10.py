"""
批量生成 S1-S10 标准合成数据集。

Usage:
    python scripts/generate_s1_s10.py              # 生成全部
    python scripts/generate_s1_s10.py --validate   # 生成 + 频谱验证
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.simulation.generator import generate_and_save
from tools.simulation.validator import validate_spectrum

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "synthetic",
)

# ---------------------------------------------------------------------------
# S1 – S10 数据集定义
# 格式: (sample_id, channel_events, snr_db_list, duration_s, event_params)
# ---------------------------------------------------------------------------
DATASET_SPEC = [
    # S1: 全通道无信号 (3 SNR)
    ("S1_all_noise", {"ch1_audio": "no_signal", "ch2_light": "no_signal", "ch3_temp": "no_signal"},
     [20, 10, 5], 0.5, None),

    # S2: ch1 稳定载波 (1 SNR)
    ("S2_ch1_stable", {"ch1_audio": "stable", "ch2_light": "no_signal", "ch3_temp": "no_signal"},
     [20], 0.5, None),

    # S3: ch1 FM 音频调制 (2 SNR)
    ("S3_ch1_modulated", {"ch1_audio": "modulated", "ch2_light": "no_signal", "ch3_temp": "no_signal"},
     [20, 10], 0.5, None),

    # S4: ch2 光强上升 (2 SNR)
    ("S4_ch2_rising", {"ch1_audio": "no_signal", "ch2_light": "rising", "ch3_temp": "no_signal"},
     [20, 10], 0.5, None),

    # S5: ch2 光强下降 (2 SNR)
    ("S5_ch2_falling", {"ch1_audio": "no_signal", "ch2_light": "falling", "ch3_temp": "no_signal"},
     [20, 10], 0.5, None),

    # S6: ch3 温度上升 (2 SNR)
    ("S6_ch3_rising", {"ch1_audio": "no_signal", "ch2_light": "no_signal", "ch3_temp": "rising"},
     [20, 10], 0.5, {"ch3_temp": {"k": 800.0}}),

    # S7: ch3 慢漂移 — k=150, 2s duration (2 SNR)
    ("S7_ch3_slow_drift", {"ch1_audio": "no_signal", "ch2_light": "no_signal", "ch3_temp": "rising"},
     [20, 10], 2.0, {"ch3_temp": {"k": 150.0}}),

    # S8: ch2+ch3 多通道共同漂移 (2 SNR)
    ("S8_multi_drift", {"ch1_audio": "no_signal", "ch2_light": "rising", "ch3_temp": "rising"},
     [20, 10], 0.5, {"ch2_light": {"k": 1000.0}, "ch3_temp": {"k": 800.0}}),

    # S9: 多通道融合事件 (2 SNR)
    ("S9_multi_event", {"ch1_audio": "modulated", "ch2_light": "falling", "ch3_temp": "stable"},
     [20, 10], 0.5, None),

    # S10: 弱信号 — A=300, f_mod=200, 低SNR (2 SNR)
    ("S10_weak_noise", {"ch1_audio": "modulated", "ch2_light": "no_signal", "ch3_temp": "no_signal"},
     [5, 0], 0.5, {"ch1_audio": {"A": 300.0, "f_mod": 200.0}}),
]


def main(do_validate: bool = False):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    total = 0
    results = []

    for sample_id, ch_events, snr_list, duration_s, event_params in DATASET_SPEC:
        for snr_db in snr_list:
            full_id = f"{sample_id}_snr{snr_db}"
            bin_path, json_path = generate_and_save(
                channel_events=ch_events,
                output_dir=OUTPUT_DIR,
                sample_id=full_id,
                duration_s=duration_s,
                snr_db=snr_db,
                seed=hash(full_id) % (2**31),
                event_params=event_params,
            )
            total += 1
            results.append((full_id, bin_path, json_path))
            print(f"[{total:2d}] {full_id}")

    print(f"\n{'='*50}")
    print(f"Generated {total} samples (.bin + .json pairs)")

    if do_validate:
        print(f"\n=== Spectrum Validation ===")
        all_pass = True
        for full_id, bin_path, json_path in results:
            result = validate_spectrum(bin_path, json_path, tolerance_hz=5000)
            status = "PASS" if result["all_passed"] else "FAIL"
            if not result["all_passed"]:
                all_pass = False
            details = "; ".join(
                f'{r["channel"]}:{"ok" if r.get("found") or r.get("found") is None else "MISS"}'
                for r in result["results"]
            )
            print(f"  {full_id}: {status}  ({details})")

        if all_pass:
            print(f"\nAll {total} samples passed spectrum validation")
        else:
            print(f"\nSome samples failed spectrum validation")

        return all_pass

    return True


if __name__ == "__main__":
    do_validate = "--validate" in sys.argv
    success = main(do_validate=do_validate)
    sys.exit(0 if success else 1)
