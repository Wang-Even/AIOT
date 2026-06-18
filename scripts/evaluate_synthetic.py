"""
汇总 S1-S10 合成数据集评估指标。

Usage:
    python scripts/evaluate_synthetic.py
    python scripts/evaluate_synthetic.py --limit 3
"""

import argparse
import json
import os
import sys
from glob import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.core import build_local_fallback_report
from tools.dsp.rf_demod import analyze_rf_signal


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "synthetic")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results")
METRICS_JSON = os.path.join(OUTPUT_DIR, "evaluation_metrics.json")
METRICS_MD = os.path.join(OUTPUT_DIR, "evaluation_metrics.md")

CHANNELS = ("ch1_audio", "ch2_light", "ch3_temp")
REQUIRED_REPORT_SECTIONS = (
    "语音内容",
    "各传感器状态",
    "Token 摘要",
    "多通道关联分析",
    "环境事件判断",
    "信号质量评估",
    "建议",
)


def _load_label(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _iter_samples(limit=None):
    json_paths = sorted(glob(os.path.join(DATA_DIR, "*.json")))
    if limit is not None:
        json_paths = json_paths[:limit]
    for json_path in json_paths:
        bin_path = json_path[:-5] + ".bin"
        if os.path.exists(bin_path):
            yield bin_path, json_path


def _sample_group(sample_id):
    return sample_id.split("_snr")[0]


def _predict(bin_path):
    return json.loads(analyze_rf_signal(bin_path))


def _trend_matches(expected, predicted):
    if expected == "no_signal":
        return predicted in ("no_signal", None)
    return expected == predicted


def _safe_div(num, den):
    return num / den if den else 0.0


def evaluate(limit=None):
    rows = []

    for bin_path, json_path in _iter_samples(limit=limit):
        labels = _load_label(json_path)
        prediction = _predict(bin_path)
        channels = prediction.get("multi_channel", {}).get("channels", {})
        report = build_local_fallback_report(prediction)

        sample_id = labels["sample_id"]
        for ch_key in CHANNELS:
            truth = labels.get("channels", {}).get(ch_key, {})
            pred = channels.get(ch_key, {})
            features = pred.get("features") or {}
            rows.append({
                "sample_id": sample_id,
                "sample_group": _sample_group(sample_id),
                "channel": ch_key,
                "truth_present": bool(truth.get("present", False)),
                "truth_status": truth.get("expected_status", "no_signal"),
                "truth_trend": truth.get("expected_trend", "no_signal"),
                "pred_status": pred.get("status", "missing"),
                "pred_trend": features.get("trend_direction"),
                "token": pred.get("token", ""),
                "report": report,
            })

    metrics = _compute_metrics(rows)
    return {
        "metrics": metrics,
        "rows": rows,
    }


def _compute_metrics(rows):
    tp = fp = fn = 0
    for row in rows:
        truth_present = row["truth_present"]
        pred_present = row["pred_status"] == "success"
        if truth_present and pred_present:
            tp += 1
        elif not truth_present and pred_present:
            fp += 1
        elif truth_present and not pred_present:
            fn += 1

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    presence_f1 = _safe_div(2 * precision * recall, precision + recall)

    no_signal_rows = [r for r in rows if not r["truth_present"]]
    no_signal_far = _safe_div(
        sum(1 for r in no_signal_rows if r["pred_status"] == "success"),
        len(no_signal_rows),
    )

    trend_rows = [
        r for r in rows
        if r["truth_present"] and r["sample_group"].startswith(tuple(f"S{i}" for i in range(2, 10)))
    ]
    trend_accuracy = _safe_div(
        sum(1 for r in trend_rows if _trend_matches(r["truth_trend"], r["pred_trend"])),
        len(trend_rows),
    )

    token_rows = rows
    token_accuracy = _safe_div(
        sum(1 for r in token_rows if _token_is_correct(r)),
        len(token_rows),
    )

    reports_by_sample = {}
    for row in rows:
        reports_by_sample.setdefault(row["sample_id"], row["report"])

    completeness_scores = [
        _safe_div(sum(1 for section in REQUIRED_REPORT_SECTIONS if section in report),
                  len(REQUIRED_REPORT_SECTIONS))
        for report in reports_by_sample.values()
    ]
    report_completeness = _safe_div(sum(completeness_scores), len(completeness_scores))

    hallucination_rate = _safe_div(
        sum(1 for sample_id, report in reports_by_sample.items()
            if _has_report_hallucination(sample_id, report, rows)),
        len(reports_by_sample),
    )

    return [
        {
            "指标": "Presence F1",
            "数据来源": "合成 S1-S10",
            "数值": round(presence_f1, 4),
            "说明": "通道检测",
        },
        {
            "指标": "No-signal FAR",
            "数据来源": "合成 no_signal/weak_noise",
            "数值": round(no_signal_far, 4),
            "说明": "无信号误报",
        },
        {
            "指标": "Trend Accuracy",
            "数据来源": "合成 S2-S9",
            "数值": round(trend_accuracy, 4),
            "说明": "趋势识别",
        },
        {
            "指标": "Token Accuracy",
            "数据来源": "合成 S1-S10",
            "数值": round(token_accuracy, 4),
            "说明": "Token 正确性",
        },
        {
            "指标": "Report Completeness",
            "数据来源": "本地兜底报告",
            "数值": round(report_completeness, 4),
            "说明": "报告结构",
        },
        {
            "指标": "Hallucination Rate",
            "数据来源": "本地兜底报告",
            "数值": round(hallucination_rate, 4),
            "说明": "报告忠实度",
        },
    ]


def _token_is_correct(row):
    token = row["token"]
    if not token:
        return False
    if row["truth_present"]:
        return row["pred_status"] == "success" and _trend_matches(row["truth_trend"], row["pred_trend"])
    return row["pred_status"] == "no_signal" and "无有效信号" in token


def _has_report_hallucination(sample_id, report, rows):
    sample_rows = [r for r in rows if r["sample_id"] == sample_id]
    for row in sample_rows:
        if not row["truth_present"] and f"{row['channel']}: success" in report:
            return True
    return False


def _write_outputs(result):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    lines = [
        "# 合成数据评估指标",
        "",
        "| 指标 | 数据来源 | 数值 | 说明 |",
        "| --- | --- | ---: | --- |",
    ]
    for row in result["metrics"]:
        lines.append(
            f"| {row['指标']} | {row['数据来源']} | {row['数值']:.4f} | {row['说明']} |"
        )
    lines.append("")

    with open(METRICS_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="只评估前 N 个样本，用于快速冒烟测试")
    args = parser.parse_args()

    result = evaluate(limit=args.limit)
    _write_outputs(result)

    for row in result["metrics"]:
        print(f"{row['指标']}: {row['数值']:.4f}")
    print(f"\nWrote {METRICS_JSON}")
    print(f"Wrote {METRICS_MD}")


if __name__ == "__main__":
    main()
