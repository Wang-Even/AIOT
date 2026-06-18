"""
运行评估方案中的 Baseline / 消融实验。

Usage:
    python scripts/run_ablation_experiments.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.core import process_file_with_agent
from scripts.evaluate_synthetic import (
    _compute_metrics,
    _iter_samples,
    _load_label,
    _sample_group,
    _safe_div,
    _has_report_hallucination,
    REQUIRED_REPORT_SECTIONS,
    CHANNELS,
)
from tools.dsp.rf_demod import analyze_rf_signal


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results")
ABLATION_JSON = os.path.join(OUTPUT_DIR, "ablation_experiments.json")
ABLATION_MD = os.path.join(OUTPUT_DIR, "ablation_experiments.md")


def _collect_prediction_rows(analysis_kwargs):
    rows = []
    for bin_path, json_path in _iter_samples():
        labels = _load_label(json_path)
        prediction = json.loads(analyze_rf_signal(bin_path, **analysis_kwargs))
        channels = prediction.get("multi_channel", {}).get("channels", {})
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
                "report": "",
            })
    return rows


def _metrics_map(metric_rows):
    return {row["指标"]: row["数值"] for row in metric_rows}


def _collect_report_rows(report_mode, max_samples=10):
    report_rows = []
    statuses = []
    for index, (bin_path, json_path) in enumerate(_iter_samples()):
        if index >= max_samples:
            break
        labels = _load_label(json_path)
        result = process_file_with_agent(
            bin_path,
            analysis_kwargs={"center_mode": "auto", "presence_detection": True},
            report_mode=report_mode,
        )
        statuses.append(result.get("llm_status", "unknown"))
        report = result.get("final_report", "")
        channels = result.get("tool_result", {}).get("multi_channel", {}).get("channels", {})
        sample_id = labels["sample_id"]
        for ch_key in CHANNELS:
            truth = labels.get("channels", {}).get(ch_key, {})
            pred = channels.get(ch_key, {})
            features = pred.get("features") or {}
            report_rows.append({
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
    return report_rows, statuses


def _compute_report_metrics(rows):
    reports_by_sample = {}
    for row in rows:
        reports_by_sample.setdefault(row["sample_id"], row["report"])

    completeness_scores = [
        _safe_div(
            sum(1 for section in REQUIRED_REPORT_SECTIONS if section in report),
            len(REQUIRED_REPORT_SECTIONS),
        )
        for report in reports_by_sample.values()
    ]
    completeness = _safe_div(sum(completeness_scores), len(completeness_scores))

    hallucination = _safe_div(
        sum(
            1
            for sample_id, report in reports_by_sample.items()
            if _has_report_hallucination(sample_id, report, rows)
        ),
        len(reports_by_sample),
    )

    usefulness_scores = [_estimate_usefulness(report) for report in reports_by_sample.values()]
    usefulness = _safe_div(sum(usefulness_scores), len(usefulness_scores))

    return {
        "Report Completeness": round(completeness, 4),
        "Hallucination Rate": round(hallucination, 4),
        "Usefulness (heuristic)": round(usefulness, 4),
    }


def _estimate_usefulness(report):
    """启发式可用性分数，不作为正式论文指标，仅用于消融对比。"""
    score = 0
    if len(report) >= 160:
        score += 1
    if "建议" in report:
        score += 1
    if any(name in report for name in ("音频传感", "光强传感", "温度传感")):
        score += 1
    if any(term in report for term in ("环境事件判断", "结论", "多通道关联分析")):
        score += 1
    return score / 4.0


def run_ablation():
    frequency_variants = {
        "Baseline A: legacy 频点": {"center_mode": "legacy", "presence_detection": True},
        "Proposed: auto 频点": {"center_mode": "auto", "presence_detection": True},
    }
    frequency_results = []
    for name, analysis_kwargs in frequency_variants.items():
        metrics = _metrics_map(_compute_metrics(_collect_prediction_rows(analysis_kwargs)))
        frequency_results.append({
            "variant": name,
            "Presence F1": metrics["Presence F1"],
            "Trend Accuracy": metrics["Trend Accuracy"],
            "Token Accuracy": metrics["Token Accuracy"],
        })

    detection_variants = {
        "Baseline B: 无通道检测": {"center_mode": "auto", "presence_detection": False},
        "Proposed: 有通道检测": {"center_mode": "auto", "presence_detection": True},
    }
    detection_results = []
    for name, analysis_kwargs in detection_variants.items():
        metrics = _metrics_map(_compute_metrics(_collect_prediction_rows(analysis_kwargs)))
        detection_results.append({
            "variant": name,
            "Presence F1": metrics["Presence F1"],
            "No-signal FAR": metrics["No-signal FAR"],
            "Trend Accuracy": metrics["Trend Accuracy"],
        })

    rule_only_rows, rule_statuses = _collect_report_rows("rule_only")
    agent_rows, agent_statuses = _collect_report_rows("agent")
    rule_metrics = _compute_report_metrics(rule_only_rows)
    agent_metrics = _compute_report_metrics(agent_rows)

    report_results = [
        {
            "variant": "Baseline C: Rule-only",
            **rule_metrics,
            "llm_status": ",".join(sorted(set(rule_statuses))),
        },
        {
            "variant": "Proposed: Agent",
            **agent_metrics,
            "llm_status": ",".join(sorted(set(agent_statuses))),
        },
    ]

    return {
        "frequency_ablation": frequency_results,
        "detection_ablation": detection_results,
        "report_ablation": report_results,
    }


def _write_outputs(result):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(ABLATION_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    lines = [
        "# Baseline 与消融实验结果",
        "",
        "## 1. 频点消融",
        "",
        "| 方案 | Presence F1 | Trend Accuracy | Token Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in result["frequency_ablation"]:
        lines.append(
            f"| {row['variant']} | {row['Presence F1']:.4f} | {row['Trend Accuracy']:.4f} | {row['Token Accuracy']:.4f} |"
        )

    lines.extend([
        "",
        "## 2. 通道检测消融",
        "",
        "| 方案 | Presence F1 | No-signal FAR | Trend Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ])
    for row in result["detection_ablation"]:
        lines.append(
            f"| {row['variant']} | {row['Presence F1']:.4f} | {row['No-signal FAR']:.4f} | {row['Trend Accuracy']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. 报告消融",
        "",
        "| 方案 | Report Completeness | Hallucination Rate | Usefulness (heuristic) | LLM 状态 |",
        "| --- | ---: | ---: | ---: | --- |",
    ])
    for row in result["report_ablation"]:
        lines.append(
            f"| {row['variant']} | {row['Report Completeness']:.4f} | {row['Hallucination Rate']:.4f} | {row['Usefulness (heuristic)']:.4f} | {row['llm_status']} |"
        )

    agent_row = result["report_ablation"][1]
    if agent_row["llm_status"] != "success":
        lines.extend([
            "",
            "> 说明：当前 Agent 报告实验未获取到可用 LLM 响应，系统自动回退为本地兜底报告，因此 Rule-only 与 Agent 数值可能一致。",
        ])

    with open(ABLATION_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    result = run_ablation()
    _write_outputs(result)
    print(f"Wrote {ABLATION_JSON}")
    print(f"Wrote {ABLATION_MD}")


if __name__ == "__main__":
    main()
