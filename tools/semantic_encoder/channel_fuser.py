"""多通道融合层 — 跨通道关联分析与联合语义报告生成。"""

import numpy as np


def fuse_channels(encoded_channels: list[dict],
                  no_data_channels: list[dict] | None = None) -> str:
    """
    将多个通道的编码结果合并为完整的语义报告。

    Args:
        encoded_channels: 每个元素是 encode_single_channel 的返回值，
                          包含 {"token": str, "features": dict, "interpretation": dict}
        no_data_channels: 未接入传感器的通道信息列表（兜底数据）

    Returns:
        多通道语义报告（Token + 跨通道分析 + 信号质量）
    """
    if not encoded_channels and not no_data_channels:
        return "<无通道数据>"

    lines = ["========== 语义感知报告 ==========", ""]

    # 有数据的通道
    if encoded_channels:
        lines.append("[Token]")
        for enc in encoded_channels:
            lines.append(enc["token"])
        lines.append("")

        # 跨通道分析
        cross_analysis = _analyze_cross_channel(encoded_channels)
        if cross_analysis:
            lines.append("[跨通道分析]")
            lines.append(cross_analysis)
            lines.append("")

        lines.append("[信号质量]")
        lines.append(_summarize_quality(encoded_channels))
    else:
        lines.append("[Token]")
        lines.append("所有通道均无数据")
        lines.append("")

    # 未接入的通道（兜底信息）
    if no_data_channels:
        lines.append("")
        lines.append("[未接入通道]")
        for ch in no_data_channels:
            name = ch.get("display_name", ch.get("channel_id", "未知"))
            msg = ch.get("message", "无数据")
            lines.append(f"- {name}: {msg}")

    lines.append("")
    lines.append("================================")
    return "\n".join(lines)


def _analyze_cross_channel(encoded_channels: list[dict]) -> str:
    """跨通道关联分析。"""
    parts = []

    # 1. 共模漂移检测：多个通道同时出现缓慢漂移
    slow_drift_channels = []
    for enc in encoded_channels:
        features = enc["features"]
        interp = enc["interpretation"]
        if interp.get("needs_drift_compensation", False):
            slow_drift_channels.append(
                interp["display_name"]
            )

    if len(slow_drift_channels) >= 2:
        names = "、".join(slow_drift_channels)
        parts.append(
            f"{names} 同时出现缓慢漂移，疑似环境温度变化引起的共模温漂"
        )

    # 2. 通道相关性（基于趋势方向）
    trends = []
    for enc in encoded_channels:
        name = enc["interpretation"]["display_name"]
        trend = enc["features"]["trend_direction"]
        if trend not in ("stable",):
            trends.append((name, trend))

    if len(trends) >= 2:
        # 简单规则：光强下降 + 湿度上升 → 阴雨天模式
        trend_map = dict(trends)
        if ("光强传感" in trend_map and trend_map["光强传感"] == "falling" and
                "湿度传感" in trend_map and trend_map["湿度传感"] == "rising"):
            parts.append("光强(下降) + 湿度(上升) 同时发生，符合阴雨天气模式")

        # 光强下降 + 温度下降 → 环境温度变化
        if ("光强传感" in trend_map and trend_map["光强传感"] == "falling" and
                "温度传感" in trend_map and trend_map["温度传感"] == "falling"):
            parts.append("光强与温度同时下降，可能为环境整体变暗变冷")

    if not parts:
        parts.append("各通道变化模式相对独立，未发现明显关联")

    return "；".join(parts) + "。"


def _summarize_quality(encoded_channels: list[dict]) -> str:
    """汇总所有通道的信号质量。"""
    snr_values = []
    qualities = []

    for enc in encoded_channels:
        features = enc["features"]
        snr = features.get("snr_estimate_db")
        if snr is not None:
            snr_values.append(snr)
        qualities.append(features["continuity"])

    if snr_values:
        avg_snr = np.mean(snr_values)
        return f"平均 SNR {avg_snr:.1f}dB"

    return ", ".join(qualities)
