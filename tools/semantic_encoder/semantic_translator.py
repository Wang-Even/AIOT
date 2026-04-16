"""语义翻译层 — 将特征和物理解释组合为结构化语义 Token。"""

from tools.semantic_encoder.physical_mapper import DRIFT_THRESHOLD

# 趋势描述翻译表
TREND_TRANSLATION = {
    "rising": "上升",
    "falling": "下降",
    "stable": "稳定",
    "oscillating": "周期性波动",
    "modulated": "调制活跃",
}


def generate_token(features: dict, interpretation: dict) -> str:
    """
    将数值特征和物理解释组合为结构化语义 Token。

    输出格式示例:
        <sensor: 音频传感, Frequency: 235kHz, Range: 230-245kHz,
         Trend: 调制活跃, Quality: good, SNR: 18.5dB, Outliers: 3,
         Interpretation: 检测到声波振动，环境声源活跃>
    """
    parts = [
        f"sensor: {interpretation['display_name']}",
        f"Frequency: {features['freq_mean_hz'] / 1000:.0f}kHz",
        f"Range: {features['freq_min_hz'] / 1000:.0f}-{features['freq_max_hz'] / 1000:.0f}kHz",
        f"Trend: {translate_trend(features['trend_direction'], features)}",
    ]

    # 漂移信息
    drift_total = features["drift_total_hz"]
    drift_rate = features["drift_rate_hz_per_s"]
    if abs(drift_total) > DRIFT_THRESHOLD:
        parts.append(
            f"Drift: {drift_total / 1000:+.0f}kHz "
            f"({drift_rate / 1000:+.1f}kHz/s)"
        )

    # 信号质量
    parts.append(f"Quality: {features['continuity']}")
    if features["snr_estimate_db"] is not None:
        parts.append(f"SNR: {features['snr_estimate_db']:.1f}dB")
    if features["outlier_count"] > 0:
        parts.append(f"Outliers: {features['outlier_count']}")

    # 物理解释
    interp = interpretation.get("physical_interpretation")
    if interp:
        parts.append(f"Interpretation: {interp}")

    # 漂移警告
    warning = interpretation.get("warning")
    if warning:
        parts.append(f"Warning: {warning}")

    return f"<{', '.join(parts)}>"


def translate_trend(trend_enum: str, features: dict | None = None) -> str:
    """
    将内部趋势枚举翻译为 Token 中的中文描述。

    对于 rising/falling，根据漂移速率进一步细分为"快速"或"缓慢"。
    """
    base = TREND_TRANSLATION.get(trend_enum, trend_enum)

    if trend_enum not in ("rising", "falling"):
        return base

    # 根据漂移速率判断快慢
    if features is not None:
        drift_rate = abs(features.get("drift_rate_hz_per_s", 0))
        # 漂移速率 > 2kHz/s 认为是快速
        if drift_rate > 2000:
            return "快速" + base
        elif drift_rate > 200:
            return base  # 中等速度，不加修饰
        else:
            return "缓慢" + base

    return base
