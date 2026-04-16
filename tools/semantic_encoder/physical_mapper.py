"""物理解释层 — 将数值特征翻译为物理含义。"""

from tools.semantic_encoder.sensor_registry import get_sensor_info

# 漂移阈值：超过此值 (Hz) 认为存在显著漂移
DRIFT_THRESHOLD = 500.0

# 快速漂移阈值 (Hz/s)：超过此值认为是快速变化
RAPID_DRIFT_RATE = 2000.0


def interpret_features(features: dict) -> dict:
    """
    根据特征字典和传感器类型，生成物理解释。

    Args:
        features: feature_extractor.extract_features 的输出

    Returns:
        {
            "channel_id": str,
            "display_name": str,
            "physical_interpretation": str,
            "likely_cause": str,
            "needs_drift_compensation": bool,
            "warning": str | None,
        }
    """
    sensor_type = features.get("sensor_type", "")
    sensor_info = get_sensor_info(sensor_type)
    display_name = sensor_info["display_name"]
    rules = sensor_info.get("interpretation_rules", {})

    trend = features["trend_direction"]
    std = features["freq_std_hz"]
    drift_total = features["drift_total_hz"]
    drift_rate = features["drift_rate_hz_per_s"]
    freq_range = features["freq_range_hz"]
    continuity = features["continuity"]

    # --- 生成物理解释 ---
    interpretation = _build_interpretation(trend, std, freq_range,
                                           sensor_type, rules)

    # --- 判断漂移补偿需求 ---
    needs_compensation = _needs_drift_compensation(trend, drift_total,
                                                   drift_rate, sensor_type)

    # --- 生成警告 ---
    warning = _build_warning(trend, drift_rate, sensor_type, rules)

    # --- 推测原因 ---
    likely_cause = _infer_cause(trend, sensor_type, rules)

    return {
        "channel_id": features["channel_id"],
        "display_name": display_name,
        "physical_interpretation": interpretation,
        "likely_cause": likely_cause,
        "needs_drift_compensation": needs_compensation,
        "warning": warning,
    }


def _build_interpretation(trend: str, std: float, freq_range: float,
                          sensor_type: str, rules: dict) -> str:
    """构建物理解释文本。"""
    parts = []

    # 麦克风专用
    if sensor_type == "microphone":
        if trend == "modulated":
            parts.append(rules.get("freq_modulated", "检测到声波振动"))
            if std > 1000:  # 高频波动大
                parts.append(rules.get("high_variance", "环境嘈杂或有大音量声源"))
            else:
                parts.append("信号平稳")
        elif trend == "stable":
            parts.append(rules.get("stable_freq", "环境安静，无明显声源"))
        else:
            trend_cn = {"rising": "上升", "falling": "下降",
                        "oscillating": "周期性波动"}.get(trend, trend)
            parts.append(f"频率呈{trend_cn}趋势，范围 {freq_range / 1000:.1f}kHz")
        return "，".join(parts) + "。"

    # 其他传感器
    freq_range_khz = freq_range / 1000

    if trend == "stable":
        parts.append("频率基本稳定")
        if freq_range_khz < 1.0:
            parts.append(f"（波动范围 ±{std/1000:.1f}kHz）")
        return "，".join(parts) + "。"

    if trend in ("rising", "falling"):
        direction_key = f"freq_{trend}"
        desc = rules.get(direction_key)
        trend_cn = "上升" if trend == "rising" else "下降"
        if desc:
            parts.append(desc)
        else:
            parts.append(f"频率呈{trend_cn}趋势")
    elif trend == "oscillating":
        parts.append("检测到周期性波动")
    elif trend == "modulated":
        parts.append("检测到高频调制信号")

    parts.append(f"频率范围 {freq_range_khz:.1f}kHz")
    return "，".join(parts) + "。"


def _needs_drift_compensation(trend: str, drift_total: float,
                              drift_rate: float, sensor_type: str) -> bool:
    """判断是否需要温漂补偿。"""
    # 麦克风不需要
    if sensor_type == "microphone":
        return False
    # 缓慢漂移需要关注
    if abs(drift_total) > DRIFT_THRESHOLD and abs(drift_rate) < RAPID_DRIFT_RATE:
        return True
    return False


def _build_warning(trend: str, drift_rate: float, sensor_type: str,
                   rules: dict) -> str | None:
    """构建漂移警告。"""
    if sensor_type == "microphone":
        return None

    if trend == "stable":
        return None

    is_rapid = abs(drift_rate) > RAPID_DRIFT_RATE

    if sensor_type == "photoresistor":
        if is_rapid and trend == "falling":
            return rules.get("rapid_change")
        elif not is_rapid:
            return rules.get("slow_drift")
    elif sensor_type == "thermistor":
        if is_rapid:
            return rules.get("rapid_change")
        else:
            return rules.get("slow_drift")
    elif sensor_type == "humidity":
        if not is_rapid:
            return rules.get("slow_rising", "环境缓慢变化")

    return None


def _infer_cause(trend: str, sensor_type: str, rules: dict) -> str:
    """推测物理原因。"""
    if sensor_type == "microphone":
        if trend == "modulated":
            return "声源（语音或环境噪声）"
        return "无明显声源"

    sensor_name_map = {
        "photoresistor": "光照变化",
        "humidity": "湿度变化",
        "thermistor": "温度变化",
    }
    name = sensor_name_map.get(sensor_type, "未知传感器")

    if trend in ("rising", "falling"):
        return name
    elif trend == "oscillating":
        return f"周期性{name}"
    return "无明显变化"
