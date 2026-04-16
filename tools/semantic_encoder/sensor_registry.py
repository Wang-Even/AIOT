"""传感器特性注册表 — 存储各类传感器的标定数据与物理解释规则。"""

# 对应五个通道：麦克风 / 光敏电阻 / 热敏电阻 / 湿敏电容 / 气压
SENSOR_CALIBRATION = {
    "microphone": {
        "display_name": "音频传感",
        "type": "capacitive",
        "freq_range": (200e3, 260e3),   # Hz — 匹配 ch1 频段
        "physical_meaning": "声波振动导致电容变化 → 频率调制",
        "interpretation_rules": {
            "stable_freq": "环境安静，无明显声源",
            "freq_modulated": "检测到声波振动",
            "high_variance": "环境嘈杂或有大音量声源",
        }
    },
    "photoresistor": {
        "display_name": "光强传感",
        "type": "resistive",
        "freq_range": (300e3, 350e3),   # Hz — 匹配 ch2 频段
        "physical_meaning": "光照强度变化 → 电阻变化 → VCO 频率变化",
        "temp_coefficient_note": "光敏电阻阻值随温度变化，低温下阻值偏高",
        "interpretation_rules": {
            "freq_rising": "光照减弱（电阻增大导致 VCO 频率变化）",
            "freq_falling": "光照增强（电阻减小导致 VCO 频率变化）",
            "slow_drift": "可能是环境温漂，需结合温度通道判断",
            "rapid_change": "可能是真实光照事件（如开灯/关灯、云层遮挡）",
        }
    },
    "thermistor": {
        "display_name": "温度传感",
        "type": "resistive",
        "freq_range": (380e3, 420e3),   # Hz — 匹配 ch3 频段
        "physical_meaning": "温度变化 → 热敏电阻阻值变化 → VCO 频率变化",
        "temp_coefficient_note": "NTC 热敏电阻：温度升高阻值减小，频率上升",
        "interpretation_rules": {
            "freq_rising": "温度上升",
            "freq_falling": "温度下降",
            "slow_drift": "环境温度缓慢变化，可能为昼夜温漂",
            "rapid_change": "快速温度变化（如热源靠近、空调开关）",
        }
    },
    "humidity": {
        "display_name": "湿度传感",
        "type": "capacitive",
        "freq_range": (480e3, 520e3),   # Hz — 匹配 ch4 频段
        "physical_meaning": "湿度变化 → 介电常数变化 → 电容变化 → 频率变化",
        "interpretation_rules": {
            "freq_rising": "湿度下降",
            "freq_falling": "湿度上升",
            "slow_rising": "环境逐渐干燥",
            "slow_drift": "环境湿度缓慢变化",
            "rapid_change": "快速湿度变化（如喷雾、水溅）",
        }
    },
    "pressure": {
        "display_name": "气压传感",
        "type": "resistive",
        "freq_range": (560e3, 600e3),   # Hz — 匹配 ch5 频段
        "physical_meaning": "气压变化 → 压阻元件阻值变化 → VCO 频率变化",
        "interpretation_rules": {
            "freq_rising": "气压上升",
            "freq_falling": "气压下降",
            "slow_drift": "气压缓慢变化（天气系统移动）",
            "rapid_change": "快速气压变化（如风力、门窗开闭）",
        }
    },
}


def get_sensor_info(sensor_type: str) -> dict:
    """获取传感器元信息，未知类型返回基础默认值。"""
    return SENSOR_CALIBRATION.get(sensor_type, {
        "display_name": sensor_type,
        "type": "unknown",
        "freq_range": (0, 0),
        "physical_meaning": f"未知传感器类型: {sensor_type}",
        "interpretation_rules": {},
    })
