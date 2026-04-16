import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM 配置 ---
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-plus")

# --- DSP 参数 ---
SAMPLE_RATE = 2e6           # SDR 采样率 (Hz)
TX_FREQ = 920e6             # 发射频率 (Hz)
RX_FREQ = 921e6             # 接收频率 (Hz)
LO_OFFSET = RX_FREQ - TX_FREQ  # 本振频偏 = 1 MHz
AUDIO_SAMPLE_RATE = 32000   # 音频输出采样率 (Hz)

# --- 多通道频段规划 ---
# 每个通道定义：子载波中心频率、频段范围、传感器类型、显示名称
# 频带设计基于保护带 ≥ 30kHz 原则，避免相邻信道干扰
CHANNEL_DEFS = {
    "ch1_audio": {
        "channel_id": "ch1_audio",
        "subcarrier_center": 230e3,   # 中心频率 230 kHz
        "band_low": 200e3,            # 频段下限
        "band_high": 260e3,           # 频段上限
        "bandwidth": 60e3,            # 带宽 60 kHz
        "sensor_type": "microphone",
        "display_name": "音频传感",
        "enabled": True,              # 是否启用
        "fm_deviation": 20e3,         # FM 最大频偏 ±20 kHz
        "audio_output": True,         # 是否输出音频文件
    },
    "ch2_light": {
        "channel_id": "ch2_light",
        "subcarrier_center": 325e3,
        "band_low": 300e3,
        "band_high": 350e3,
        "bandwidth": 50e3,
        "sensor_type": "photoresistor",
        "display_name": "光强传感",
        "enabled": True,
        "fm_deviation": 25e3,
        "audio_output": False,
    },
    "ch3_temp": {
        "channel_id": "ch3_temp",
        "subcarrier_center": 400e3,
        "band_low": 380e3,
        "band_high": 420e3,
        "bandwidth": 40e3,
        "sensor_type": "thermistor",
        "display_name": "温度传感",
        "enabled": True,
        "fm_deviation": 20e3,
        "audio_output": False,
    },
    "ch4_humidity": {
        "channel_id": "ch4_humidity",
        "subcarrier_center": 500e3,
        "band_low": 480e3,
        "band_high": 520e3,
        "bandwidth": 40e3,
        "sensor_type": "humidity",
        "display_name": "湿度传感",
        "enabled": False,             # 预留通道，默认关闭
        "fm_deviation": 20e3,
        "audio_output": False,
    },
    "ch5_pressure": {
        "channel_id": "ch5_pressure",
        "subcarrier_center": 580e3,
        "band_low": 560e3,
        "band_high": 600e3,
        "bandwidth": 40e3,
        "sensor_type": "pressure",
        "display_name": "气压传感",
        "enabled": False,             # 预留通道，默认关闭
        "fm_deviation": 20e3,
        "audio_output": False,
    },
}

# 获取所有启用的通道
def get_enabled_channels():
    return {k: v for k, v in CHANNEL_DEFS.items() if v["enabled"]}

# 向后兼容：保留旧配置项
SUBCARRIER_FREQ = CHANNEL_DEFS["ch1_audio"]["subcarrier_center"]
TARGET_CENTER_FREQ = SUBCARRIER_FREQ - LO_OFFSET  # 基带中心频率 (-0.75 MHz)

# --- Whisper 配置 ---
WHISPER_MODEL_SIZE = "base"

# --- 路径配置 ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TEMP_UPLOAD_DIR = os.path.join(PROJECT_ROOT, "temp_uploads")
PROMPTS_DIR = os.path.join(PROJECT_ROOT, "agent", "prompts")
