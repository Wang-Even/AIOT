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
AUDIO_SAMPLE_RATE = 32000   # 音频输出采样率 (Hz)
SUBCARRIER_FREQ = 0.5 * (230e3 + 270e3)  # 副载波中心频率
TARGET_CENTER_FREQ = SUBCARRIER_FREQ + (RX_FREQ - TX_FREQ)  # 基带中心频率 (-0.75 MHz)

# --- Whisper 配置 ---
WHISPER_MODEL_SIZE = "base"

# --- 路径配置 ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TEMP_UPLOAD_DIR = os.path.join(PROJECT_ROOT, "temp_uploads")
PROMPTS_DIR = os.path.join(PROJECT_ROOT, "agent", "prompts")
