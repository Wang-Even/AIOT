"""统一语义编码器入口 — 组合特征提取、物理解释、语义翻译、多通道融合。"""

import numpy as np

from tools.semantic_encoder.feature_extractor import extract_features
from tools.semantic_encoder.physical_mapper import interpret_features
from tools.semantic_encoder.semantic_translator import generate_token
from tools.semantic_encoder.channel_fuser import fuse_channels


class SemanticEncoder:
    """
    统一语义编码器（对应设计文档第 6.2 节接口）。

    将频率时序数据编码为结构化语义 Token，作为 LLM Agent 的输入。
    """

    def encode_single_channel(self, freq_series: np.ndarray,
                              fs: float,
                              sensor_meta: dict) -> dict:
        """
        编码单通道频率时序数据 → 结构化语义 Token。

        Args:
            freq_series: 频率时序 (Hz)，一维 numpy array
            fs: 采样率 (Hz)
            sensor_meta: {"channel_id": "ch1", "sensor_type": "microphone"}

        Returns:
            {
                "token": "<sensor: ..., Frequency: ..., Trend: ...>",
                "features": {...},           # 原始数值特征（调试用）
                "interpretation": {...},     # 物理解释（调试用）
            }
        """
        channel_id = sensor_meta.get("channel_id", "ch1")
        sensor_type = sensor_meta.get("sensor_type", "unknown")

        # Step 1: 特征提取
        features = extract_features(freq_series, fs, sensor_type, channel_id)

        # Step 2: 物理解释
        interpretation = interpret_features(features)

        # Step 3: 语义翻译 → Token
        token = generate_token(features, interpretation)

        return {
            "token": token,
            "features": features,
            "interpretation": interpretation,
        }

    def encode_multi_channel(self, encoded_channels: list[dict],
                             no_data_channels: list[dict] | None = None) -> str:
        """
        多通道融合：将多个通道的编码结果合并为完整语义报告。

        Args:
            encoded_channels: encode_single_channel 的返回值列表
            no_data_channels: 未接入传感器的通道信息列表（兜底数据）

        Returns:
            多通道语义报告（Token + 跨通道分析 + 信号质量 + 未接入通道提示）
        """
        return fuse_channels(encoded_channels, no_data_channels)

    def to_prompt_context(self, report: str) -> str:
        """
        将语义报告格式化为 LLM Prompt 上下文。

        Args:
            report: encode_multi_channel 或 encode_single_channel 的输出

        Returns:
            可直接插入 LLM 对话的上下文字符串
        """
        return (
            "以下是从射频信号中提取的语义感知数据，\n"
            "请根据这些信息进行分析和推理：\n\n"
            f"{report}"
        )
