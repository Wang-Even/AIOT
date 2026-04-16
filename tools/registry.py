"""
工具注册表：集中管理 Agent 可调用的工具 schema。
后续扩展新工具（如 RAG 检索、多传感器分析等）只需在此文件中添加。
"""

TOOL_ANALYZE_RF = {
    "type": "function",
    "function": {
        "name": "analyze_rf_signal",
        "description": (
            "全能多通道射频分析工具。输入RF信号文件路径，执行以下操作："
            "1. 绘制信号频谱图(Spectrogram)并标注所有通道频段 "
            "2. 对所有启用的传感器通道进行并行FM解调 "
            "3. 语音识别(Whisper) — 从音频通道提取 "
            "4. 语义编码：从每个通道的瞬时频率提取结构化语义Token "
            "5. 多通道融合：生成跨通道联合感知报告（含共模分析、天气模式识别） "
            "6. 未接入的通道自动生成兜底提示 "
            "返回包含图片路径、语音文本、各通道语义Token和多通道融合报告的JSON。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "原始RF信号文件的路径 (例如: test.bin)",
                }
            },
            "required": ["file_path"],
        },
    },
}


def get_all_tools():
    """返回当前注册的所有工具列表"""
    return [TOOL_ANALYZE_RF]
