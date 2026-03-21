"""
工具注册表：集中管理 Agent 可调用的工具 schema。
后续扩展新工具（如 RAG 检索、多传感器分析等）只需在此文件中添加。
"""

TOOL_ANALYZE_RF = {
    "type": "function",
    "function": {
        "name": "analyze_rf_signal",
        "description": (
            "全能射频分析工具。输入RF信号文件路径，执行以下操作："
            "1.绘制信号频谱图(Spectrogram) "
            "2.解调并识别语音(Whisper) "
            "3.分析环境事件。"
            "返回包含图片路径、文本和事件标签的JSON。"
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
