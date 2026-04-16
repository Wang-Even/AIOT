import json
import os
from openai import OpenAI

from configs.settings import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, PROMPTS_DIR
from tools.registry import get_all_tools
from tools.dsp.rf_demod import analyze_rf_signal

# 初始化 LLM 客户端
client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

# 加载 System Prompt
_prompt_path = os.path.join(PROMPTS_DIR, "system.txt")
with open(_prompt_path, "r", encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()

# 工具函数映射表
TOOL_DISPATCH = {
    "analyze_rf_signal": analyze_rf_signal,
}


def process_file_with_agent(file_path):
    """
    核心函数：接收文件路径，驱动 Agent 完成多通道分析，返回结果字典。
    供 Streamlit 前端调用。
    """
    filename = os.path.basename(file_path)
    user_query = (
        f"分析一下 '{filename}' 这个文件中的多通道射频信号。"
        f"告诉我每个传感器的状态，有没有人说话，环境有没有异常？"
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    logs = []
    final_data = {
        "status": "success",
        "logs": logs,
        "tool_result": None,
        "final_report": "",
    }

    # --- 第一轮：LLM 思考，决定是否调用工具 ---
    try:
        logs.append("正在请求大模型进行初步分析...")
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            tools=get_all_tools(),
            tool_choice="auto",
        )
    except Exception as e:
        return {"status": "error", "error": str(e)}

    msg = response.choices[0].message

    # --- 第二轮：执行工具调用 + 生成最终报告 ---
    if msg.tool_calls:
        tool_call = msg.tool_calls[0]
        func_name = tool_call.function.name
        logs.append(f"模型决定调用工具: {func_name}")

        # 分发到对应工具函数
        tool_func = TOOL_DISPATCH.get(func_name)
        if tool_func:
            logs.append("正在执行多通道 DSP 解调与语义编码 (这可能需要几秒钟)...")
            tool_json_str = tool_func(file_path)

            tool_res = json.loads(tool_json_str)
            final_data["tool_result"] = tool_res

            # 回填给 LLM 做最终总结
            messages.append(msg)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": func_name,
                "content": tool_json_str,
            })

            logs.append("正在生成最终诊断报告...")
            final_res = client.chat.completions.create(
                model=LLM_MODEL, messages=messages
            )
            final_data["final_report"] = final_res.choices[0].message.content
        else:
            final_data["final_report"] = f"未知工具: {func_name}"
    else:
        final_data["final_report"] = msg.content

    return final_data
