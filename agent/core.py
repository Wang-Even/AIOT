import json
import os
from openai import OpenAI

from configs.settings import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, PROMPTS_DIR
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


def _has_usable_llm_key():
    """判断当前 .env 是否包含可用的大模型 Key。"""
    if not LLM_API_KEY:
        return False
    placeholder_markers = ("你的密钥", "your", "replace", "填入")
    return not any(marker in LLM_API_KEY.lower() for marker in placeholder_markers)


def _format_channel_line(name, info):
    status = info.get("status", "unknown")
    if status == "success":
        features = info.get("features") or {}
        trend = features.get("trend_direction", "unknown")
        snr = features.get("snr_estimate_db")
        snr_text = f"，SNR {snr:.1f}dB" if snr is not None else ""
        return f"- {name}: success，趋势 {trend}{snr_text}"
    if status == "no_signal":
        return f"- {name}: no_signal，{info.get('message', '未检测到有效信号')}"
    if status == "no_data":
        return f"- {name}: no_data，{info.get('message', '未接入传感器数据')}"
    return f"- {name}: {status}"


def build_local_fallback_report(tool_res):
    """在 LLM 不可用时生成可演示的本地诊断报告。"""
    perception = tool_res.get("perception", {})
    multi_channel = tool_res.get("multi_channel", {})
    channels = multi_channel.get("channels", {})
    status_counts = multi_channel.get("status_counts", {})

    speech = perception.get("speech_content") or "未识别到明确语音内容"
    sound_event = perception.get("sound_event_top") or "Unknown"
    report = multi_channel.get("report") or "未生成多通道融合报告"

    success_count = status_counts.get("success", 0)
    no_signal_count = status_counts.get("no_signal", 0)
    no_data_count = status_counts.get("no_data", 0)

    channel_lines = [
        _format_channel_line(info.get("display_name", ch_key), info)
        for ch_key, info in channels.items()
    ]
    token_lines = [
        f"- {info.get('display_name', ch_key)}: {info.get('token', '无 token')}"
        for ch_key, info in channels.items()
    ]

    if success_count > 0:
        event_judgement = "检测到至少一个有效传感通道，环境事件判断以 success 通道的趋势和 token 为准。"
    elif no_signal_count > 0:
        event_judgement = "当前文件主要表现为 no_signal，未检测到可靠反向散射回波。"
    else:
        event_judgement = "当前数据不足，无法形成可靠环境事件判断。"

    return "\n".join([
        "# 本地兜底诊断报告",
        "",
        "## 语音内容",
        f"- {speech}",
        f"- 环境声事件: {sound_event}",
        "",
        "## 各传感器状态",
        *(channel_lines or ["- 无通道结果"]),
        "",
        "## Token 摘要",
        *(token_lines or ["- 无 token"]),
        "",
        "## 多通道关联分析",
        report,
        "",
        "## 环境事件判断",
        f"- {event_judgement}",
        "",
        "## 信号质量评估",
        f"- success: {success_count}",
        f"- no_signal: {no_signal_count}",
        f"- no_data: {no_data_count}",
        "",
        "## 建议",
        "- 若需要更完整自然语言推理，请在 `.env` 中配置有效 `LLM_API_KEY`。",
        "- 若出现 no_signal，请检查上传文件是否包含对应通道频段或提高采样链路信噪比。",
    ])


def generate_report_from_tool_result(tool_res, user_query, report_mode="auto"):
    """基于工具结果生成报告，支持 rule_only / agent / auto。"""
    fallback_report = build_local_fallback_report(tool_res)

    if report_mode == "rule_only":
        return {
            "final_report": fallback_report,
            "llm_status": "rule_only",
        }

    if report_mode not in ("auto", "agent"):
        raise ValueError(f"Unknown report_mode: {report_mode}")

    if not _has_usable_llm_key():
        return {
            "final_report": fallback_report,
            "llm_status": "fallback_no_key",
        }

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
        {
            "role": "user",
            "content": (
                "以下是本地 DSP 与语义编码得到的 JSON。"
                "请生成 Markdown 诊断报告，必须忠实于 JSON，不要编造不存在的传感器数据。\n\n"
                f"```json\n{json.dumps(tool_res, ensure_ascii=False, indent=2)}\n```"
            ),
        },
    ]

    try:
        final_res = client.chat.completions.create(model=LLM_MODEL, messages=messages)
        return {
            "final_report": final_res.choices[0].message.content,
            "llm_status": "success",
        }
    except Exception as e:
        return {
            "final_report": fallback_report,
            "llm_status": f"fallback_error:{e}",
        }


def process_file_with_agent(file_path, analysis_kwargs=None, report_mode="auto"):
    """
    核心函数：接收文件路径，驱动 Agent 完成多通道分析，返回结果字典。
    供 Streamlit 前端调用。
    """
    filename = os.path.basename(file_path)
    user_query = (
        f"分析一下 '{filename}' 这个文件中的多通道射频信号。"
        f"告诉我每个传感器的状态，有没有人说话，环境有没有异常？"
    )

    logs = []
    final_data = {
        "status": "success",
        "logs": logs,
        "tool_result": None,
        "final_report": "",
        "llm_status": "not_called",
    }
    analysis_kwargs = analysis_kwargs or {}

    # --- 第一阶段：本地 DSP 与语义编码，保证 Demo 不依赖 LLM ---
    try:
        logs.append("正在执行多通道 DSP 解调与语义编码...")
        tool_json_str = analyze_rf_signal(file_path, **analysis_kwargs)
        tool_res = json.loads(tool_json_str)
        final_data["tool_result"] = tool_res
    except Exception as e:
        return {"status": "error", "error": str(e)}

    if report_mode == "rule_only":
        logs.append("按 Rule-only 模式生成本地兜底报告。")
    else:
        logs.append("正在生成最终诊断报告...")

    report_res = generate_report_from_tool_result(
        final_data["tool_result"],
        user_query,
        report_mode=report_mode,
    )
    final_data["final_report"] = report_res["final_report"]
    final_data["llm_status"] = report_res["llm_status"]

    return final_data
