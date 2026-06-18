import streamlit as st
import os
import time
from agent.core import process_file_with_agent
from configs.settings import TEMP_UPLOAD_DIR

# --- 页面配置 ---
st.set_page_config(
    page_title="AIoT 射频感知分析台",
    page_icon="📡",
    layout="wide"
)

# --- CSS 美化 (可选) ---
# --- CSS 美化 (核心修改) ---
st.markdown("""
<style>
    /* 定义报告卡片的样式 */
    .report-card {
        background-color: #FFFFFF; /* 强制背景为纯白 */
        color: #333333;            /* 强制文字为深灰 */
        padding: 25px;
        border-radius: 12px;       /* 圆角 */
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1), 0 1px 3px rgba(0, 0, 0, 0.08); /* 柔和阴影 */
        border-left: 6px solid #4CAF50; /* 左侧绿色装饰条，代表"健康/正常" */
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        margin-top: 10px;
    }

    /* 针对报告中的标题进行美化 */
    .report-card h1, .report-card h2, .report-card h3 {
        color: #2c3e50 !important; /* 标题颜色更深 */
        margin-top: 20px;
        margin-bottom: 10px;
        border-bottom: 1px solid #eee; /* 标题下划线 */
        padding-bottom: 5px;
    }

    /* 针对列表项的美化 */
    .report-card ul, .report-card ol {
        margin-left: 20px;
        color: #444;
    }
    
    .report-card li {
        margin-bottom: 8px; /* 增加列表行间距，更易读 */
    }

    /* 强调文字 */
    .report-card strong {
        color: #d32f2f; /* 重点文字用深红色 */
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# --- 侧边栏 ---
with st.sidebar:
    st.header("⚙️ 系统状态")
    st.info("Whisper 模型: 按需加载")
    st.success("DSP 引擎: 就绪")
    st.info("当前采样率: 2 MHz")
    st.markdown("---")
    st.markdown("**说明**: 请上传 `.bin` 格式的原始射频数据。")

# --- 主界面 ---
st.title("📡 AIoT 射频多模态感知 Agent")
st.markdown("### 基于反向散射(Backscatter)的 语音/环境 联合分析系统")

# 1. 文件上传区
uploaded_file = st.file_uploader("拖拽或点击上传 RF 信号文件 (.bin)", type=["bin"])

if uploaded_file is not None:
    # --- 保存文件到本地 ---
    # Streamlit 的文件在内存中，我们需要把它存到硬盘让 DSP 脚本读取
    save_dir = TEMP_UPLOAD_DIR
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    file_path = os.path.join(save_dir, uploaded_file.name)
    
    # 避免重复写入
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.toast(f"文件已加载: {uploaded_file.name}", icon="✅")

    # --- 分析按钮 ---
    col1, col2 = st.columns([1, 4])
    with col1:
        start_btn = st.button("🚀 开始智能分析", type="primary", use_container_width=True)

    if start_btn:
        with st.status("AI Agent 正在工作中...", expanded=True) as status:
            st.write("📥 正在读取文件...")
            time.sleep(0.5)
            
            # === 调用 Agent ===
            result = process_file_with_agent(file_path)
            
            if result.get("status") == "error":
                st.error(f"发生错误: {result.get('error')}")
                status.update(label="分析失败", state="error")
            else:
                # 显示日志
                for log in result["logs"]:
                    st.write(f"🤖 {log}")
                    time.sleep(0.2) # 模拟一点延迟感
                
                status.update(label="分析完成!", state="complete")

        # === 结果展示区 ===
        st.divider()
        
        # 布局：左边是多模态数据，右边是 AI 报告
        left_col, right_col = st.columns([1, 1])
        
        tool_res = result.get("tool_result")
        
        with left_col:
            st.subheader("📊 物理层感知数据")
            
            if tool_res:
                status_counts = tool_res.get("multi_channel", {}).get("status_counts", {})
                s1, s2, s3 = st.columns(3)
                s1.metric("success", status_counts.get("success", 0))
                s2.metric("no_signal", status_counts.get("no_signal", 0))
                s3.metric("no_data", status_counts.get("no_data", 0))

                # 1. 展示图片
                img_path = tool_res.get("paths", {}).get("image")
                if img_path and os.path.exists(img_path):
                    st.image(img_path, caption="RF 频谱图 (Spectrogram)", use_container_width=True)
                
                # 2. 展示音频播放器
                audio_path = tool_res.get("paths", {}).get("audio")
                if audio_path and os.path.exists(audio_path):
                    st.markdown("**🎧 解调音频试听:**")
                    st.audio(audio_path, format="audio/wav")
                
                # 3. 关键指标卡片
                m1, m2 = st.columns(2)
                perception = tool_res.get("perception", {})
                m1.metric("识别到的语音", perception.get("speech_content") or "无")
                m2.metric("环境事件标签", perception.get("sound_event_top", "Unknown"))

                st.markdown("**通道状态**")
                channels = tool_res.get("multi_channel", {}).get("channels", {})
                status_rows = []
                for ch_key, ch_info in channels.items():
                    features = ch_info.get("features") or {}
                    status_rows.append({
                        "通道": ch_info.get("display_name", ch_key),
                        "状态": ch_info.get("status", "unknown"),
                        "趋势": features.get("trend_direction", "-"),
                        "质量": features.get("continuity", "-"),
                        "SNR(dB)": features.get("snr_estimate_db", "-"),
                    })
                if status_rows:
                    st.dataframe(status_rows, use_container_width=True, hide_index=True)

                with st.expander("查看 Token"):
                    for ch_key, ch_info in channels.items():
                        st.markdown(f"**{ch_info.get('display_name', ch_key)}**")
                        st.code(ch_info.get("token", "无 token"), language="text")
            else:
                st.warning("未能获取感知数据")

        with right_col:
            st.subheader("🧠 Agent 诊断报告")
            llm_status = result.get("llm_status", "unknown")
            if llm_status.startswith("fallback"):
                st.warning(f"LLM 不可用，当前显示本地兜底报告: {llm_status}")
            elif llm_status == "success":
                st.success("LLM 报告生成成功")
            
            # 获取原始 Markdown 报告
            report_content_md = result.get("final_report", "无报告生成")
            
            # --- 方案 A: 如果你安装了 markdown 库 (推荐，渲染最完美) ---
            import markdown
            html_content = markdown.markdown(report_content_md)
            
            st.markdown(f"""
            <div class="report-card">
                {html_content}
            </div>
            """, unsafe_allow_html=True)
            
            # JSON 调试信息
            st.write("") # 空一行
            with st.expander("查看原始 JSON 数据"):
                st.json(result)
