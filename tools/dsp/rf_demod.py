import numpy as np
import scipy.signal as signal
import scipy.io.wavfile as wavfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import json
import time

try:
    import whisper
except Exception:
    whisper = None

from configs.settings import (
    SAMPLE_RATE, TX_FREQ, RX_FREQ, LO_OFFSET, AUDIO_SAMPLE_RATE,
    CHANNEL_DEFS, get_enabled_channels, WHISPER_MODEL_SIZE,
)
from tools.semantic_encoder import SemanticEncoder

# --- Whisper 延迟加载，避免无 ASR 依赖时阻塞系统启动 ---
asr_model = None

# --- 全局初始化语义编码器 ---
print("[System] 正在初始化语义编码器...")
semantic_encoder = SemanticEncoder()

# --- 滤波器缓存（避免重复设计滤波器）---
_filter_cache = {}


def _get_lp_key(cutoff, fs, order):
    """生成低通滤波器缓存的键。"""
    return (round(cutoff), int(fs), order)


def design_lowpass_filter(cutoff, fs, order=128):
    """
    为信道解调设计低通 FIR 滤波器（firwin 窗函数法）。
    混频到基带后只需用低通滤波提取信道带宽。
    """
    key = _get_lp_key(cutoff, fs, order)
    if key in _filter_cache:
        return _filter_cache[key]

    nyquist = fs / 2.0
    # firwin 的 cutoff 设为通带边缘，加上过渡带余量
    trans_margin = 10e3  # 10 kHz 过渡带余量
    normalized_cutoff = (cutoff + trans_margin) / nyquist
    normalized_cutoff = min(normalized_cutoff, 0.99)

    taps = signal.firwin(order + 1, normalized_cutoff, window='hamming')
    _filter_cache[key] = taps
    return taps


def demodulate_channel(vec, fs, center_freq, bandwidth, audio_output=False, audio_fs=32000):
    """
    对单个通道进行 FM 解调。

    Args:
        vec: 复基带信号 (numpy complex array)
        fs: 采样率 (Hz)
        center_freq: 目标子载波中心频率 (Hz)
        bandwidth: 信道带宽 (Hz) — 半带宽用作低通截止频率
        audio_output: 是否输出音频文件
        audio_fs: 音频输出采样率

    Returns:
        {
            "freq_series": np.ndarray,  # 瞬时频率序列 (Hz)
            "audio": np.ndarray | None, # 音频数据 (int16)
        }
    """
    t = np.arange(1, len(vec) + 1) / fs

    # Step 1: 数字下变频 — 将目标子载波移到基带 (0 Hz)
    downconverted = vec * np.exp(-1j * 2 * np.pi * center_freq * t)

    # Step 2: 低通滤波 — 用半带宽作为截止频率，提取信道内容
    cutoff = bandwidth / 2.0
    taps = design_lowpass_filter(cutoff, fs, order=128)
    filtered = signal.lfilter(taps, 1, downconverted)

    # Step 3: FM 鉴频 — 相邻样本相位差
    dphi = np.angle(filtered[1:] * np.conj(filtered[:-1]))

    # Step 4: 相位差 → 瞬时频率 (Hz)
    freq_series = dphi * fs / (2 * np.pi)

    # Step 5: （可选）生成音频输出
    audio_data = None
    if audio_output:
        # 低通滤波保留音频频段
        sos_audio = signal.butter(4, audio_fs, 'low', fs=fs, output='sos')
        baseband_wave = signal.sosfilt(sos_audio, dphi)
        audio_float = signal.resample_poly(baseband_wave, up=2, down=int(fs / audio_fs * 2))

        # 归一化到 int16
        max_abs = np.max(np.abs(audio_float))
        if max_abs > 0:
            audio_float = audio_float / max_abs
        audio_data = (audio_float * 32767).astype(np.int16)

    return {
        "freq_series": freq_series,
        "audio": audio_data,
    }


def generate_spectrogram_image(data, fs, output_path, channels=None):
    """
    绘制并保存语谱图。
    channels: 可选的通道定义列表，用于在图上标注各频段位置。
    """
    plt.figure(figsize=(12, 7))

    Pxx, freqs, bins, im = plt.specgram(
        data, NFFT=1024, Fs=fs, noverlap=512,
        cmap='viridis', scale='dB', vmin=-120
    )

    plt.title(f"RF Spectrogram (Fs={fs/1e6:.1f} MHz)")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.colorbar(label='Magnitude (dB)')

    # 标注启用的通道频段
    if channels:
        colors = ['red', 'orange', 'green', 'cyan', 'magenta']
        for idx, ch_def in enumerate(channels):
            if not ch_def["enabled"]:
                continue
            color = colors[idx % len(colors)]
            low = ch_def["band_low"] - LO_OFFSET
            high = ch_def["band_high"] - LO_OFFSET
            center = ch_def["subcarrier_center"] - LO_OFFSET
            label = ch_def["channel_id"]
            plt.axhline(y=low, color=color, linestyle='--', alpha=0.4)
            plt.axhline(y=high, color=color, linestyle='--', alpha=0.4)
            plt.axhline(y=center, color=color, linestyle='-', alpha=0.6,
                        label=f'{label} ({low/1e3:.0f}-{high/1e3:.0f} kHz)')
        plt.legend(loc='upper right', fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[Plot] 频谱图已保存: {output_path}")


def _empty_channel_result(ch_def):
    """为未启用的通道生成兜底结果。"""
    return {
        "status": "no_data",
        "channel_id": ch_def["channel_id"],
        "sensor_type": ch_def["sensor_type"],
        "display_name": ch_def["display_name"],
        "message": f"该通道 ({ch_def['display_name']}) 目前未接入传感器数据",
        "token": (
            f"<sensor: {ch_def['display_name']}, "
            f"Status: 未接入, "
            f"Message: 该感知模块目前缺失传感器输入，无有效数据>"
        ),
        "features": None,
        "interpretation": None,
        "audio_path": None,
    }


def _no_signal_channel_result(ch_def, presence):
    """为频段内未检测到有效回波的通道生成兜底结果。"""
    snr_margin = presence.get("snr_margin_db")
    margin_text = f"{snr_margin:.1f}dB" if snr_margin is not None else "未知"
    return {
        "status": "no_signal",
        "channel_id": ch_def["channel_id"],
        "sensor_type": ch_def["sensor_type"],
        "display_name": ch_def["display_name"],
        "message": f"该通道频段内未检测到有效反向散射信号，峰值裕量 {margin_text}",
        "token": (
            f"<sensor: {ch_def['display_name']}, "
            f"Status: 无有效信号, "
            f"Message: 通道频段内未检测到可靠回波>"
        ),
        "features": None,
        "interpretation": None,
        "audio_path": None,
        "presence": presence,
    }


def _resolve_center_frequency(ch_def, center_mode="auto"):
    """解析当前实验模式下的通道中心频率。"""
    if center_mode == "legacy":
        return ch_def["subcarrier_center"]
    return ch_def["subcarrier_center"] - LO_OFFSET


def _estimate_channel_presence(vec, fs, ch_def, threshold_db=15.0, center_mode="auto"):
    """基于频谱峰值相对噪声底的裕量估计通道是否存在。"""
    n = min(len(vec), 262144)
    if n < 1024:
        return {
            "present": False,
            "snr_margin_db": None,
            "peak_db": None,
            "noise_floor_db": None,
            "baseband_center_hz": _resolve_center_frequency(ch_def, center_mode),
        }

    segment = vec[:n]
    window = np.hamming(n)
    spectrum = np.fft.fftshift(np.fft.fft(segment * window))
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
    psd_db = 20 * np.log10(np.abs(spectrum) + 1e-12)

    center = _resolve_center_frequency(ch_def, center_mode)
    half_bw = ch_def["bandwidth"] / 2.0
    band_mask = (freqs >= center - half_bw) & (freqs <= center + half_bw)
    if not np.any(band_mask):
        return {
            "present": False,
            "snr_margin_db": None,
            "peak_db": None,
            "noise_floor_db": None,
            "baseband_center_hz": center,
        }

    peak_db = float(np.max(psd_db[band_mask]))
    noise_floor_db = float(np.median(psd_db))
    margin_db = peak_db - noise_floor_db

    return {
        "present": margin_db >= threshold_db,
        "snr_margin_db": float(margin_db),
        "peak_db": peak_db,
        "noise_floor_db": noise_floor_db,
        "baseband_center_hz": float(center),
        "threshold_db": threshold_db,
    }


def _get_asr_model():
    """按需加载 Whisper；依赖不存在或版本不兼容时返回 None。"""
    global asr_model
    if asr_model is not None:
        return asr_model
    if whisper is None or not hasattr(whisper, "load_model"):
        print("[ASR] Whisper load_model 不可用，跳过语音识别")
        return None
    try:
        print("[System] 正在加载 Whisper 模型...")
        asr_model = whisper.load_model(WHISPER_MODEL_SIZE)
        return asr_model
    except Exception as e:
        print(f"[ASR] Whisper 模型加载失败: {e}")
        return None


def process_multi_channel(file_path, center_mode="auto", presence_detection=True):
    """
    多通道并行解调 + 语义编码。

    对输入 RF 信号文件中的所有启用通道进行 FM 解调，
    提取瞬时频率序列后送入语义编码器，
    未启用的通道生成兜底空数据 token。

    Returns:
        dict: 包含所有通道结果的统一输出
    """
    fs = SAMPLE_RATE
    channels = CHANNEL_DEFS
    enabled = get_enabled_channels()

    print(f"[DSP] 开始多通道解调处理: {file_path}")
    t_start = time.time()

    result = {
        "status": "success",
        "file_processed": file_path,
        "channels": {},
        "spectrogram_path": None,
        "multi_channel_report": "",
    }

    # 1. 读取 I/Q 数据
    if not os.path.exists(file_path):
        result["status"] = "error"
        result["message"] = "文件不存在"
        return result

    raw = np.fromfile(file_path, dtype=np.float32)
    vec = raw[0::2] + 1j * raw[1::2]
    print(f"[DSP] 读取 I/Q 数据: {len(vec)} 样本, {len(vec)/fs:.2f} 秒")

    # 2. 生成频谱图
    image_path = file_path.replace('.bin', '_spec.png')
    plot_data = vec[:int(fs * 0.5)] if len(vec) > fs * 0.5 else vec
    generate_spectrogram_image(plot_data, fs, image_path, channels=list(channels.values()))
    result["spectrogram_path"] = image_path

    all_encoded = []  # 收集所有启用通道的语义编码结果

    # 3. 逐个通道解调
    for ch_key, ch_def in channels.items():
        print(f"\n[DSP] 处理通道 {ch_key} ({ch_def['display_name']})...", flush=True)

        if not ch_def["enabled"]:
            # 兜底：未启用的通道
            print(f"[DSP] 通道 {ch_key} 未启用，生成兜底数据")
            result["channels"][ch_key] = _empty_channel_result(ch_def)
            continue

        presence = _estimate_channel_presence(vec, fs, ch_def, center_mode=center_mode)
        if presence_detection and not presence["present"]:
            print(f"[DSP] 通道 {ch_key} 未检测到有效信号")
            result["channels"][ch_key] = _no_signal_channel_result(ch_def, presence)
            continue

        # FM 解调
        baseband_center = _resolve_center_frequency(ch_def, center_mode)
        demod = demodulate_channel(
            vec, fs,
            center_freq=baseband_center,
            bandwidth=ch_def["bandwidth"],
            audio_output=ch_def["audio_output"],
            audio_fs=AUDIO_SAMPLE_RATE,
        )

        freq_series = demod["freq_series"]

        # 降采样到语义编码器需要的 1 kHz
        SEMANTIC_FS = 1000.0
        decim_factor = max(1, int(fs / SEMANTIC_FS))
        if decim_factor > 1:
            freq_downsampled = signal.decimate(freq_series, decim_factor, ftype='fir')
        else:
            freq_downsampled = freq_series

        # 语义编码
        print(f"[Semantic] 正在编码通道 {ch_key} 的语义 Token...", flush=True)
        encoded = semantic_encoder.encode_single_channel(
            freq_series=freq_downsampled,
            fs=SEMANTIC_FS,
            sensor_meta={
                "channel_id": ch_def["channel_id"],
                "sensor_type": ch_def["sensor_type"],
            },
        )

        channel_result = {
            "status": "success",
            "channel_id": ch_def["channel_id"],
            "sensor_type": ch_def["sensor_type"],
            "display_name": ch_def["display_name"],
            "subcarrier_center": ch_def["subcarrier_center"],
            "baseband_center": baseband_center,
            "band_low": ch_def["band_low"],
            "band_high": ch_def["band_high"],
            "token": encoded["token"],
            "features": encoded["features"],
            "interpretation": encoded["interpretation"],
            "audio_path": None,
            "presence": presence,
            "center_mode": center_mode,
            "presence_detection": presence_detection,
        }

        # 音频输出（仅麦克风通道）
        if demod["audio"] is not None:
            audio_path = file_path.replace('.bin', f'_{ch_def["channel_id"]}.wav')
            wavfile.write(audio_path, AUDIO_SAMPLE_RATE, demod["audio"])
            channel_result["audio_path"] = audio_path
            print(f"[Audio] 音频已保存: {audio_path}")

        result["channels"][ch_key] = channel_result
        all_encoded.append(encoded)

    # 4. 多通道融合
    no_data_list = [r for r in result["channels"].values()
                    if r.get("status") == "no_data"]
    if all_encoded or no_data_list:
        multi_report = semantic_encoder.encode_multi_channel(
            all_encoded, no_data_channels=no_data_list
        )
        result["multi_channel_report"] = multi_report
        print(f"\n[Semantic] 多通道融合报告:\n{multi_report}")

    elapsed = time.time() - t_start
    result["processing_time_s"] = round(elapsed, 2)
    print(f"\n[DSP] 多通道处理完成，耗时 {elapsed:.2f} 秒")

    return result


# === 向后兼容接口 ===

def analyze_rf_signal(file_path, center_mode="auto", presence_detection=True):
    """
    统一接口：输入 bin 文件路径，输出 JSON。
    （保持与旧版本兼容，内部调用多通道解调器）
    """
    result = process_multi_channel(
        file_path,
        center_mode=center_mode,
        presence_detection=presence_detection,
    )

    # 提取音频通道（ch1_audio）作为主结果
    audio_ch = result["channels"].get("ch1_audio", {})
    audio_path = audio_ch.get("audio_path")
    audio_token = audio_ch.get("token", "")
    audio_features = audio_ch.get("features")
    audio_interp = audio_ch.get("interpretation")

    # 从多通道报告中生成 Whisper 语音识别（如果音频通道有音频）
    speech_content = ""
    sound_event = "Static Noise"
    model = _get_asr_model() if audio_path and os.path.exists(audio_path) else None
    if model is not None:
        print(f"[ASR] 正在识别语音: {audio_path}")
        try:
            res_whisper = model.transcribe(audio_path, fp16=False)
            speech_content = res_whisper.get("text", "")
            sound_event = "Speech" if len(speech_content) > 2 else "Static Noise"
        except Exception as e:
            print(f"[ASR] 语音识别失败: {e}")

    # 构建兼容旧格式的返回 JSON
    # 收集多通道信息用于 UI 展示
    mc_channels = {}
    for ch_key, ch_info in result["channels"].items():
        mc_channels[ch_key] = {
            "status": ch_info["status"],
            "channel_id": ch_info.get("channel_id", ""),
            "display_name": ch_info.get("display_name", ch_key),
            "token": ch_info.get("token", ""),
            "message": ch_info.get("message", ""),
            "features": ch_info.get("features"),
            "interpretation": ch_info.get("interpretation"),
            "presence": ch_info.get("presence"),
        }

    status_counts = {}
    for ch_info in mc_channels.values():
        status = ch_info.get("status", "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1

    return json.dumps({
        "status": result["status"],
        "file_processed": file_path,
        "processing_time_s": result.get("processing_time_s"),
        "paths": {
            "audio": audio_path,
            "image": result.get("spectrogram_path"),
        },
        "perception": {
            "speech_content": speech_content,
            "sound_event_top": sound_event,
        },
        "semantic_encoding": {
            "token": audio_token,
            "features": audio_features,
            "interpretation": audio_interp,
        },
        # === 多通道字段 ===
        "multi_channel": {
            "report": result.get("multi_channel_report", ""),
            "channels": mc_channels,
            "status_counts": status_counts,
        },
        "ablation": {
            "center_mode": center_mode,
            "presence_detection": presence_detection,
        },
        "message": "多通道解调、绘图、语义编码与识别均完成",
    }, ensure_ascii=False)
