import numpy as np
import scipy.signal as signal
import scipy.io.wavfile as wavfile
import matplotlib.pyplot as plt
import os
import json
import whisper

from configs.settings import (
    SAMPLE_RATE, TX_FREQ, RX_FREQ, AUDIO_SAMPLE_RATE,
    SUBCARRIER_FREQ, TARGET_CENTER_FREQ, WHISPER_MODEL_SIZE,
)

# --- 全局加载模型 ---
print("[System] 正在加载 Whisper 模型...")
asr_model = whisper.load_model(WHISPER_MODEL_SIZE)


def generate_spectrogram_image(data, fs, output_path, target_freq=-0.75e6):
    """绘制并保存语谱图，用于视觉分析"""
    plt.figure(figsize=(10, 6))

    Pxx, freqs, bins, im = plt.specgram(
        data, NFFT=1024, Fs=fs, noverlap=512,
        cmap='viridis', scale='dB', vmin=-120
    )

    locs, labels = plt.yticks()
    plt.yticks(locs, [f'{loc/1e6:.2f}' for loc in locs])

    plt.title(f"RF Spectrogram (Fs={fs/1e6} MHz)")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (MHz)")
    plt.colorbar(label='Magnitude (dB)')

    plt.axhline(y=target_freq, color='r', linestyle='--', alpha=0.6, label='Target Signal')
    plt.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[Plot] 频谱图已保存: {output_path}")


def analyze_rf_signal(file_path):
    """
    统一接口：输入 bin 文件路径，输出 JSON
    (包含 语音文本, 环境标签, 音频路径, 图片路径)
    """
    fs = SAMPLE_RATE
    f_cen = TARGET_CENTER_FREQ
    audio_fs = AUDIO_SAMPLE_RATE

    print(f"[DSP] 开始全流程处理: {file_path}")

    try:
        if not os.path.exists(file_path):
            return json.dumps({"status": "error", "message": "文件不存在"})

        # 1. 读取 I/Q 数据
        raw = np.fromfile(file_path, dtype=np.float32)
        vec = raw[0::2] + 1j * raw[1::2]

        # [Step A] 生成频谱图
        image_path = file_path.replace('.bin', '_spec.png')
        plot_data = vec[:int(fs * 0.5)] if len(vec) > fs * 0.5 else vec
        generate_spectrogram_image(plot_data, fs, image_path, target_freq=-0.75e6)

        # [Step B] FM 解调 → 音频
        t_wave = np.arange(1, len(vec) + 1) / fs
        convert_wave = vec * np.exp(1j * 2 * np.pi * -f_cen * t_wave)
        sos = signal.butter(4, 60e3, 'low', fs=fs, output='sos')
        baseband_wave = signal.sosfilt(sos, convert_wave)

        term1 = baseband_wave[:-1]
        term2 = np.conj(baseband_wave[1:])
        dphi = np.angle(term1 * term2)

        sos_audio = signal.butter(4, audio_fs, 'low', fs=fs, output='sos')
        baseband_wave2 = signal.sosfilt(sos_audio, dphi)
        my_sound = signal.resample_poly(baseband_wave2, up=2, down=125)  # 2M -> 32k

        max_abs = np.max(np.abs(my_sound))
        normalized_sound = my_sound / max_abs if max_abs > 0 else my_sound
        audio_int16 = (normalized_sound * 32767).astype(np.int16)

        audio_path = file_path.replace('.bin', '_demod.wav')
        wavfile.write(audio_path, audio_fs, audio_int16)

        # [Step C] AI 感知 (Whisper + 模拟AST)
        print("[ASR] 正在识别语音...")
        res_whisper = asr_model.transcribe(audio_path, fp16=False)
        text_content = res_whisper["text"]

        # TODO: 替换为真实 AST 模型
        simulated_event = "Speech" if len(text_content) > 2 else "Static Noise"

        # [Step D] 返回统一结果
        return json.dumps({
            "status": "success",
            "file_processed": file_path,
            "paths": {
                "audio": audio_path,
                "image": image_path,
            },
            "perception": {
                "speech_content": text_content,
                "sound_event_top": simulated_event,
            },
            "message": "解调、绘图与识别均完成",
        })

    except Exception as e:
        print(f"[Error] {e}")
        return json.dumps({"status": "error", "message": str(e)})
