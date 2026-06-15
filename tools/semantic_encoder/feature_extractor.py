"""特征提取层 — 从频率时序数据中提取统计、趋势、波动、周期性等特征。"""

import numpy as np
from scipy import stats


def extract_features(freq_series: np.ndarray, fs: float,
                     sensor_type: str = "",
                     channel_id: str = "ch1") -> dict:
    """
    从频率时序中提取多维特征。

    Args:
        freq_series: 频率时序数据 (Hz)，一维 numpy array
        fs: 频率时序的采样率 (Hz)
        sensor_type: 传感器类型（用于麦克风专用判定）
        channel_id: 通道标识

    Returns:
        包含所有提取特征的字典
    """
    freq_series = np.asarray(freq_series, dtype=np.float64)
    n = len(freq_series)
    if n < 2:
        return _empty_features(channel_id, sensor_type)

    duration = n / fs
    freq_mean = np.mean(freq_series)
    freq_std = np.std(freq_series)
    freq_min = np.min(freq_series)
    freq_max = np.max(freq_series)
    freq_range = freq_max - freq_min

    # --- 趋势特征 ---
    periodicity_detected, dominant_period = _detect_periodicity(freq_series, fs)
    trend_direction, drift_rate = _detect_trend(
        freq_series, fs, freq_std,
        periodicity_detected, dominant_period,
    )
    drift_total = freq_series[-1] - freq_series[0]

    # --- 波动特征 ---
    variance = float(np.var(freq_series))

    # --- 信号质量 ---
    snr_db = _estimate_snr(freq_series)
    continuity = _assess_continuity(freq_series)
    outlier_count = _count_outliers(freq_series)

    return {
        "channel_id": channel_id,
        "sensor_type": sensor_type,
        "freq_mean_hz": float(freq_mean),
        "freq_std_hz": float(freq_std),
        "freq_min_hz": float(freq_min),
        "freq_max_hz": float(freq_max),
        "freq_range_hz": float(freq_range),
        "trend_direction": trend_direction,
        "drift_rate_hz_per_s": float(drift_rate),
        "drift_total_hz": float(drift_total),
        "variance": variance,
        "periodicity_detected": periodicity_detected,
        "dominant_period_s": float(dominant_period) if dominant_period else None,
        "snr_estimate_db": float(snr_db) if snr_db is not None else None,
        "continuity": continuity,
        "outlier_count": int(outlier_count),
        "duration_s": float(duration),
        "sample_count": n,
    }


def _detect_trend(freq_series: np.ndarray, fs: float, freq_std: float,
                  periodicity_detected: bool = False,
                  dominant_period: float | None = None) -> tuple[str, float]:
    """判定频率趋势：rising / falling / stable / oscillating / modulated。"""
    n = len(freq_series)
    x = np.arange(n) / fs  # 时间轴 (s)
    duration = n / fs
    freq_mean = np.mean(freq_series)

    # 线性回归
    slope, _, _, _, _ = stats.linregress(x, freq_series)
    drift_rate = slope  # Hz/s

    total_drift_from_slope = abs(slope) * duration

    # 高频周期性调制优先于微弱线性斜率，避免音频调制被误判为缓慢漂移。
    if (periodicity_detected and dominant_period is not None and
            dominant_period < 0.1 and
            total_drift_from_slope < max(freq_std * 4, 1000.0)):
        return "modulated", drift_rate

    # 先判断是否有显著的单调趋势
    SLOPE_THRESHOLD = max(abs(freq_mean) * 0.0001, 50.0)

    if abs(slope) > SLOPE_THRESHOLD:
        if slope > 0:
            return "rising", drift_rate
        else:
            return "falling", drift_rate

    # 无显著单调趋势 → 使用已计算的周期性结果
    if periodicity_detected and dominant_period is not None:
        return "oscillating", drift_rate

    # 检查是否为大范围高频波动（麦克风调制特征）
    if (total_drift_from_slope < freq_std * 2 and
            freq_std > freq_mean * 0.005 and
            freq_std > 500):
        return "modulated", drift_rate

    # 最后判定为稳定
    return "stable", drift_rate


def _detect_periodicity(freq_series: np.ndarray, fs: float) -> tuple[bool, float | None]:
    """检测频率序列中是否存在周期性波动。"""
    n = len(freq_series)
    if n < 16:
        return False, None

    # 去均值
    centered = freq_series - np.mean(freq_series)
    std = np.std(centered)
    if std < 1e-10:
        return False, None

    # FFT
    fft_vals = np.fft.rfft(centered)
    fft_freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    # 排除 DC 分量
    if len(fft_vals) > 1:
        fft_vals[0] = 0

    peak_idx = np.argmax(np.abs(fft_vals))
    peak_mag = np.abs(fft_vals[peak_idx])
    total_energy = np.sum(np.abs(fft_vals) ** 2)

    # 峰值能量占比 > 30% 认为存在周期性
    if total_energy > 0 and peak_mag ** 2 / total_energy > 0.3:
        peak_freq = fft_freqs[peak_idx]
        if peak_freq > 0:
            return True, 1.0 / peak_freq

    return False, None


def _estimate_snr(freq_series: np.ndarray) -> float | None:
    """估计信噪比 (dB)。用信号功率 / 噪声功率的比值估算。"""
    n = len(freq_series)
    if n < 4:
        return None

    # 信号功率（方差）
    signal_power = np.var(freq_series)
    if signal_power < 1e-10:
        return None

    # 噪声功率：高频分量的方差（相邻差分的一半方差）
    diff = np.diff(freq_series)
    noise_power = np.var(diff) / 2.0
    if noise_power < 1e-10:
        return 40.0  # 非常高

    snr = signal_power / noise_power
    return 10 * np.log10(snr)


def _assess_continuity(freq_series: np.ndarray) -> str:
    """评估信号连续性。"""
    n = len(freq_series)
    if n < 4:
        return "fragmented"

    diff = np.diff(freq_series)
    std_diff = np.std(diff)
    if std_diff < 1e-10:
        return "good"

    # 大跳变占比
    large_jumps = np.sum(np.abs(diff) > 3 * std_diff)
    ratio = large_jumps / n

    if ratio < 0.01:
        return "good"
    elif ratio < 0.05:
        return "fragmented"
    else:
        return "lost"


def _count_outliers(freq_series: np.ndarray) -> int:
    """统计异常跳变次数（相邻差分超过 3σ）。"""
    if len(freq_series) < 2:
        return 0
    diff = np.diff(freq_series)
    std_diff = np.std(diff)
    if std_diff < 1e-10:
        return 0
    return int(np.sum(np.abs(diff) > 3 * std_diff))


def _empty_features(channel_id: str, sensor_type: str) -> dict:
    """数据不足时返回空特征。"""
    return {
        "channel_id": channel_id,
        "sensor_type": sensor_type,
        "freq_mean_hz": 0.0,
        "freq_std_hz": 0.0,
        "freq_min_hz": 0.0,
        "freq_max_hz": 0.0,
        "freq_range_hz": 0.0,
        "trend_direction": "stable",
        "drift_rate_hz_per_s": 0.0,
        "drift_total_hz": 0.0,
        "variance": 0.0,
        "periodicity_detected": False,
        "dominant_period_s": None,
        "snr_estimate_db": None,
        "continuity": "lost",
        "outlier_count": 0,
        "duration_s": 0.0,
        "sample_count": 0,
    }
