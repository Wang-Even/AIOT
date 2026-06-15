"""
tools/simulation — 合成 IQ 数据生成模块

按"语义事件 → VCO/FM → 反向散射等效基带 → SDR IQ"逆流程生成合成数据，
输出 I/Q 交替 float32 .bin 文件和配套 ground truth .json 标签。

Usage:
    from tools.simulation.generator import synthesize_sample, generate_and_save
    from tools.simulation.validator import validate_spectrum, plot_spectrum
"""

from tools.simulation.generator import (
    make_delta_f,
    synthesize_sample,
    generate_and_save,
    EVENT_TYPES,
)

__all__ = [
    "make_delta_f",
    "synthesize_sample",
    "generate_and_save",
    "EVENT_TYPES",
]
