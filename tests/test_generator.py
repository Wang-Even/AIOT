"""Tests for tools.simulation.generator — synthetic IQ data generation."""

import json
import os
import tempfile

import numpy as np
import pytest

from tools.simulation.generator import (
    EVENT_TYPES,
    _ALL_CHANNELS,
    make_delta_f,
    synthesize_sample,
    generate_and_save,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def t_short():
    """Short time axis: 1000 samples at 2 MHz = 0.5 ms."""
    return np.arange(1000) / 2_000_000


@pytest.fixture
def basic_channel_events():
    """Single-channel stable event."""
    return {"ch1_audio": "stable", "ch2_light": "no_signal", "ch3_temp": "no_signal"}


# ---------------------------------------------------------------------------
# make_delta_f tests
# ---------------------------------------------------------------------------

class TestMakeDeltaF:
    """Tests for delta_f generation from event types."""

    def test_stable_returns_zeros(self, t_short):
        result = make_delta_f("stable", t_short)
        assert np.all(result == 0.0)
        assert result.shape == t_short.shape

    def test_rising_positive_slope(self, t_short):
        result = make_delta_f("rising", t_short)
        assert result[-1] > result[0]
        assert np.isclose(result[-1], 1000 * t_short[-1], rtol=1e-3)

    def test_rising_custom_k(self, t_short):
        result = make_delta_f("rising", t_short, k=500.0)
        assert np.isclose(result[-1], 500 * t_short[-1], rtol=1e-3)

    def test_falling_negative_slope(self, t_short):
        result = make_delta_f("falling", t_short)
        assert result[-1] < result[0]
        assert np.isclose(result[-1], -3000 * t_short[-1], rtol=1e-3)

    def test_falling_custom_k(self, t_short):
        result = make_delta_f("falling", t_short, k=5000.0)
        assert np.isclose(result[-1], -5000 * t_short[-1], rtol=1e-3)

    def test_modulated_sinusoidal(self):
        # Use at least 2 cycles of 300Hz (2/300 ≈ 6.67ms)
        t = np.arange(int(2e6 * 0.01)) / 2e6
        result = make_delta_f("modulated", t)
        # Should oscillate around zero
        assert np.max(result) > 500
        assert np.min(result) < -500
        # Close to full amplitude across full cycles
        assert np.isclose(np.max(result), 1000.0, rtol=0.05)
        assert np.isclose(np.min(result), -1000.0, rtol=0.05)

    def test_modulated_custom_params(self, t_short):
        result = make_delta_f("modulated", t_short, A=500.0, f_mod=100.0)
        assert np.max(result) <= 500.0 + 1e-6

    def test_step_jump_at_t0(self):
        t = np.linspace(0, 0.001, 2000)
        result = make_delta_f("step", t, t0=0.0005, delta_f=3000.0)
        assert np.all(result[t < 0.0005] == 0.0)
        assert np.all(result[t >= 0.0005] == 3000.0)

    def test_step_default_params(self):
        t = np.linspace(0, 1.0, 1000)
        result = make_delta_f("step", t)
        assert np.all(result[t < 0.25] == 0.0)
        assert np.all(result[t >= 0.25] == 3000.0)

    def test_unknown_event_raises(self, t_short):
        with pytest.raises(ValueError, match="Unknown event_type"):
            make_delta_f("invalid_type", t_short)


# ---------------------------------------------------------------------------
# synthesize_sample tests
# ---------------------------------------------------------------------------

class TestSynthesizeSample:
    """Tests for the core synthesis pipeline."""

    def test_output_raw_shape(self, basic_channel_events):
        duration_s = 0.1
        raw, labels = synthesize_sample(
            basic_channel_events, duration_s=duration_s, seed=42
        )
        expected_len = int(2_000_000 * duration_s) * 2
        assert raw.shape == (expected_len,)
        assert raw.dtype == np.float32

    def test_valid_complex_when_reshaped(self, basic_channel_events):
        raw, _ = synthesize_sample(basic_channel_events, duration_s=0.05, seed=42)
        x = raw[0::2] + 1j * raw[1::2]
        assert x.dtype == np.complex64
        assert len(x) == len(raw) // 2
        assert np.mean(np.abs(x)) > 0

    def test_labels_structure(self, basic_channel_events):
        _, labels = synthesize_sample(basic_channel_events, duration_s=0.05, seed=42)
        assert labels["generator"] == "backscatter_equivalent_baseband_v1"
        assert labels["fs"] == 2_000_000
        assert labels["duration_s"] == 0.05
        assert labels["tx_freq_hz"] == 920_000_000
        assert labels["rx_freq_hz"] == 921_000_000
        assert "snr_db" in labels
        assert "channels" in labels

    def test_no_signal_channel_label(self):
        raw, labels = synthesize_sample(
            {"ch1_audio": "no_signal"}, duration_s=0.05, seed=42,
        )
        assert labels["channels"]["ch1_audio"]["present"] is False
        assert labels["channels"]["ch1_audio"]["expected_status"] == "no_signal"

    def test_present_channel_has_delta_info(self):
        _, labels = synthesize_sample(
            {"ch1_audio": "modulated"}, duration_s=0.05, seed=42,
        )
        ch1 = labels["channels"]["ch1_audio"]
        assert ch1["present"] is True
        assert ch1["expected_trend"] == "modulated"
        assert "delta_f_min_hz" in ch1
        assert "delta_f_max_hz" in ch1

    def test_modulated_delta_f_range(self):
        _, labels = synthesize_sample(
            {"ch1_audio": "modulated"}, duration_s=0.1, seed=42,
        )
        ch1 = labels["channels"]["ch1_audio"]
        assert -1050 <= ch1["delta_f_min_hz"] <= -950
        assert 950 <= ch1["delta_f_max_hz"] <= 1050

    def test_seed_reproducibility(self):
        events = {"ch1_audio": "modulated"}
        raw1, labels1 = synthesize_sample(events, duration_s=0.05, seed=123)
        raw2, labels2 = synthesize_sample(events, duration_s=0.05, seed=123)
        assert np.array_equal(raw1, raw2)
        assert labels1 == labels2

    def test_different_seeds_different_output(self):
        events = {"ch1_audio": "modulated"}
        raw1, _ = synthesize_sample(events, duration_s=0.05, seed=1)
        raw2, _ = synthesize_sample(events, duration_s=0.05, seed=2)
        assert not np.array_equal(raw1, raw2)

    def test_snr_affects_noise_level(self):
        events = {"ch1_audio": "stable"}

        def noise_std(snr):
            raw, _ = synthesize_sample(events, duration_s=0.1, snr_db=snr, seed=42)
            x = raw[0::2] + 1j * raw[1::2]
            x_smooth = np.convolve(x, np.ones(1000) / 1000, mode="same")
            noise = x - x_smooth
            return np.std(np.abs(noise))

        std_high = noise_std(30)
        std_low = noise_std(0)
        assert std_low > std_high * 3

    def test_all_event_types_generate(self):
        for evt in EVENT_TYPES:
            if evt == "no_signal":
                continue
            raw, labels = synthesize_sample(
                {"ch1_audio": evt}, duration_s=0.05, seed=42
            )
            assert labels["channels"]["ch1_audio"]["expected_trend"] == evt
            assert np.any(raw != 0)

    def test_unknown_channel_raises(self):
        with pytest.raises(ValueError, match="Unknown channel"):
            synthesize_sample({"ch_nonexistent": "stable"}, duration_s=0.05)

    def test_unknown_event_raises(self):
        with pytest.raises(ValueError, match="Unknown event_type"):
            synthesize_sample({"ch1_audio": "invalid_type"}, duration_s=0.05)

    def test_baseband_center_calculation(self):
        _, labels = synthesize_sample(
            {"ch1_audio": "stable"}, duration_s=0.05, seed=42
        )
        ch1 = labels["channels"]["ch1_audio"]
        expected_bb = 920_000_000 + 230_000 - 921_000_000  # -770 kHz
        assert ch1["baseband_center_hz"] == expected_bb


# ---------------------------------------------------------------------------
# generate_and_save tests
# ---------------------------------------------------------------------------

class TestGenerateAndSave:
    """Tests for file output."""

    def test_creates_bin_and_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path, json_path = generate_and_save(
                {"ch1_audio": "modulated"},
                output_dir=tmpdir,
                sample_id="test_sample",
                duration_s=0.01,
                seed=42,
            )
            assert os.path.isfile(bin_path)
            assert os.path.isfile(json_path)

    def test_bin_readback_valid(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path, _ = generate_and_save(
                {"ch1_audio": "stable"},
                output_dir=tmpdir,
                sample_id="readback_test",
                duration_s=0.05,
                snr_db=30,
                seed=42,
            )
            raw_read = np.fromfile(bin_path, dtype=np.float32)
            x = raw_read[0::2] + 1j * raw_read[1::2]
            assert len(x) == int(2_000_000 * 0.05)

    def test_json_contains_sample_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _, json_path = generate_and_save(
                {"ch1_audio": "rising"},
                output_dir=tmpdir,
                sample_id="S6_test_snr20",
                duration_s=0.01,
                seed=42,
            )
            with open(json_path, "r") as f:
                data = json.load(f)
            assert data["sample_id"] == "S6_test_snr20"


# ---------------------------------------------------------------------------
# Channel mapping validation
# ---------------------------------------------------------------------------

class TestChannelMapping:
    """Verify _ALL_CHANNELS consistency with configs.settings."""

    def test_all_channels_have_required_keys(self):
        for ch_id, ch_cfg in _ALL_CHANNELS.items():
            assert "f_sub" in ch_cfg
            assert "amp" in ch_cfg
            assert "baseband_center" in ch_cfg

    def test_ch1_audio_amp_is_1(self):
        assert _ALL_CHANNELS["ch1_audio"]["amp"] == 1.0

    def test_baseband_centers_are_negative(self):
        for ch_cfg in _ALL_CHANNELS.values():
            assert ch_cfg["baseband_center"] < 0
