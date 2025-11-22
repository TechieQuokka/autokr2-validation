"""
Unit tests for Quality Assessor

Tests core validation functionality with synthetic audio.
"""

import unittest
import numpy as np
import soundfile as sf
from pathlib import Path
import tempfile
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.quality_assessor import QualityAssessor
from config.validation_config import ValidationConfig
from utils.audio_metrics import (
    calculate_snr,
    detect_clipping,
    analyze_spectrum,
    detect_musical_noise,
    detect_robotization,
    detect_pumping
)


class TestAudioMetrics(unittest.TestCase):
    """Test audio metrics functions."""

    def setUp(self):
        """Set up test fixtures."""
        self.sr = 44100
        self.duration = 1.0  # 1 second
        self.n_samples = int(self.sr * self.duration)

    def test_calculate_snr_clean_audio(self):
        """Test SNR calculation with clean audio (high SNR)."""
        # Generate clean sine wave
        t = np.linspace(0, self.duration, self.n_samples)
        audio = np.sin(2 * np.pi * 440 * t) * 0.5  # 440 Hz, -6dB

        snr, voice_rms, noise_rms = calculate_snr(audio, self.sr)

        # Clean audio should have high SNR
        self.assertGreater(snr, 20.0, "Clean audio should have SNR > 20dB")
        self.assertGreater(voice_rms, noise_rms, "Voice RMS should be greater than noise RMS")

    def test_calculate_snr_noisy_audio(self):
        """Test SNR calculation with noisy audio (low SNR)."""
        # Generate noisy audio
        t = np.linspace(0, self.duration, self.n_samples)
        signal = np.sin(2 * np.pi * 440 * t) * 0.3
        noise = np.random.normal(0, 0.1, self.n_samples)
        audio = signal + noise

        snr, voice_rms, noise_rms = calculate_snr(audio, self.sr)

        # Should still calculate valid SNR
        self.assertIsInstance(snr, float)
        self.assertGreater(snr, 0.0)

    def test_detect_clipping_clean(self):
        """Test clipping detection with clean audio."""
        # Generate audio without clipping
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, self.duration, self.n_samples)) * 0.8

        peak, rate, count = detect_clipping(audio)

        self.assertLess(peak, 0.99, "Peak should be less than 0.99")
        self.assertEqual(count, 0, "No samples should be clipped")
        self.assertEqual(rate, 0.0, "Clipping rate should be 0")

    def test_detect_clipping_clipped(self):
        """Test clipping detection with clipped audio."""
        # Generate clipped audio
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, self.duration, self.n_samples)) * 1.2
        audio = np.clip(audio, -1.0, 1.0)  # Hard clipping

        peak, rate, count = detect_clipping(audio)

        self.assertGreaterEqual(peak, 0.99, "Peak should be at clipping threshold")
        self.assertGreater(count, 0, "Should detect clipped samples")
        self.assertGreater(rate, 0.0, "Clipping rate should be > 0")

    def test_analyze_spectrum(self):
        """Test spectral analysis."""
        # Generate audio with specific frequency content
        t = np.linspace(0, self.duration, self.n_samples)
        # Mix of low, mid, and high frequencies
        audio = (
            np.sin(2 * np.pi * 100 * t) * 0.3 +   # Low
            np.sin(2 * np.pi * 1000 * t) * 0.5 +  # Mid
            np.sin(2 * np.pi * 5000 * t) * 0.2    # High
        )

        bands = {
            "low": (20, 200, 0.0, 1.0),
            "mid": (200, 2000, 0.0, 1.0),
            "high": (2000, 8000, 0.0, 1.0)
        }

        balance = analyze_spectrum(audio, self.sr, bands)

        # Should have energy in all bands
        self.assertIn("low", balance)
        self.assertIn("mid", balance)
        self.assertIn("high", balance)

        # Mid should have most energy
        self.assertGreater(balance["mid"], balance["low"])
        self.assertGreater(balance["mid"], balance["high"])

    def test_detect_musical_noise(self):
        """Test musical noise detection."""
        # Clean audio should have low score
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, self.duration, self.n_samples))
        score = detect_musical_noise(audio, self.sr)

        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_detect_robotization(self):
        """Test robotization detection."""
        # Natural audio should have low score
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, self.duration, self.n_samples))
        score = detect_robotization(audio, self.sr)

        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_detect_pumping(self):
        """Test pumping detection."""
        # Constant amplitude audio should have low score
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, self.duration, self.n_samples)) * 0.5
        score = detect_pumping(audio, self.sr)

        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


class TestQualityAssessor(unittest.TestCase):
    """Test QualityAssessor class."""

    def setUp(self):
        """Set up test fixtures."""
        self.sr = 44100
        self.duration = 1.0
        self.n_samples = int(self.sr * self.duration)
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up temporary files."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_test_audio(self, filename: str, audio: np.ndarray):
        """Helper to create test audio file."""
        filepath = Path(self.temp_dir) / filename
        sf.write(filepath, audio, self.sr)
        return str(filepath)

    def test_validate_clean_audio(self):
        """Test validation with clean audio."""
        # Generate clean audio
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, self.duration, self.n_samples)) * 0.7

        # Save to file
        audio_path = self._create_test_audio("clean.wav", audio)

        # Create assessor and validate
        assessor = QualityAssessor()
        result = assessor.validate(audio_path)

        # Should pass validation
        self.assertTrue(result.passed, "Clean audio should pass validation")
        self.assertGreater(result.quality_score, 50, "Quality score should be decent")
        self.assertFalse(result.clipping_detected, "No clipping should be detected")

    def test_validate_with_original(self):
        """Test validation comparing with original."""
        # Generate two identical audio files
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, self.duration, self.n_samples)) * 0.7

        original_path = self._create_test_audio("original.wav", audio)
        processed_path = self._create_test_audio("processed.wav", audio)

        # Validate
        assessor = QualityAssessor()
        result = assessor.validate(processed_path, original_path)

        # Length should match perfectly
        self.assertTrue(result.length_valid, "Length should be valid")
        self.assertLess(abs(result.duration_diff_ms), 1.0, "Duration difference should be minimal")

    def test_validate_length_mismatch(self):
        """Test validation with length mismatch."""
        # Generate original audio
        audio1 = np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, self.n_samples)) * 0.7

        # Generate processed audio with different length (>10ms difference)
        audio2 = np.sin(2 * np.pi * 440 * np.linspace(0, 1.05, int(self.n_samples * 1.05))) * 0.7

        original_path = self._create_test_audio("original.wav", audio1)
        processed_path = self._create_test_audio("processed.wav", audio2)

        # Validate
        assessor = QualityAssessor()
        result = assessor.validate(processed_path, original_path)

        # Length should be invalid
        self.assertFalse(result.length_valid, "Length should be invalid")
        self.assertFalse(result.passed, "Should fail validation due to length")

    def test_validate_clipped_audio(self):
        """Test validation with clipped audio."""
        # Generate clipped audio
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, self.duration, self.n_samples)) * 1.5
        audio = np.clip(audio, -1.0, 1.0)

        audio_path = self._create_test_audio("clipped.wav", audio)

        # Validate
        assessor = QualityAssessor()
        result = assessor.validate(audio_path)

        # Should detect clipping
        self.assertTrue(result.clipping_detected, "Clipping should be detected")
        self.assertFalse(result.passed, "Should fail validation due to clipping")
        self.assertGreater(len(result.reprocess_recommendations), 0, "Should recommend reprocessing")


class TestValidationConfig(unittest.TestCase):
    """Test ValidationConfig class."""

    def test_default_config(self):
        """Test default configuration values."""
        config = ValidationConfig()

        self.assertEqual(config.max_length_diff_ms, 10.0)
        self.assertEqual(config.min_snr_db, 20.0)
        self.assertEqual(config.target_snr_db, 30.0)
        self.assertEqual(config.max_clipping_rate, 0.001)

    def test_custom_config(self):
        """Test custom configuration."""
        config = ValidationConfig(
            min_snr_db=25.0,
            max_clipping_rate=0.005
        )

        self.assertEqual(config.min_snr_db, 25.0)
        self.assertEqual(config.max_clipping_rate, 0.005)


if __name__ == '__main__':
    unittest.main()
