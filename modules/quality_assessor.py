"""
Quality Assessor Module

Core engine for audio quality validation.
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from typing import Optional, Tuple
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.validation_config import ValidationConfig, ValidationResult
from utils.audio_metrics import (
    get_audio_duration,
    calculate_snr,
    detect_clipping,
    analyze_spectrum,
    detect_musical_noise,
    detect_robotization,
    detect_pumping
)


class QualityAssessor:
    """
    Audio quality validation engine.

    Performs comprehensive quality checks on processed audio files.
    """

    def __init__(self, config: Optional[ValidationConfig] = None):
        """
        Initialize QualityAssessor.

        Args:
            config: Validation configuration (uses defaults if None)
        """
        self.config = config or ValidationConfig()

    def validate(
        self,
        processed_audio_path: str,
        original_audio_path: Optional[str] = None
    ) -> ValidationResult:
        """
        Perform complete quality validation.

        Args:
            processed_audio_path: Path to processed audio file
            original_audio_path: Path to original audio (for length comparison, optional)

        Returns:
            ValidationResult object with all metrics

        Raises:
            FileNotFoundError: If audio files don't exist
            ValueError: If audio format is invalid
        """
        # Validate input files
        if not Path(processed_audio_path).exists():
            raise FileNotFoundError(f"Processed audio not found: {processed_audio_path}")

        if original_audio_path and not Path(original_audio_path).exists():
            raise FileNotFoundError(f"Original audio not found: {original_audio_path}")

        # Load processed audio
        processed_audio, sr = librosa.load(
            processed_audio_path,
            sr=self.config.sample_rate,
            mono=True
        )

        # Load original audio if provided
        original_audio = None
        if original_audio_path:
            original_audio, _ = librosa.load(
                original_audio_path,
                sr=self.config.sample_rate,
                mono=True
            )

        # Create result object
        result = ValidationResult()

        # Run all validation checks
        print("\n🔍 Running quality validation...")

        # 1. Length Validation
        print("  [1/5] Length validation...", end=" ")
        length_metrics = self._validate_length(processed_audio, original_audio, sr)
        result.processed_duration = length_metrics['processed_duration']
        result.original_duration = length_metrics.get('original_duration')
        result.duration_diff_ms = length_metrics['duration_diff_ms']
        result.length_valid = length_metrics['length_valid']
        print("✓" if result.length_valid else "✗")

        # 2. SNR Measurement
        print("  [2/5] SNR measurement...", end=" ")
        snr_metrics = self._measure_snr(processed_audio, sr)
        result.snr_db = snr_metrics['snr_db']
        result.voice_rms = snr_metrics['voice_rms']
        result.noise_rms = snr_metrics['noise_rms']
        result.snr_quality = result.classify_snr_quality(self.config)
        print(f"✓ ({result.snr_db:.1f} dB)")

        # 3. Clipping Detection
        print("  [3/5] Clipping detection...", end=" ")
        clipping_metrics = self._detect_clipping(processed_audio)
        result.peak_value = clipping_metrics['peak_value']
        result.clipping_rate = clipping_metrics['clipping_rate']
        result.clipped_samples = clipping_metrics['clipped_samples']
        result.clipping_detected = clipping_metrics['clipping_detected']
        print("✓" if not result.clipping_detected else "⚠️")

        # 4. Spectral Analysis
        print("  [4/5] Spectral analysis...", end=" ")
        spectral_metrics = self._analyze_spectral(processed_audio, sr)
        result.spectral_balance = spectral_metrics['spectral_balance']
        result.spectral_anomalies = spectral_metrics['spectral_anomalies']
        print("✓" if len(result.spectral_anomalies) == 0 else "⚠️")

        # 5. Artifact Detection
        print("  [5/5] Artifact detection...", end=" ")
        artifact_metrics = self._detect_artifacts(processed_audio, sr)
        result.musical_noise_score = artifact_metrics['musical_noise_score']
        result.robotization_score = artifact_metrics['robotization_score']
        result.pumping_score = artifact_metrics['pumping_score']
        result.artifacts_detected = artifact_metrics['artifacts_detected']
        print("✓" if len(result.artifacts_detected) == 0 else "⚠️")

        # Determine overall pass/fail
        result.passed = self._determine_pass(result)

        # Generate reprocess recommendations
        result.reprocess_recommendations = self._determine_reprocess_needs(result)

        # Calculate quality score
        result.quality_score = result.calculate_quality_score(self.config)

        print("\n✅ Validation complete!\n")

        return result

    def _validate_length(
        self,
        processed_audio: np.ndarray,
        original_audio: Optional[np.ndarray],
        sr: int
    ) -> dict:
        """Validate audio length (for subtitle synchronization)."""
        processed_duration = get_audio_duration(processed_audio, sr)

        if original_audio is not None:
            original_duration = get_audio_duration(original_audio, sr)
            diff_seconds = processed_duration - original_duration
            diff_ms = diff_seconds * 1000

            length_valid = abs(diff_ms) <= self.config.max_length_diff_ms

            return {
                'processed_duration': processed_duration,
                'original_duration': original_duration,
                'duration_diff_ms': diff_ms,
                'length_valid': length_valid
            }
        else:
            # No original to compare
            return {
                'processed_duration': processed_duration,
                'duration_diff_ms': 0.0,
                'length_valid': True
            }

    def _measure_snr(self, audio: np.ndarray, sr: int) -> dict:
        """Measure Signal-to-Noise Ratio."""
        snr_db, voice_rms, noise_rms = calculate_snr(
            audio,
            sr,
            vad_top_db=self.config.vad_top_db
        )

        return {
            'snr_db': snr_db,
            'voice_rms': voice_rms,
            'noise_rms': noise_rms
        }

    def _detect_clipping(self, audio: np.ndarray) -> dict:
        """Detect audio clipping."""
        peak_value, clipping_rate, clipped_samples = detect_clipping(audio)

        clipping_detected = clipping_rate > self.config.max_clipping_rate

        return {
            'peak_value': peak_value,
            'clipping_rate': clipping_rate,
            'clipped_samples': clipped_samples,
            'clipping_detected': clipping_detected
        }

    def _analyze_spectral(self, audio: np.ndarray, sr: int) -> dict:
        """Analyze spectral balance."""
        # Get spectral energy distribution
        spectral_balance = analyze_spectrum(
            audio,
            sr,
            self.config.freq_bands,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length
        )

        # Check for anomalies
        anomalies = []

        for band_name, ratio in spectral_balance.items():
            if band_name in self.config.freq_bands:
                _, _, min_ratio, max_ratio = self.config.freq_bands[band_name]

                if ratio < min_ratio:
                    anomalies.append(
                        f"{band_name}: {ratio*100:.1f}% too low (expected {min_ratio*100:.1f}-{max_ratio*100:.1f}%)"
                    )
                elif ratio > max_ratio:
                    anomalies.append(
                        f"{band_name}: {ratio*100:.1f}% too high (expected {min_ratio*100:.1f}-{max_ratio*100:.1f}%)"
                    )

        return {
            'spectral_balance': spectral_balance,
            'spectral_anomalies': anomalies
        }

    def _detect_artifacts(self, audio: np.ndarray, sr: int) -> dict:
        """Detect processing artifacts."""
        # Musical noise (from noise reduction)
        musical_noise_score = detect_musical_noise(
            audio,
            sr,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length
        )

        # Robotization (from enhancement)
        robotization_score = detect_robotization(
            audio,
            sr,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length
        )

        # Pumping (from compression)
        pumping_score = detect_pumping(
            audio,
            sr,
            frame_length=self.config.n_fft,
            hop_length=self.config.hop_length
        )

        # Check against thresholds
        artifacts = []

        if musical_noise_score > self.config.musical_noise_threshold:
            artifacts.append(
                f"Musical Noise (bubbling): {musical_noise_score:.2f} > {self.config.musical_noise_threshold}"
            )

        if robotization_score > self.config.robotization_threshold:
            artifacts.append(
                f"Robotization: {robotization_score:.2f} > {self.config.robotization_threshold}"
            )

        if pumping_score > self.config.pumping_threshold:
            artifacts.append(
                f"Pumping: {pumping_score:.2f} > {self.config.pumping_threshold}"
            )

        return {
            'musical_noise_score': musical_noise_score,
            'robotization_score': robotization_score,
            'pumping_score': pumping_score,
            'artifacts_detected': artifacts
        }

    def _determine_pass(self, result: ValidationResult) -> bool:
        """
        Determine overall pass/fail status.

        Critical failures:
        - Length invalid (subtitle sync broken)
        - SNR < minimum threshold
        - Clipping detected
        """
        # Critical checks
        if not result.length_valid:
            return False

        if result.snr_db < self.config.min_snr_db:
            return False

        if result.clipping_detected:
            return False

        # Warnings don't fail validation, but lower quality score
        # - Spectral anomalies
        # - Artifacts

        return True

    def _determine_reprocess_needs(self, result: ValidationResult) -> list:
        """
        Determine which stages need reprocessing.

        Returns:
            List of (stage, reason) tuples
        """
        recommendations = []

        # SNR too low
        if result.snr_db < self.config.min_snr_db:
            recommendations.append((
                "[3] Noise Reduction",
                f"SNR too low ({result.snr_db:.1f} dB < {self.config.min_snr_db} dB) - NOTE: Stage excluded"
            ))

        # Clipping detected
        if result.clipping_detected:
            recommendations.append((
                "[4.5] Dynamic Range Compression",
                f"Clipping detected ({result.clipping_rate*100:.2f}%) - Reduce compression ratio or makeup gain"
            ))

        # Artifacts detected
        if len(result.artifacts_detected) > 0:
            if result.musical_noise_score > self.config.musical_noise_threshold:
                recommendations.append((
                    "[3] Noise Reduction",
                    f"Musical noise detected - Reduce DeepFilterNet strength - NOTE: Stage excluded"
                ))

            if result.robotization_score > self.config.robotization_threshold:
                recommendations.append((
                    "[4] Voice Enhancement",
                    f"Robotization detected - Reduce enhancement strength"
                ))

            if result.pumping_score > self.config.pumping_threshold:
                recommendations.append((
                    "[4.5] Dynamic Range Compression",
                    f"Pumping detected - Adjust attack/release or reduce ratio"
                ))

        # Spectral anomalies
        if len(result.spectral_anomalies) > 0:
            for anomaly in result.spectral_anomalies:
                if "4-6kHz" in anomaly or "high" in anomaly.lower():
                    recommendations.append((
                        "[3] Noise Reduction",
                        f"High-frequency artifacts - DeepFilterNet over-processing - NOTE: Stage excluded"
                    ))
                elif "low" in anomaly.lower() and "<100Hz" in anomaly:
                    recommendations.append((
                        "[2] Source Separation",
                        f"Low-frequency leakage - Bass/drum separation failed"
                    ))

        return recommendations


def main():
    """Example usage."""
    import argparse

    parser = argparse.ArgumentParser(description='Quality Assessor Test')
    parser.add_argument('--input', '-i', required=True, help='Processed audio file')
    parser.add_argument('--original', '-o', help='Original audio file (optional)')

    args = parser.parse_args()

    # Create assessor
    assessor = QualityAssessor()

    # Run validation
    result = assessor.validate(args.input, args.original)

    # Print report
    result.print_report()


if __name__ == '__main__':
    main()
