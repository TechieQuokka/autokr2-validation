"""
Validation Configuration Classes

Defines configuration settings and result structures for quality validation.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
import json


@dataclass
class ValidationConfig:
    """Configuration for audio quality validation."""

    # Length Validation
    max_length_diff_ms: float = 10.0  # ±10ms tolerance

    # SNR Measurement (Signal-to-Noise Ratio)
    min_snr_db: float = 20.0          # Minimum acceptable SNR
    target_snr_db: float = 30.0       # Target SNR
    excellent_snr_db: float = 40.0    # Excellent SNR

    # Clipping Detection
    max_clipping_rate: float = 0.001  # 0.1% maximum clipping rate
    peak_threshold: float = 0.99      # Peak values >= 0.99 are suspicious

    # Spectral Analysis (frequency bands)
    # Format: band_name: (start_hz, end_hz, min_ratio, max_ratio)
    freq_bands: Dict[str, tuple] = field(default_factory=lambda: {
        "low": (20, 100, 0.0, 0.10),        # Bass leakage check
        "mid_low": (100, 300, 0.20, 0.30),  # Voice fundamental
        "mid": (300, 3400, 0.50, 0.60),     # Core voice band
        "high": (3400, 8000, 0.10, 0.20)    # Clarity/sibilants
    })

    # Artifact Detection Thresholds
    musical_noise_threshold: float = 0.5    # Musical noise (bubbling)
    robotization_threshold: float = 0.6     # Robot voice
    pumping_threshold: float = 0.7          # Volume pumping

    # Analysis Settings
    sample_rate: int = 44100
    n_fft: int = 2048
    hop_length: int = 512

    # Voice Activity Detection (for SNR calculation)
    vad_top_db: float = 30.0  # dB threshold for silence detection


@dataclass
class ValidationResult:
    """Results from audio quality validation."""

    # Length Validation
    original_duration: Optional[float] = None
    processed_duration: float = 0.0
    duration_diff_ms: float = 0.0
    length_valid: bool = True

    # SNR Measurement
    snr_db: float = 0.0
    snr_quality: str = "unknown"  # "poor" / "clean" / "very_clean" / "excellent"
    voice_rms: float = 0.0
    noise_rms: float = 0.0

    # Clipping Detection
    peak_value: float = 0.0
    clipping_rate: float = 0.0
    clipped_samples: int = 0
    clipping_detected: bool = False

    # Spectral Analysis
    spectral_balance: Dict[str, float] = field(default_factory=dict)
    spectral_anomalies: List[str] = field(default_factory=list)

    # Artifact Detection
    musical_noise_score: float = 0.0
    robotization_score: float = 0.0
    pumping_score: float = 0.0
    artifacts_detected: List[str] = field(default_factory=list)

    # Overall Assessment
    passed: bool = False
    quality_score: int = 0  # 0-100
    reprocess_recommendations: List[tuple] = field(default_factory=list)  # [(stage, reason), ...]

    def classify_snr_quality(self, config: ValidationConfig) -> str:
        """Classify SNR quality level."""
        if self.snr_db >= config.excellent_snr_db:
            return "excellent"
        elif self.snr_db >= config.target_snr_db:
            return "very_clean"
        elif self.snr_db >= config.min_snr_db:
            return "clean"
        else:
            return "poor"

    def calculate_quality_score(self, config: ValidationConfig) -> int:
        """
        Calculate overall quality score (0-100).

        Scoring:
        - Length valid: +10
        - SNR quality: +40 (0-40 based on level)
        - No clipping: +20
        - Spectral balance: +20
        - No artifacts: +10
        """
        score = 0

        # Length validation (10 points)
        if self.length_valid:
            score += 10

        # SNR quality (40 points)
        if self.snr_db >= config.excellent_snr_db:
            score += 40
        elif self.snr_db >= config.target_snr_db:
            score += 35
        elif self.snr_db >= config.min_snr_db:
            score += 25
        else:
            score += 10

        # No clipping (20 points)
        if not self.clipping_detected:
            score += 20
        elif self.clipping_rate < config.max_clipping_rate / 2:
            score += 10

        # Spectral balance (20 points)
        if len(self.spectral_anomalies) == 0:
            score += 20
        elif len(self.spectral_anomalies) <= 1:
            score += 10

        # No artifacts (10 points)
        if len(self.artifacts_detected) == 0:
            score += 10

        return min(100, score)

    def print_report(self):
        """Print validation report to console."""
        print("\n" + "=" * 50)
        print("  QUALITY VALIDATION REPORT")
        print("=" * 50)

        # Length Validation
        print("\n✓ Length Validation")
        if self.original_duration is not None:
            print(f"  Original Duration:  {self.original_duration:.3f} sec")
        print(f"  Processed Duration: {self.processed_duration:.3f} sec")
        if self.original_duration is not None:
            print(f"  Difference: {self.duration_diff_ms:+.1f} ms", end="")
            if self.length_valid:
                print(" ✓")
            else:
                print(" ✗ (exceeds ±10ms tolerance)")

        # SNR Measurement
        print(f"\n{'✓' if self.snr_db >= 20 else '✗'} SNR Measurement")
        print(f"  SNR: {self.snr_db:.1f} dB ({self.snr_quality.replace('_', ' ').title()})")
        print(f"  Voice RMS: {self.voice_rms:.6f}")
        print(f"  Noise RMS: {self.noise_rms:.6f}")

        # Clipping Detection
        print(f"\n{'✓' if not self.clipping_detected else '✗'} Clipping Detection")
        print(f"  Peak Level: {20 * np.log10(self.peak_value + 1e-10):.1f} dB")
        print(f"  Clipping Rate: {self.clipping_rate * 100:.2f}% ({self.clipped_samples} samples)")
        if not self.clipping_detected:
            print("  No clipping detected")
        else:
            print("  ⚠️  Clipping detected!")

        # Spectral Analysis
        print(f"\n{'✓' if len(self.spectral_anomalies) == 0 else '⚠️'} Spectral Analysis")
        for band_name, ratio in self.spectral_balance.items():
            print(f"  {band_name}: {ratio * 100:.1f}%")
        if len(self.spectral_anomalies) == 0:
            print("  Spectral Balance: Normal")
        else:
            print("  Anomalies detected:")
            for anomaly in self.spectral_anomalies:
                print(f"    - {anomaly}")

        # Artifact Detection
        print(f"\n{'✓' if len(self.artifacts_detected) == 0 else '⚠️'} Artifact Detection")
        print(f"  Musical Noise: {self.musical_noise_score:.2f}")
        print(f"  Robotization:  {self.robotization_score:.2f}")
        print(f"  Pumping:       {self.pumping_score:.2f}")
        if len(self.artifacts_detected) == 0:
            print("  No artifacts detected")
        else:
            print("  Artifacts detected:")
            for artifact in self.artifacts_detected:
                print(f"    - {artifact}")

        # Overall Assessment
        print("\n" + "━" * 50)
        print(f"Status: {'✅ PASSED' if self.passed else '❌ FAILED'}")
        print(f"Quality Score: {self.quality_score}/100")

        if len(self.reprocess_recommendations) > 0:
            print("\n⚠️  Reprocess Recommendations:")
            for stage, reason in self.reprocess_recommendations:
                print(f"  - {stage}: {reason}")
        else:
            print("\n✅ Ready for export!")

        print("=" * 50 + "\n")

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self, filepath: Optional[str] = None) -> str:
        """
        Convert to JSON.

        Args:
            filepath: If provided, save to file

        Returns:
            JSON string
        """
        data = self.to_dict()
        json_str = json.dumps(data, indent=2, ensure_ascii=False)

        if filepath:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(json_str)

        return json_str

    @classmethod
    def from_dict(cls, data: dict) -> 'ValidationResult':
        """Create ValidationResult from dictionary."""
        return cls(**data)

    @classmethod
    def from_json(cls, json_str_or_path: str) -> 'ValidationResult':
        """
        Create ValidationResult from JSON.

        Args:
            json_str_or_path: JSON string or file path
        """
        # Check if it's a file path
        import os
        if os.path.exists(json_str_or_path):
            with open(json_str_or_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        else:
            data = json.loads(json_str_or_path)

        return cls.from_dict(data)


# Import numpy for calculations
import numpy as np
