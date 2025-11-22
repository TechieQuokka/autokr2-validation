"""
Audio Quality Metrics

Measurement functions for audio quality assessment.
"""

import numpy as np
import librosa
from typing import Dict, Tuple


def get_audio_duration(audio: np.ndarray, sr: int) -> float:
    """
    Calculate audio duration in seconds.

    Args:
        audio: Audio signal
        sr: Sample rate

    Returns:
        Duration in seconds
    """
    return len(audio) / sr


def calculate_snr(
    audio: np.ndarray,
    sr: int,
    vad_top_db: float = 30.0
) -> Tuple[float, float, float]:
    """
    Calculate Signal-to-Noise Ratio (SNR).

    Uses Voice Activity Detection (VAD) to separate speech from noise regions.

    Args:
        audio: Audio signal
        sr: Sample rate
        vad_top_db: dB threshold for silence detection

    Returns:
        Tuple of (snr_db, voice_rms, noise_rms)
    """
    # Detect non-silent intervals (voice activity)
    intervals = librosa.effects.split(audio, top_db=vad_top_db)

    if len(intervals) == 0:
        # No voice detected, return very low SNR
        return 0.0, 0.0, np.sqrt(np.mean(audio**2))

    # Extract voice segments
    voice_segments = []
    for start, end in intervals:
        voice_segments.append(audio[start:end])

    # Create silence mask (inverse of voice)
    silence_mask = np.ones(len(audio), dtype=bool)
    for start, end in intervals:
        silence_mask[start:end] = False

    silence_audio = audio[silence_mask]

    # Calculate RMS for voice and noise
    voice_audio = np.concatenate(voice_segments) if voice_segments else audio
    voice_rms = np.sqrt(np.mean(voice_audio**2))

    if len(silence_audio) > 0:
        noise_rms = np.sqrt(np.mean(silence_audio**2))
    else:
        # No silence detected, use minimum value as noise floor
        noise_rms = np.min(np.abs(audio)) + 1e-10

    # Avoid division by zero
    if noise_rms < 1e-10:
        noise_rms = 1e-10

    # Calculate SNR in dB
    snr_db = 20 * np.log10(voice_rms / noise_rms)

    return float(snr_db), float(voice_rms), float(noise_rms)


def detect_clipping(audio: np.ndarray) -> Tuple[float, float, int]:
    """
    Detect audio clipping.

    Args:
        audio: Audio signal (normalized to ±1.0)

    Returns:
        Tuple of (peak_value, clipping_rate, clipped_samples)
    """
    # Find peak value
    peak_value = float(np.max(np.abs(audio)))

    # Count samples exceeding ±0.99 (near clipping)
    clipped_samples = int(np.sum(np.abs(audio) >= 0.99))

    # Calculate clipping rate
    total_samples = len(audio)
    clipping_rate = clipped_samples / total_samples if total_samples > 0 else 0.0

    return peak_value, clipping_rate, clipped_samples


def analyze_spectrum(
    audio: np.ndarray,
    sr: int,
    bands: Dict[str, tuple],
    n_fft: int = 2048,
    hop_length: int = 512
) -> Dict[str, float]:
    """
    Analyze frequency spectrum distribution.

    Args:
        audio: Audio signal
        sr: Sample rate
        bands: Dictionary of frequency bands
               Format: {name: (start_hz, end_hz, min_ratio, max_ratio)}
        n_fft: FFT window size
        hop_length: Hop length for STFT

    Returns:
        Dictionary of {band_name: energy_ratio}
    """
    # Compute STFT
    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft)

    # Calculate total energy
    total_energy = np.sum(magnitude**2)

    if total_energy < 1e-10:
        # Silence or near-silence
        return {name: 0.0 for name in bands.keys()}

    # Calculate energy in each band
    band_ratios = {}

    for band_name, (start_hz, end_hz, _, _) in bands.items():
        # Convert Hz to bin indices
        start_bin = int(start_hz * n_fft / sr)
        end_bin = int(end_hz * n_fft / sr)

        # Ensure valid range
        start_bin = max(0, start_bin)
        end_bin = min(magnitude.shape[0], end_bin)

        # Calculate energy in this band
        band_energy = np.sum(magnitude[start_bin:end_bin, :]**2)
        band_ratio = band_energy / total_energy

        band_ratios[band_name] = float(band_ratio)

    return band_ratios


def detect_musical_noise(
    audio: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512
) -> float:
    """
    Detect musical noise (bubbling artifacts from noise reduction).

    Musical noise appears as irregular spectral variations in 2-6kHz range.

    Args:
        audio: Audio signal
        sr: Sample rate
        n_fft: FFT window size
        hop_length: Hop length

    Returns:
        Musical noise score (0.0 - 1.0, higher = more noise)
    """
    # Compute STFT
    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft)

    # Focus on 2-6kHz range (where musical noise is most prominent)
    start_bin = int(2000 * n_fft / sr)
    end_bin = int(6000 * n_fft / sr)
    target_range = magnitude[start_bin:end_bin, :]

    # Calculate spectral flux (frame-to-frame spectral variation)
    flux = np.sum(np.abs(np.diff(target_range, axis=1)), axis=0)

    # Normalize by mean energy
    mean_energy = np.mean(target_range)
    if mean_energy > 1e-10:
        normalized_flux = flux / (mean_energy * target_range.shape[0])
    else:
        normalized_flux = flux

    # High variation = musical noise
    # Use 90th percentile to avoid outliers
    score = float(np.percentile(normalized_flux, 90))

    # Normalize to 0-1 range (empirically, values > 0.5 are problematic)
    score = min(1.0, score)

    return score


def detect_robotization(
    audio: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512
) -> float:
    """
    Detect robotization (robot voice from enhancement artifacts).

    Robotization shows as formant distortion and unnatural spectral centroid.

    Args:
        audio: Audio signal
        sr: Sample rate
        n_fft: FFT window size
        hop_length: Hop length

    Returns:
        Robotization score (0.0 - 1.0, higher = more robotic)
    """
    # Calculate spectral centroid (center of mass of spectrum)
    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length
    )[0]

    # Calculate variance of centroid
    # Robot voice has unnaturally constant centroid
    centroid_variance = np.var(centroid)

    # Also check spectral flatness
    # Robot voice has unnaturally flat spectrum
    flatness = librosa.feature.spectral_flatness(
        y=audio,
        n_fft=n_fft,
        hop_length=hop_length
    )[0]
    mean_flatness = np.mean(flatness)

    # Low variance + high flatness = robotic
    # Normalize scores
    variance_score = 1.0 - min(1.0, centroid_variance / 1e6)  # Low variance is bad
    flatness_score = mean_flatness  # High flatness is bad

    # Combined score (weighted average)
    score = 0.6 * variance_score + 0.4 * flatness_score

    return float(min(1.0, score))


def detect_pumping(
    audio: np.ndarray,
    sr: int,
    frame_length: int = 2048,
    hop_length: int = 512
) -> float:
    """
    Detect pumping (volume fluctuation from aggressive compression).

    Pumping shows as rapid RMS variations.

    Args:
        audio: Audio signal
        sr: Sample rate
        frame_length: Frame length for RMS
        hop_length: Hop length

    Returns:
        Pumping score (0.0 - 1.0, higher = more pumping)
    """
    # Calculate RMS energy over time
    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length
    )[0]

    # Convert to dB to better capture perceptual pumping
    rms_db = librosa.amplitude_to_db(rms + 1e-10, ref=np.max)

    # Calculate rate of change (derivative)
    rms_diff = np.abs(np.diff(rms_db))

    # Fast changes (>3dB per frame) indicate pumping
    rapid_changes = np.sum(rms_diff > 3.0) / len(rms_diff) if len(rms_diff) > 0 else 0.0

    # Also check variance - pumping has high variance
    rms_variance = np.var(rms_db)

    # Combined score
    change_score = min(1.0, rapid_changes * 10)  # Scale to 0-1
    variance_score = min(1.0, rms_variance / 100)  # Normalize variance

    score = 0.7 * change_score + 0.3 * variance_score

    return float(score)
