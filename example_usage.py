#!/usr/bin/env python3
"""
Quality Validation - Example Usage

간단한 사용 예제입니다.
"""

from modules.quality_assessor import QualityAssessor
from config.validation_config import ValidationConfig
import numpy as np
import soundfile as sf
import tempfile
import os


def create_example_audio():
    """예제 오디오 파일 생성"""
    sr = 44100
    duration = 2.0  # 2 seconds
    t = np.linspace(0, duration, int(sr * duration))

    # 간단한 사인파 생성 (440Hz)
    audio = np.sin(2 * np.pi * 440 * t) * 0.7

    # 임시 파일에 저장
    temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    sf.write(temp_file.name, audio, sr)

    return temp_file.name


def example_basic_validation():
    """기본 검증 예제"""
    print("=" * 60)
    print("Example 1: Basic Validation")
    print("=" * 60)

    # 예제 오디오 생성
    audio_path = create_example_audio()

    try:
        # QualityAssessor 생성
        assessor = QualityAssessor()

        # 검증 실행
        result = assessor.validate(audio_path)

        # 리포트 출력
        result.print_report()

    finally:
        # 임시 파일 삭제
        os.unlink(audio_path)


def example_custom_config():
    """커스텀 설정 예제"""
    print("\n" + "=" * 60)
    print("Example 2: Custom Configuration")
    print("=" * 60)

    # 커스텀 설정
    config = ValidationConfig(
        min_snr_db=25.0,           # SNR 최소값 상향
        max_clipping_rate=0.002,   # 클리핑 허용치 증가
        musical_noise_threshold=0.6  # Musical noise 임계값 완화
    )

    print(f"\nCustom Config:")
    print(f"  min_snr_db: {config.min_snr_db} dB")
    print(f"  max_clipping_rate: {config.max_clipping_rate * 100:.2f}%")
    print(f"  musical_noise_threshold: {config.musical_noise_threshold}")

    # 예제 오디오 생성
    audio_path = create_example_audio()

    try:
        # 커스텀 설정으로 QualityAssessor 생성
        assessor = QualityAssessor(config=config)

        # 검증 실행
        result = assessor.validate(audio_path)

        # 간략한 결과만 출력
        print(f"\nResults:")
        print(f"  Passed: {result.passed}")
        print(f"  Quality Score: {result.quality_score}/100")
        print(f"  SNR: {result.snr_db:.1f} dB")

    finally:
        os.unlink(audio_path)


def example_json_export():
    """JSON 내보내기 예제"""
    print("\n" + "=" * 60)
    print("Example 3: JSON Export")
    print("=" * 60)

    # 예제 오디오 생성
    audio_path = create_example_audio()

    try:
        # QualityAssessor 생성
        assessor = QualityAssessor()

        # 검증 실행
        result = assessor.validate(audio_path)

        # JSON으로 변환
        json_str = result.to_json()

        print("\nJSON Output (first 500 characters):")
        print(json_str[:500] + "...")

        # 파일로 저장 예제
        report_path = "/tmp/validation_report.json"
        result.to_json(report_path)
        print(f"\n✓ Saved to: {report_path}")

    finally:
        os.unlink(audio_path)


def example_programmatic_usage():
    """프로그래밍 방식 사용 예제"""
    print("\n" + "=" * 60)
    print("Example 4: Programmatic Usage")
    print("=" * 60)

    # 예제 오디오 생성
    audio_path = create_example_audio()

    try:
        # QualityAssessor 생성
        assessor = QualityAssessor()

        # 검증 실행
        result = assessor.validate(audio_path)

        # 프로그래밍 방식으로 결과 처리
        print("\nChecking validation results programmatically:")

        if result.passed:
            print("✅ Validation PASSED")
            print(f"   Quality Score: {result.quality_score}/100")

            # 추가 처리 (예: 다음 단계로 진행)
            print("   → Ready for [6] Export stage")

        else:
            print("❌ Validation FAILED")

            # 재처리 권장사항 확인
            if result.reprocess_recommendations:
                print("\n   Reprocess recommendations:")
                for stage, reason in result.reprocess_recommendations:
                    print(f"     • {stage}")
                    print(f"       Reason: {reason}")

        # 개별 메트릭 확인
        print("\nDetailed Metrics:")
        print(f"  SNR: {result.snr_db:.1f} dB ({result.snr_quality})")
        print(f"  Clipping: {'Yes' if result.clipping_detected else 'No'} ({result.clipping_rate * 100:.3f}%)")
        print(f"  Artifacts: {len(result.artifacts_detected)} detected")

    finally:
        os.unlink(audio_path)


if __name__ == '__main__':
    print("\n" + "🎵" * 30)
    print("Quality Validation - Usage Examples")
    print("🎵" * 30 + "\n")

    # 예제 실행
    example_basic_validation()
    example_custom_config()
    example_json_export()
    example_programmatic_usage()

    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60 + "\n")
