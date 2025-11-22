# Quality Validation Module

오디오 전처리 파이프라인의 최종 품질 검증 모듈입니다.

## 🎯 기능

처리된 오디오 파일의 품질을 검증하고 재처리 필요 여부를 판단합니다.

### 검증 항목

1. **Length Validation (길이 검증)**
   - 원본과 최종 파일의 길이 비교
   - 허용 오차: ±10ms
   - 목적: 자막 타이밍 정확도 보장

2. **SNR Measurement (신호대잡음비)**
   - 음성 구간과 무음 구간의 RMS 비율 측정
   - 목표: 20dB (최소), 30dB (권장), 40dB (우수)

3. **Clipping Detection (클리핑 검출)**
   - 파형이 ±1.0 초과하는지 확인
   - 허용 기준: 전체 샘플의 0.1% 미만

4. **Spectral Analysis (스펙트럼 분석)**
   - 주파수 대역별 에너지 분포 확인
   - 이상 징후 감지 (저음 누출, 고음 과다 등)

5. **Artifact Detection (인공물 감지)**
   - Musical Noise (버블링): DeepFilterNet 과처리
   - Robotization (로봇 목소리): Enhancement GAN 오류
   - Pumping (펌핑): 압축기 설정 문제

## 📦 설치

```bash
pip install -r requirements.txt
```

## 🚀 사용법

### 기본 검증

```bash
python quality_validator.py --input vocals_enhanced.wav
```

### 원본과 비교 (길이 검증)

```bash
python quality_validator.py \
  --input vocals_enhanced.wav \
  --original input.wav
```

### JSON 리포트 저장

```bash
python quality_validator.py \
  --input vocals_enhanced.wav \
  --report validation_report.json
```

### 커스텀 설정 사용

```bash
python quality_validator.py \
  --input vocals_enhanced.wav \
  --config custom_thresholds.json
```

## 📋 출력 예시

```
==================================================
  QUALITY VALIDATION REPORT
==================================================

✓ Length Validation
  Original Duration:  180.542 sec
  Processed Duration: 180.543 sec
  Difference: +1.0 ms ✓

✓ SNR Measurement
  SNR: 28.4 dB (Very Clean)
  Voice RMS: 0.045123
  Noise RMS: 0.001234

✓ Clipping Detection
  Peak Level: -2.1 dB
  Clipping Rate: 0.00% (0 samples)
  No clipping detected

✓ Spectral Analysis
  low: 5.2%
  mid_low: 24.8%
  mid: 55.1%
  high: 14.9%
  Spectral Balance: Normal

✓ Artifact Detection
  Musical Noise: 0.12
  Robotization:  0.08
  Pumping:       0.15
  No artifacts detected

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Status: ✅ PASSED
Quality Score: 92/100

✅ Ready for export!
==================================================
```

## 🔄 재처리 권장

검증 실패 시 재처리 권장사항을 제공합니다:

```
⚠️  Reprocess Recommendations:
  - [4.5] Dynamic Range Compression: Clipping detected (0.15%) - Reduce compression ratio or makeup gain
  - [4] Voice Enhancement: Robotization detected - Reduce enhancement strength
```

## ⚙️ 설정 커스터마이징

`custom_config.json` 예시:

```json
{
  "max_length_diff_ms": 15.0,
  "min_snr_db": 25.0,
  "target_snr_db": 35.0,
  "max_clipping_rate": 0.002,
  "musical_noise_threshold": 0.6,
  "robotization_threshold": 0.7,
  "pumping_threshold": 0.8
}
```

## 🧪 테스트

```bash
python -m pytest tests/test_quality_assessor.py -v
```

또는

```bash
python tests/test_quality_assessor.py
```

## 📊 Exit Codes

- `0`: 검증 통과 (Ready for export)
- `1`: 검증 실패 (Reprocessing required)
- `2`: 에러 (File not found, invalid format 등)

## 🔗 파이프라인 통합

```python
from modules.quality_assessor import QualityAssessor
from config.validation_config import ValidationConfig

# Create assessor
config = ValidationConfig(min_snr_db=25.0)
assessor = QualityAssessor(config)

# Validate
result = assessor.validate(
    processed_audio_path="vocals_enhanced.wav",
    original_audio_path="input.wav"
)

# Check results
if result.passed:
    print("✅ Ready for export!")
else:
    print("❌ Reprocessing needed:")
    for stage, reason in result.reprocess_recommendations:
        print(f"  {stage}: {reason}")
```

## 📖 API 문서

### QualityAssessor

```python
class QualityAssessor:
    def __init__(self, config: ValidationConfig = None)

    def validate(
        self,
        processed_audio_path: str,
        original_audio_path: Optional[str] = None
    ) -> ValidationResult
```

### ValidationResult

```python
@dataclass
class ValidationResult:
    # Length
    original_duration: Optional[float]
    processed_duration: float
    duration_diff_ms: float
    length_valid: bool

    # SNR
    snr_db: float
    snr_quality: str
    voice_rms: float
    noise_rms: float

    # Clipping
    peak_value: float
    clipping_rate: float
    clipped_samples: int
    clipping_detected: bool

    # Spectral
    spectral_balance: Dict[str, float]
    spectral_anomalies: List[str]

    # Artifacts
    musical_noise_score: float
    robotization_score: float
    pumping_score: float
    artifacts_detected: List[str]

    # Overall
    passed: bool
    quality_score: int  # 0-100
    reprocess_recommendations: List[tuple]

    def print_report(self)
    def to_json(self, filepath: Optional[str] = None) -> str
```

## 🎓 품질 기준

### SNR 등급

- **Poor** (< 20dB): 잡음 제거 재실행 필요
- **Clean** (20-30dB): 사용 가능
- **Very Clean** (30-40dB): 권장 품질
- **Excellent** (> 40dB): 스튜디오급

### 스펙트럼 분포 (정상 범위)

- **20-100 Hz**: 0-10% (저음 누출 확인)
- **100-300 Hz**: 20-30% (음성 기본음)
- **300-3.4 kHz**: 50-60% (핵심 대역)
- **3.4-8 kHz**: 10-20% (명료도)

### Artifact 임계값

- **Musical Noise**: < 0.5 (정상)
- **Robotization**: < 0.6 (정상)
- **Pumping**: < 0.7 (정상)

## 🔧 트러블슈팅

### 문제: SNR이 낮게 측정됨

**원인**: 음성 구간 검출 실패 또는 실제 잡음 과다

**해결**:
1. `vad_top_db` 값 조정 (기본: 30.0)
2. [3] Noise Reduction 단계 재실행 (단, 제외된 단계)

### 문제: 클리핑이 과다 검출됨

**원인**: Makeup Gain 과다 적용

**해결**:
1. [4.5] DRC 단계의 `makeup_gain` 감소
2. `compression_ratio` 증가 (더 강한 압축)

### 문제: Musical Noise 감지

**원인**: DeepFilterNet 과도 처리

**해결**:
1. [3] Noise Reduction 강도 낮춤 (단, 제외된 단계)
2. 또는 해당 단계 건너뛰기

## 📝 라이센스

MIT License

## 👤 Author

Audio Preprocessing Pipeline Team
