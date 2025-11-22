#!/usr/bin/env python3
"""
Quality Validation CLI

Command-line interface for audio quality validation.
"""

import argparse
import sys
import json
from pathlib import Path

from modules.quality_assessor import QualityAssessor
from config.validation_config import ValidationConfig


def load_custom_config(config_path: str) -> ValidationConfig:
    """
    Load custom validation configuration from JSON.

    Args:
        config_path: Path to JSON config file

    Returns:
        ValidationConfig object
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config_data = json.load(f)

    # Create config with custom values
    config = ValidationConfig()

    # Update config attributes from JSON
    for key, value in config_data.items():
        if hasattr(config, key):
            setattr(config, key, value)

    return config


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Audio Quality Validation Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic validation
  %(prog)s --input vocals_enhanced.wav

  # Compare with original (length validation)
  %(prog)s --input vocals_enhanced.wav --original input.wav

  # Save JSON report
  %(prog)s --input vocals_enhanced.wav --report validation_report.json

  # Use custom thresholds
  %(prog)s --input vocals_enhanced.wav --config custom_thresholds.json

  # Verbose output
  %(prog)s --input vocals_enhanced.wav --verbose

Validation Checks:
  1. Length Validation: ±10ms tolerance for subtitle sync
  2. SNR Measurement: Signal-to-Noise Ratio (target: 20-40 dB)
  3. Clipping Detection: Peak level and clipping rate
  4. Spectral Analysis: Frequency distribution balance
  5. Artifact Detection: Musical noise, robotization, pumping

Exit Codes:
  0 - Validation passed
  1 - Validation failed (requires reprocessing)
  2 - Error (file not found, invalid format, etc.)
        """
    )

    # Required arguments
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='Processed audio file to validate'
    )

    # Optional arguments
    parser.add_argument(
        '--original', '-o',
        type=str,
        help='Original audio file (for length comparison)'
    )

    parser.add_argument(
        '--report', '-r',
        type=str,
        help='Save validation report to JSON file'
    )

    parser.add_argument(
        '--config', '-c',
        type=str,
        help='Custom validation config (JSON)'
    )

    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Verbose output'
    )

    parser.add_argument(
        '--no-report',
        action='store_true',
        help='Skip printing report to console'
    )

    args = parser.parse_args()

    # Validate input file exists
    if not Path(args.input).exists():
        print(f"❌ Error: Input file not found: {args.input}", file=sys.stderr)
        sys.exit(2)

    # Load config
    if args.config:
        if not Path(args.config).exists():
            print(f"❌ Error: Config file not found: {args.config}", file=sys.stderr)
            sys.exit(2)
        try:
            config = load_custom_config(args.config)
            if args.verbose:
                print(f"✓ Loaded custom config from {args.config}")
        except Exception as e:
            print(f"❌ Error loading config: {e}", file=sys.stderr)
            sys.exit(2)
    else:
        config = ValidationConfig()
        if args.verbose:
            print("✓ Using default validation config")

    # Create assessor
    assessor = QualityAssessor(config=config)

    # Run validation
    try:
        if args.verbose:
            print(f"\n📊 Validating: {args.input}")
            if args.original:
                print(f"📊 Comparing with: {args.original}")

        result = assessor.validate(
            processed_audio_path=args.input,
            original_audio_path=args.original
        )

    except FileNotFoundError as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"❌ Validation error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(2)

    # Print report (unless suppressed)
    if not args.no_report:
        result.print_report()

    # Save JSON report if requested
    if args.report:
        try:
            result.to_json(args.report)
            print(f"✅ Validation report saved to: {args.report}")
        except Exception as e:
            print(f"⚠️  Warning: Failed to save report: {e}", file=sys.stderr)

    # Exit with appropriate code
    if result.passed:
        if args.verbose:
            print("\n✅ Validation PASSED - Audio is ready for export")
        sys.exit(0)
    else:
        if args.verbose:
            print("\n❌ Validation FAILED - Reprocessing recommended")
            if result.reprocess_recommendations:
                print("\nRecommendations:")
                for stage, reason in result.reprocess_recommendations:
                    print(f"  • {stage}: {reason}")
        sys.exit(1)


if __name__ == '__main__':
    main()
