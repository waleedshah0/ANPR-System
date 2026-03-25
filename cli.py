"""
Command-line interface for License Plate Detection
"""

import argparse
from detect_plates import LicensePlateDetector


def main():
    parser = argparse.ArgumentParser(
        description="Detect license plates in video with OCR and tracking"
    )
    parser.add_argument("-i", "--input", required=True, help="Input video path")
    parser.add_argument("-o", "--output", default="output.mp4", help="Output video path")
    parser.add_argument("-m", "--model", default="best.pt", help="YOLO model path")
    parser.add_argument("-c", "--confidence", type=float, default=0.2, help="Confidence threshold (0.0-1.0)")
    parser.add_argument("--csv", help="CSV path for results")
    parser.add_argument("--fps", type=int, default=20, help="Target FPS for processing")
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR")
    
    args = parser.parse_args()
    
    # Validate inputs
    try:
        detector = LicensePlateDetector(
            args.model,
            confidence=args.confidence,
            use_ocr=not args.no_ocr
        )
        
        detector.process_video(
            args.input,
            args.output,
            csv_path=args.csv,
            target_fps=args.fps
        )
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
