# License Plate Detection with OCR

Simple and clean implementation of license plate detection using YOLO + PaddleOCR.

## Files

- `detect_plates.py` - Core detection, tracking, and OCR logic
- `cli.py` - Command-line interface
- `requirements.txt` - Dependencies

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Test without OCR (fastest)
```bash
python cli.py -i IMG033.mp4 -o output.mp4 --no-ocr
```

### Test with OCR
```bash
python cli.py -i IMG033.mp4 -o output_with_ocr.mp4 --csv results.csv
```

### Advanced options
```bash
# Lower confidence for more detections
python cli.py -i IMG033.mp4 -o output.mp4 --csv results.csv -c 0.4

# Process faster (2 FPS instead of 1 FPS)
python cli.py -i IMG033.mp4 -o output.mp4 --csv results.csv --fps 2

# Combined
python cli.py -i IMG033.mp4 -o output.mp4 --csv results.csv -c 0.4 --fps 2
```

## Command-line Options

- `-i, --input` - Input video path (required)
- `-o, --output` - Output video path (default: output.mp4)
- `-m, --model` - YOLO model path (default: license-plate-finetune-v1x.pt)
- `-c, --confidence` - Confidence threshold 0.0-1.0 (default: 0.5)
- `--csv` - CSV file to save results
- `--fps` - Target FPS for processing (default: 1)
- `--no-ocr` - Disable OCR (detection only)

## Output

- **Video**: Annotated video with boxes, IDs, and extracted text
- **CSV**: Results including plate ID, extracted text, confidence, and frame number
