# ANPR - Automatic Number Plate Recognition

## Project Overview

**ANPR** is an automated license plate detection and recognition system that processes video files to identify, track, and extract text from license plates using advanced computer vision and deep learning techniques.

The system combines:
- **YOLO v8** for real-time license plate detection
- **PaddleOCR** for optical character recognition (text extraction)
- **Centroid Tracking** for plate identification and tracking across frames

---

## Key Features

### 1. **Real-time License Plate Detection**
- Uses fine-tuned YOLO v8 model (`license-plate-finetune-v1x.pt`)
- Detects license plates in video frames with configurable confidence threshold
- Processes video at customizable frame rates (1 FPS, 2 FPS, etc.)

### 2. **Automatic Text Extraction**
- PaddleOCR extracts readable text from detected plate regions
- Supports automatic rotation detection (angle classification)
- Robust to varied plate sizes, angles, and lighting conditions

### 3. **Intelligent Tracking**
- Centroid-based tracking assigns unique IDs to each plate
- Prevents duplicate OCR processing for same plate
- Tracks plates across multiple frames for consistency

### 4. **Data Export**
- Outputs annotated video with bounding boxes, plate IDs, and extracted text
- Generates CSV with comprehensive detection results:
  - Plate ID (unique identifier)
  - Extracted text (plate number)
  - Confidence score
  - Frame number and timestamp

---

## Technical Architecture

### System Components

```
Input Video
    ↓
[Frame Extraction] (target FPS: 1)
    ↓
[YOLO Detection] (confidence threshold: 0.5)
    ↓
[Centroid Tracking] (assign/update IDs)
    ↓
[PaddleOCR] (extract text from crops)
    ↓
[Annotation] (draw boxes & text)
    ↓
Output Video + CSV Results
```

### Core Classes

#### `CentroidTracker`
- Simple object tracking based on centroid distance
- Maintains object IDs across frames
- Parameters:
  - `max_distance`: Threshold for matching detections (default: 50px)
  - `max_disappeared`: Frames before removing lost object (default: 30)

#### `LicensePlateDetector`
- Main detection and OCR orchestrator
- Key methods:
  - `detect_and_track()`: YOLO detection + tracking
  - `extract_text()`: PaddleOCR text extraction
  - `process_video()`: Main pipeline

---

## How It Works

### 1. Video Processing Pipeline

```python
while video_has_frames:
    frame = read_frame()
    
    # Only process every Nth frame (target FPS)
    if should_process_frame():
        # Detect plates in frame
        detections = yolo_model(frame)
        
        # Update tracking
        tracked_objects = tracker.update(detections)
        
        # Extract text from new plates
        for plate_id in tracked_objects:
            if plate_id not in already_processed:
                text, confidence = ocr(crop_plate_region)
                store_result(plate_id, text, confidence)
        
        # Draw annotations
        annotated_frame = draw_boxes(frame, detections, text)
    
    # Write to output video
    output_video.write(annotated_frame)

# Save results to CSV
save_csv(results)
```

### 2. Frame Skipping for Performance

- Input video: 25 FPS
- Target FPS: 1 (default)
- Frame skip: 25 (process every 25th frame)
- **Benefit**: Faster processing, reduces redundant OCR operations

### 3. Intelligent OCR Caching

Once a plate is detected and text is extracted:
- Store text and confidence in memory
- Skip OCR for same plate ID in subsequent frames
- Reduces computational overhead significantly

---

## Usage Examples

### Basic Detection (without OCR)
```bash
python cli.py -i video.mp4 -o output.mp4 --no-ocr
```
Fastest mode - detection and tracking only, no text extraction.

### Full Pipeline with Results Export
```bash
python cli.py -i video.mp4 -o output.mp4 --csv results.csv
```
Complete pipeline: detect → track → extract text → export video + CSV.

### High-Speed Processing
```bash
python cli.py -i video.mp4 -o output.mp4 --csv results.csv --fps 2 -c 0.4
```
- Process at 2 FPS instead of 1 FPS (2x faster)
- Lower confidence threshold (0.4 vs 0.5) to detect more plates
- Useful for quick testing

### Production Setup
```bash
python cli.py -i video.mp4 -o output.mp4 --csv results.csv -c 0.6 --fps 1
```
- Higher confidence (0.6) for fewer false positives
- Process at 1 FPS for detailed analysis

---

## Project Structure

```
ANPR/
├── cli.py                          # Command-line interface
├── detect_plates.py                # Core detection & OCR logic
├── README.md                       # Quick start guide
├── requirements.txt                # Python dependencies
├── license-plate-finetune-v1x.pt   # YOLO model (109 MB)
└── IMG033.MP4                      # Sample video for testing
```

---

## Command-line Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `-i, --input` | string | Required | Input video file path |
| `-o, --output` | string | output.mp4 | Output video file path |
| `-m, --model` | string | license-plate-finetune-v1x.pt | YOLO model path |
| `-c, --confidence` | float | 0.5 | Detection confidence (0.0-1.0) |
| `--csv` | string | None | CSV file for results export |
| `--fps` | integer | 1 | Target FPS for processing |
| `--no-ocr` | flag | False | Disable OCR (detection only) |

---

## Output Formats

### Video Output
- Format: MP4 (h264 codec)
- Resolution: Same as input
- FPS: Same as input
- Annotations:
  - Green bounding boxes around plates
  - Plate ID label
  - Extracted text
  - Confidence score

### CSV Output
Columns:
- `plate_id`: Unique identifier for the plate
- `text`: Extracted license plate number
- `confidence`: OCR confidence score (0-1)
- `frame`: Frame number where first detected

Example:
```csv
plate_id,text,confidence,frame
0,ABC1234,0.96,1
1,XYZ5678,0.87,26
```

---

## Technical Specifications

### Dependencies
- **YOLO Detection**: ultralytics 8.0.49
- **OCR**: paddleocr 3.0.3
- **Computer Vision**: opencv-python, numpy
- **Deep Learning**: torch, paddlepaddle

### System Requirements
- Python 3.9+
- 4GB RAM minimum (8GB recommended)
- GPU optional (CPU mode supported)
- ~600 MB disk space (including model)

### Performance
- **Detection**: ~10-20 FPS (GPU), ~2-5 FPS (CPU)
- **OCR**: ~5-10 plates/second
- **Processing Time**: Scales with video length and target FPS

---

## Use Cases

### 1. **Parking Lot Monitoring**
Track vehicles entering/leaving parking facilities with automated plate records.

### 2. **Traffic Enforcement**
Identify vehicles with traffic violations, outstanding fines, or invalid plates.

### 3. **Access Control**
Verify authorized vehicles at restricted areas (toll booths, secured facilities).

### 4. **Vehicle Theft Recovery**
Search surveillance footage for stolen vehicle plates.

### 5. **Fleet Management**
Log vehicle movements and create audit trails for fleet operations.

### 6. **Research & Development**
Analyze vehicle patterns, traffic flow, or validate model performance.

---

## Model Details

### YOLO Model
- **Type**: YOLOv8 custom-trained
- **Trained On**: License plate dataset
- **File**: `license-plate-finetune-v1x.pt`
- **Size**: 109 MB
- **Task**: Object Detection
- **Confidence Output**: Per-detection confidence scores

### PaddleOCR
- **Language**: English
- **Rotation Handling**: Automatic angle classification
- **Architecture**: PP-OCRv5 (mobile version)
- **Strengths**: Fast, lightweight, robust to rotation

---

## Limitations & Considerations

### Accuracy Factors
1. **Plate Quality**: Blurry, obscured, or heavily tilted plates reduce accuracy
2. **Lighting**: Poor lighting or reflections affect both detection and OCR
3. **Resolution**: Small plates in frame (< 50px height) may fail
4. **Non-Standard Plates**: Custom or foreign plates may not be recognized

### Performance Trade-offs
- **Higher Confidence**: Fewer false positives, may miss some plates
- **Lower Confidence**: More detections, higher false positive rate
- **Higher FPS**: Faster processing, less detailed per-frame analysis
- **Lower FPS**: Slower but more thorough analysis

---

## Future Enhancements

- [ ] Multi-language OCR support
- [ ] GPU acceleration detection
- [ ] Batch video processing
- [ ] Real-time streaming mode
- [ ] Database integration for plate lookups
- [ ] Web UI for configuration and monitoring
- [ ] Performance metrics and statistics dashboard

---

## Quick Start

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Test without OCR** (fastest)
   ```bash
   python cli.py -i IMG033.mp4 -o test_output.mp4 --no-ocr
   ```

3. **Test with OCR**
   ```bash
   python cli.py -i IMG033.mp4 -o output.mp4 --csv results.csv
   ```

4. **Check results**
   - Video: `output.mp4` (annotated with boxes and text)
   - Data: `results.csv` (extracted plate numbers)

---

## Contact & Support

For issues, questions, or improvements, please refer to the project documentation or test scripts.

---

**Project Version**: 1.0  
**Last Updated**: March 2026  
**Status**: Production Ready
