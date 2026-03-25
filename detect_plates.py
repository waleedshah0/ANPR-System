"""
License Plate Detection with OCR and Tracking
Compatible with PaddleOCR v3.x

Accuracy strategy:
  - Collect ALL OCR readings for each tracked plate across frames
  - Use a weighted voting system: frequency × average_confidence
  - Apply character-level correction for common OCR mistakes (0/O, 1/I, etc.)
  - Only finalise a plate text once it has enough confident votes
"""

import cv2
import re
import numpy as np
from ultralytics import YOLO
import csv
from collections import defaultdict, Counter

try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False


# ---------------------------------------------------------------------------
# Tunable constants
# ---------------------------------------------------------------------------

# Laplacian variance threshold — crops below this are too blurry for OCR
SHARPNESS_THRESHOLD = 120.0

# Minimum number of OCR votes before we consider a plate "finalised"
MIN_VOTES_TO_FINALISE = 3

# Minimum weighted score (freq × avg_conf) to accept a candidate
MIN_WEIGHTED_SCORE = 1.5

# Minimum length of a valid plate text (filters out single chars / noise)
MIN_PLATE_LENGTH = 3

# Common OCR character confusions for licence plates.
# Applied AFTER voting so we correct the winner, not every raw reading.
# Format: (wrong_char, correct_char, context)
#   'alpha'  = position is expected to be a letter
#   'digit'  = position is expected to be a digit
#   'any'    = apply regardless of position
CHAR_FIXES = {
    # Letter-context fixes (OCR reads digit where a letter is expected)
    'O': '0',   # will be reversed in digit positions
    # Digit-context fixes (OCR reads letter where a digit is expected)
    'I': '1',
    'L': '1',
    'Z': '2',
    'S': '5',
    'G': '6',
    'B': '8',
    'U': '0',
    'D': '0',
}

# ---------------------------------------------------------------------------


def sharpness_score(crop_bgr):
    """Laplacian variance — standard fast blur measure. Higher = sharper."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def normalise_plate(text):
    """
    Strip spaces and convert to uppercase.
    We compare normalised strings during voting so 'RIG 770' and 'RIG770'
    count as the same reading.
    """
    return re.sub(r'\s+', '', text).upper()


def correct_plate(text):
    """
    Character-level correction on the WINNING candidate.

    Licence plate pattern heuristic (covers most formats):
      - Leading block of letters → alpha region
      - Trailing block of digits → digit region
      - Mixed plates: treat each char individually by its neighbours

    We correct obvious digit-looking chars in the alpha region and
    letter-looking chars in the digit region.
    """
    text = normalise_plate(text)
    if not text:
        return text

    # Split into runs of letters vs digits
    # e.g. "RIG770" → [("RIG", alpha), ("770", digit)]
    #      "AB12CD" → [("AB", alpha), ("12", digit), ("CD", alpha)]
    runs = []
    current = text[0]
    for ch in text[1:]:
        if ch.isdigit() == current[-1].isdigit():
            current += ch
        else:
            runs.append(current)
            current = ch
    runs.append(current)

    corrected = []
    for run in runs:
        is_digit_run = run[-1].isdigit()
        new_run = ''
        for ch in run:
            if is_digit_run:
                # In digit region: fix letter→digit confusions
                digit_map = {'I': '1', 'L': '1', 'Z': '2', 'S': '5',
                             'G': '6', 'B': '8', 'U': '0', 'D': '0',
                             'O': '0', 'Q': '0'}
                new_run += digit_map.get(ch, ch)
            else:
                # In alpha region: fix digit→letter confusions
                alpha_map = {'0': 'O', '1': 'I', '5': 'S', '6': 'G',
                             '8': 'B'}
                new_run += alpha_map.get(ch, ch)
        corrected.append(new_run)

    return ''.join(corrected)


def best_plate_text(readings):
    """
    Given a list of (raw_text, confidence) tuples collected across frames,
    return the single best plate string using weighted voting.

    Algorithm:
      1. Normalise all readings (strip spaces, uppercase)
      2. Filter out readings shorter than MIN_PLATE_LENGTH
      3. Group by normalised text, compute freq × mean_conf for each group
      4. Pick the group with the highest weighted score
      5. Apply character correction to the winner
      6. Return (corrected_text, weighted_score, vote_count)
    """
    if not readings:
        return "N/A", 0.0, 0

    # Bucket readings by normalised text
    buckets = defaultdict(list)   # normalised_text -> [conf, conf, ...]
    for raw, conf in readings:
        norm = normalise_plate(raw)
        if len(norm) >= MIN_PLATE_LENGTH:
            buckets[norm].append(conf)

    if not buckets:
        return "N/A", 0.0, 0

    # Score each candidate: frequency × mean_confidence
    scored = {}
    for norm, confs in buckets.items():
        freq = len(confs)
        avg_conf = float(np.mean(confs))
        scored[norm] = (freq * avg_conf, freq, avg_conf)

    # Pick winner
    winner = max(scored, key=lambda k: scored[k][0])
    w_score, w_freq, w_avg_conf = scored[winner]

    if w_score < MIN_WEIGHTED_SCORE or w_freq < MIN_VOTES_TO_FINALISE:
        return "N/A", 0.0, w_freq

    # Apply character-level correction
    corrected = correct_plate(winner)
    return corrected, round(w_avg_conf, 4), w_freq


# ---------------------------------------------------------------------------

class CentroidTracker:
    """Simple centroid-based tracking"""

    def __init__(self, max_distance=50, max_disappeared=30):
        self.next_id = 0
        self.objects = {}
        self.disappeared = defaultdict(int)
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def deregister(self, obj_id):
        del self.objects[obj_id]
        del self.disappeared[obj_id]

    def update(self, rects):
        if len(rects) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return self.objects

        centroids = np.zeros((len(rects), 2))
        for i, (x1, y1, x2, y2) in enumerate(rects):
            centroids[i] = [(x1 + x2) // 2, (y1 + y2) // 2]

        if len(self.objects) == 0:
            for centroid in centroids:
                self.register(centroid)
        else:
            obj_ids = list(self.objects.keys())
            obj_centroids = np.array([self.objects[oid] for oid in obj_ids])

            D = np.zeros((len(obj_centroids), len(centroids)))
            for i in range(len(obj_centroids)):
                for j in range(len(centroids)):
                    D[i, j] = np.linalg.norm(obj_centroids[i] - centroids[j])

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for row, col in zip(rows, cols):
                if D[row, col] < self.max_distance:
                    self.objects[obj_ids[row]] = centroids[col]
                    self.disappeared[obj_ids[row]] = 0
                    used_rows.add(row)
                    used_cols.add(col)

            for i in range(len(centroids)):
                if i not in used_cols:
                    self.register(centroids[i])

            for i in range(len(obj_ids)):
                if i not in used_rows:
                    self.disappeared[obj_ids[i]] += 1
                    if self.disappeared[obj_ids[i]] > self.max_disappeared:
                        self.deregister(obj_ids[i])

        return self.objects


def preprocess_plate(crop):
    """
    Upscale -> grayscale -> denoise -> sharpen -> adaptive threshold.
    Returns 3-channel BGR for PaddleOCR.
    """
    h, w = crop.shape[:2]
    scale = max(1, 200 // max(w, 1))
    if scale > 1:
        crop = cv2.resize(crop, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=10)

    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    gray = cv2.filter2D(gray, -1, kernel)

    gray = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def parse_ocr_result_v3(result):
    """Parse PaddleOCR v3.x dict-based result format."""
    texts, confidences = [], []
    if not result:
        return texts, confidences
    for page in result:
        if not isinstance(page, dict):
            continue
        for text, score in zip(page.get('rec_texts', []), page.get('rec_scores', [])):
            text = text.strip() if isinstance(text, str) else ''
            if text:
                texts.append(text)
                confidences.append(float(score))
    return texts, confidences


# ---------------------------------------------------------------------------

class LicensePlateDetector:
    """Detect license plates with voting-based OCR consensus."""

    def __init__(self, model_path, confidence=0.5, use_ocr=True):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.tracker = CentroidTracker()

        self.use_ocr = use_ocr and PADDLEOCR_AVAILABLE
        if self.use_ocr:
            print("Loading PaddleOCR...")
            self.ocr = PaddleOCR(
                lang='en',
                use_angle_cls=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                #show_log=False
            )

        # Per-plate storage
        # all_readings:    obj_id -> [(raw_text, conf), ...]  — every OCR hit
        # finalised:       obj_id -> (corrected_text, conf)   — voted winner
        self.all_readings = defaultdict(list)
        self.finalised    = {}

    # ------------------------------------------------------------------
    # OCR helpers
    # ------------------------------------------------------------------

    def _run_ocr(self, crop_bgr):
        """Run PaddleOCR on a preprocessed crop. Returns (text, conf) or None."""
        try:
            result = self.ocr.ocr(crop_bgr)
            texts, confs = parse_ocr_result_v3(result)
            if texts:
                return ''.join(texts).strip(), float(np.mean(confs))
        except Exception as e:
            print(f"OCR Error: {e}")
        return None

    def extract_text(self, frame, x1, y1, x2, y2):
        """
        Crop the plate region, quality-gate on sharpness, run OCR.
        Returns (raw_text, confidence) or ("N/A", 0.0).
        """
        if not self.use_ocr:
            return "N/A", 0.0

        pad = 6
        x1 = max(0, int(x1) - pad)
        y1 = max(0, int(y1) - pad)
        x2 = min(frame.shape[1], int(x2) + pad)
        y2 = min(frame.shape[0], int(y2) + pad)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return "N/A", 0.0

        score = sharpness_score(crop)
        if score < SHARPNESS_THRESHOLD:
            print(f"  [SKIP] Sharpness {score:.1f} < {SHARPNESS_THRESHOLD}")
            return "N/A", 0.0

        print(f"  [OCR]  Sharpness {score:.1f}")
        result = self._run_ocr(preprocess_plate(crop))
        if result:
            return result
        return "N/A", 0.0

    # ------------------------------------------------------------------
    # Label logic: show live running best + vote count
    # ------------------------------------------------------------------

    def get_display_label(self, obj_id):
        """
        Return the label string to overlay on the bounding box.
        Once finalised, shows the corrected plate number.
        While still collecting votes, shows the current best guess + vote tally.
        """
        readings = self.all_readings[obj_id]
        votes = len([r for r in readings if r[0] != "N/A"])

        if obj_id in self.finalised:
            text, conf = self.finalised[obj_id]
            return f"{text} ({conf:.2f})"

        # Not finalised yet — show running best candidate
        text, conf, vote_count = best_plate_text(readings)
        if text != "N/A":
            return f"{text}? [{vote_count}v]"
        return f"ID:{obj_id} [{votes}v]"

    # ------------------------------------------------------------------
    # Detection + tracking
    # ------------------------------------------------------------------

    def detect_and_track(self, frame):
        results = self.model(frame, conf=self.confidence, verbose=False)
        rects = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            rects.append((x1, y1, x2, y2))
        objects = self.tracker.update(rects)
        return results, rects, objects

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def process_video(self, input_path, output_path, csv_path=None, target_fps=20):
        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_skip = max(1, int(fps / target_fps))
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_num = 0
        print(f"Video: {input_path}")
        print(f"FPS: {fps:.1f}, Frame skip: {frame_skip}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_num += 1
            output_frame = frame.copy()

            if (frame_num - 1) % frame_skip == 0:
                _, rects, objects = self.detect_and_track(frame)

                for obj_id, (cx, cy) in objects.items():
                    for x1, y1, x2, y2 in rects:
                        if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                            continue

                        # --- Collect OCR reading for this plate ---
                        if obj_id not in self.finalised:
                            raw_text, raw_conf = self.extract_text(frame, x1, y1, x2, y2)
                            if raw_text != "N/A":
                                self.all_readings[obj_id].append((raw_text, raw_conf))

                            # Try to finalise after each new reading
                            voted_text, voted_conf, vote_count = best_plate_text(
                                self.all_readings[obj_id]
                            )
                            if voted_text != "N/A":
                                self.finalised[obj_id] = (voted_text, voted_conf)
                                print(f"  [FINAL] Plate {obj_id} → {voted_text} "
                                      f"(conf={voted_conf:.4f}, votes={vote_count})")

                        # --- Draw bounding box and label ---
                        label = self.get_display_label(obj_id)
                        cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        # Background strip for readability
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                        cv2.rectangle(output_frame,
                                      (x1, y1 - th - 14), (x1 + tw + 4, y1),
                                      (0, 255, 0), -1)
                        cv2.putText(output_frame, label, (x1 + 2, y1 - 6),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                        break

            out.write(output_frame)

        cap.release()
        out.release()

        # ------------------------------------------------------------------
        # Build final CSV — one row per unique tracked plate
        # Use voted result if available, else best_plate_text from all readings
        # ------------------------------------------------------------------
        if csv_path:
            rows = []
            all_ids = set(self.all_readings.keys()) | set(self.finalised.keys())
            for obj_id in sorted(all_ids):
                if obj_id in self.finalised:
                    text, conf = self.finalised[obj_id]
                else:
                    text, conf, _ = best_plate_text(self.all_readings[obj_id])

                vote_count = len([r for r in self.all_readings[obj_id] if r[0] != "N/A"])
                rows.append({
                    'plate_id':   obj_id,
                    'text':       text,
                    'confidence': conf,
                    'votes':      vote_count,
                })

            with open(csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(
                    f, fieldnames=['plate_id', 'text', 'confidence', 'votes'])
                writer.writeheader()
                writer.writerows(rows)

            print(f"\nCSV saved → {csv_path}")
            print(f"{'plate_id':<10} {'text':<15} {'confidence':<12} {'votes'}")
            print("-" * 45)
            for r in rows:
                print(f"{r['plate_id']:<10} {r['text']:<15} {r['confidence']:<12} {r['votes']}")

        print(f"Output video → {output_path}")
