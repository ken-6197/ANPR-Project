
import cv2
from ultralytics import YOLO
from paddleocr import PaddleOCR
import os
import re
import json
from datetime import datetime
import time
from collections import defaultdict, deque
import numpy as np

class VideoANPRProcessor:
    def __init__(self, model_path, device='cpu', skip_frames=1):
        """Initialize ANPR system for recorded video processing"""
        print(f"Loading YOLOv8 model from: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = 0.5
        self.device = device
        self.skip_frames = skip_frames
        
        print("Initializing PaddleOCR...")
        self.ocr = PaddleOCR(
            use_angle_cls=True, 
            lang='en', 
            use_gpu=(device=='cuda'), 
            show_log=False
        )
        
        # Smoothing buffers
        self.box_history = {}
        self.text_history = {}
        self.stable_results = {}
        self.history_length = 5
        
        print("✓ Video ANPR system ready!\n")
        
    def smooth_bbox(self, bbox_key, new_box):
        """Apply moving average to bounding box coordinates"""
        if bbox_key not in self.box_history:
            self.box_history[bbox_key] = deque(maxlen=self.history_length)
        
        self.box_history[bbox_key].append(new_box)
        
        if len(self.box_history[bbox_key]) > 0:
            boxes = np.array(self.box_history[bbox_key])
            avg_box = np.mean(boxes, axis=0).astype(int)
            return (int(avg_box[0]), int(avg_box[1]), int(avg_box[2]), int(avg_box[3]))
        return new_box
    
    def smooth_text(self, text_key, new_text, new_conf):
        """Apply temporal smoothing to OCR results"""
        if text_key not in self.text_history:
            self.text_history[text_key] = deque(maxlen=self.history_length)
        
        self.text_history[text_key].append((new_text, new_conf))
        
        if len(self.text_history[text_key]) > 0:
            text_counts = {}
            conf_sum = {}
            
            for text, conf in self.text_history[text_key]:
                if text and len(text) >= 3:
                    text_counts[text] = text_counts.get(text, 0) + 1
                    conf_sum[text] = conf_sum.get(text, 0) + conf
            
            if text_counts:
                most_frequent = max(text_counts.items(), key=lambda x: x[1])
                avg_conf = conf_sum[most_frequent[0]] / text_counts[most_frequent[0]]
                return most_frequent[0], avg_conf
        
        return new_text, new_conf
    
    def preprocess_plate(self, plate_img):
        """Preprocess plate image for better OCR"""
        if plate_img is None or plate_img.size == 0:
            return None
            
        height, width = plate_img.shape[:2]
        
        # Resize if too small
        if height < 40 or width < 100:
            scale = max(2, int(120 / width) if width < 120 else 1)
            plate_img = cv2.resize(plate_img, (width*scale, height*scale))
        
        # Convert to grayscale
        if len(plate_img.shape) == 3:
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_img
        
        # Apply bilateral filter to reduce noise while preserving edges
        denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(denoised)
        
        # Adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            enhanced, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        return cleaned
    
    def clean_plate_text(self, text):
        """Clean and format license plate text - ABSOLUTELY NO ?? or unknown chars"""
        if not text:
            return ""
        
        # Keep only alphanumeric and uppercase
        cleaned = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        # Minimum length check
        if len(cleaned) < 3 or len(cleaned) > 8:
            return ""
        
        # Reject plates that are all numbers
        if cleaned.isdigit():
            return ""
        
        # Reject plates with only 1 unique character
        if len(set(cleaned)) == 1:
            return ""
        
        # Reject plates starting with 3+ numbers (unlikely for US plates)
        if len(cleaned) >= 3 and cleaned[:3].isdigit():
            return ""
        
        return cleaned
    
    def extract_plate_text(self, plate_img, bbox_key):
        """Extract text from plate image - NEVER returns '??' or unknown placeholders"""
        if plate_img is None or plate_img.size == 0 or plate_img.shape[0] < 15 or plate_img.shape[1] < 50:
            return "", 0.0
        
        try:
            # Try original image first
            result = self.ocr.ocr(plate_img, cls=True)
            
            # If no result, try preprocessed
            if not result or not result[0]:
                processed_plate = self.preprocess_plate(plate_img)
                if processed_plate is not None:
                    result = self.ocr.ocr(processed_plate, cls=True)
            
            current_text = ""
            current_conf = 0.0
            
            if result and result[0]:
                texts = []
                confidences = []
                
                for line in result[0]:
                    text = line[1][0]
                    confidence = line[1][1]
                    
                    # Only accept high-confidence characters
                    if confidence > 0.6:
                        texts.append(text)
                        confidences.append(confidence)
                
                if texts:
                    full_text = ''.join(texts)
                    avg_confidence = sum(confidences) / len(confidences)
                    cleaned_text = self.clean_plate_text(full_text)
                    
                    # Only accept if confidence is high AND text is valid
                    if cleaned_text and avg_confidence >= 0.65 and len(cleaned_text) >= 3:
                        current_text = cleaned_text
                        current_conf = avg_confidence
            
            # Apply temporal smoothing if we have valid text
            if current_text:
                smoothed_text, smoothed_conf = self.smooth_text(bbox_key, current_text, current_conf)
                
                # Final validation - NO partial or low confidence results
                if smoothed_conf >= 0.65 and len(smoothed_text) >= 3:
                    return smoothed_text, smoothed_conf
            
            # NEVER return '??' or any placeholder - just empty string
            return "", 0.0
            
        except Exception as e:
            return "", 0.0
    
    def match_boxes(self, current_boxes):
        """Match current detections with tracked boxes"""
        matched_results = []
        
        for box in current_boxes:
            x1, y1, x2, y2, conf = box
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            best_match = None
            best_distance = float('inf')
            
            for key in self.box_history.keys():
                if len(self.box_history[key]) > 0:
                    last_box = self.box_history[key][-1]
                    last_center = ((last_box[0] + last_box[2]) // 2, (last_box[1] + last_box[3]) // 2)
                    distance = np.sqrt((center[0] - last_center[0])**2 + (center[1] - last_center[1])**2)
                    
                    if distance < 80 and distance < best_distance:
                        best_match = key
                        best_distance = distance
            
            if best_match:
                matched_results.append((best_match, (x1, y1, x2, y2, conf)))
            else:
                new_key = f"plate_{len(self.box_history)}"
                matched_results.append((new_key, (x1, y1, x2, y2, conf)))
        
        return matched_results
    
    def draw_stable_annotation(self, frame, x1, y1, x2, y2, plate_text, detection_conf, ocr_conf, is_stable=False, stability_count=0):
        """Draw TIGHT bounding boxes with NO '??' characters"""
        
        # Color coding
        if is_stable:
            box_color = (0, 255, 0)
            text_bg_color = (0, 200, 0)
            border_thickness = 2
        elif stability_count >= 2:
            box_color = (0, 255, 255)
            text_bg_color = (0, 200, 200)
            border_thickness = 2
        else:
            box_color = (255, 100, 0)
            text_bg_color = (200, 80, 0)
            border_thickness = 2
        
        # Draw EXTREMELY TIGHT bounding box (exactly at detection boundaries)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, border_thickness)
        
        # Prepare label - NEVER show '??' or unknown text
        if plate_text and len(plate_text) >= 3 and ocr_conf >= 0.65:
            if is_stable:
                label = f"✓ {plate_text}"
            else:
                label = f"{plate_text}"
        else:
            # Don't show any text for low confidence detections
            label = None
        
        # Only draw text label if we have valid recognized text
        if label:
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            y_text = y1 - text_h - 8 if y1 - text_h > 0 else y2 + 5
            
            # Draw semi-transparent background
            overlay = frame.copy()
            cv2.rectangle(overlay, 
                         (x1, y_text - 3), 
                         (x1 + text_w + 8, y_text + text_h + 5), 
                         text_bg_color, 
                         -1)
            frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
            
            # Draw text
            cv2.putText(frame, label, (x1 + 4, y_text + text_h), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw confidence as a small percentage (optional)
            conf_text = f"{ocr_conf:.0%}"
            (conf_w, conf_h), _ = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.putText(frame, conf_text, (x2 - conf_w - 4, y2 - 4), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return frame
    
    def process_frame(self, frame, frame_id):
        """Process single frame with EXTREMELY TIGHT bounding boxes (ZERO padding)"""
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        plates_info = []
        
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            
            current_detections = []
            for box, conf in zip(boxes, confidences):
                x1, y1, x2, y2 = map(int, box[:4])
                
                # ZERO PADDING - extremely tight box exactly at detection boundary
                # No padding added whatsoever
                
                # Ensure coordinates are within frame bounds
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)
                
                # Only add if box has reasonable size
                if (x2 - x1) > 30 and (y2 - y1) > 10:
                    current_detections.append((x1, y1, x2, y2, float(conf)))
            
            matched_detections = self.match_boxes(current_detections)
            
            for plate_id, (x1, y1, x2, y2, conf) in matched_detections:
                # Apply spatial smoothing for stability
                smoothed_box = self.smooth_bbox(plate_id, (x1, y1, x2, y2))
                x1, y1, x2, y2 = smoothed_box
                
                # Extract plate region
                plate_region = frame[y1:y2, x1:x2]
                
                plate_text = ""
                ocr_conf = 0.0
                is_stable = False
                stability_count = 0
                
                if plate_region.size > 0 and plate_region.shape[0] >= 15 and plate_region.shape[1] >= 50:
                    plate_text, ocr_conf = self.extract_plate_text(plate_region, plate_id)
                    
                    if plate_text and plate_id in self.text_history:
                        text_history = self.text_history[plate_id]
                        stable_count = sum(1 for t, _ in text_history if t == plate_text)
                        stability_count = stable_count
                        
                        if stable_count >= 3:
                            is_stable = True
                            self.stable_results[plate_text] = {
                                'text': plate_text,
                                'conf': float(ocr_conf),
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'first_seen': int(frame_id - len(text_history)),
                                'last_seen': int(frame_id)
                            }
                    
                    plates_info.append({
                        'id': plate_id,
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'detection_conf': float(conf),
                        'plate_text': plate_text,
                        'ocr_conf': float(ocr_conf),
                        'is_stable': bool(is_stable),
                        'stability_count': int(stability_count)
                    })
                    
                    frame = self.draw_stable_annotation(
                        frame, x1, y1, x2, y2, 
                        plate_text, conf, ocr_conf, is_stable, stability_count
                    )
        
        return frame, plates_info
    
    def add_video_overlay(self, frame, frame_num, total_frames, fps, total_plates, unique_plates, stable_plates):
        """Add information overlay to video frame"""
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (380, 140), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
        
        # Progress bar
        progress = frame_num / total_frames
        bar_width = int(360 * progress)
        cv2.rectangle(frame, (10, 115), (370, 130), (100, 100, 100), -1)
        cv2.rectangle(frame, (10, 115), (10 + bar_width, 130), (0, 255, 0), -1)
        
        # Text info
        cv2.putText(frame, f"Frame: {frame_num}/{total_frames}", (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 55), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(frame, f"Detections: {total_plates}", (20, 75), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(frame, f"Unique: {len(unique_plates)}", (20, 95), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(frame, f"Stable: {len(stable_plates)}", (20, 115), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        return frame

def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {convert_to_serializable(key): convert_to_serializable(value) 
                for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    return obj

def process_single_video(video_path, processor, output_dir):
    """Process a single video file with smoothing"""
    print(f"\n{'='*60}")
    print(f"Processing: {os.path.basename(video_path)}")
    print('='*60)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return None, None
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"📹 Video Info:")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps:.2f}")
    print(f"   Duration: {duration:.2f} seconds")
    
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_video_path = os.path.join(output_dir, f"{video_name}_tight_{timestamp}.mp4")
    output_json_path = os.path.join(output_dir, f"{video_name}_results_{timestamp}.json")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    processor.box_history.clear()
    processor.text_history.clear()
    processor.stable_results.clear()
    
    frame_count = 0
    processed_frames = 0
    all_detections = []
    start_time = time.time()
    
    print("\n🎬 Processing frames with TIGHT boxes and NO placeholders...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        if processor.skip_frames > 1 and frame_count % processor.skip_frames != 0:
            out.write(frame)
            continue
        
        processed_frames += 1
        
        elapsed = time.time() - start_time
        current_fps = processed_frames / elapsed if elapsed > 0 else 0
        
        annotated_frame, plates = processor.process_frame(frame, frame_count)
        
        for plate in plates:
            if plate['plate_text']:
                all_detections.append({
                    'frame': int(frame_count),
                    'timestamp': float(frame_count / fps),
                    'plate_text': plate['plate_text'],
                    'ocr_conf': float(plate['ocr_conf']),
                    'detection_conf': float(plate['detection_conf']),
                    'bbox': [int(x) for x in plate['bbox']],
                    'is_stable': bool(plate['is_stable'])
                })
        
        unique_plates = set([d['plate_text'] for d in all_detections if d['plate_text']])
        stable_plates = set(processor.stable_results.keys())
        
        annotated_frame = processor.add_video_overlay(
            annotated_frame, frame_count, total_frames, current_fps, 
            len(all_detections), unique_plates, stable_plates
        )
        
        out.write(annotated_frame)
        
        if frame_count % 100 == 0:
            progress = (frame_count / total_frames) * 100
            eta = (elapsed / frame_count) * (total_frames - frame_count) if frame_count > 0 else 0
            print(f"   Progress: {progress:.1f}% | Frame: {frame_count}/{total_frames} | ETA: {eta:.1f}s", end='\r')
    
    cap.release()
    out.release()
    
    processing_time = time.time() - start_time
    
    stable_results_serializable = convert_to_serializable(processor.stable_results)
    
    results = {
        'video_file': os.path.basename(video_path),
        'video_info': {
            'resolution': f"{width}x{height}",
            'fps': float(fps),
            'duration': float(duration)
        },
        'processing_info': {
            'skip_frames': processor.skip_frames,
            'processed_frames': int(processed_frames),
            'processing_time': float(processing_time),
            'average_fps': float(processed_frames / processing_time if processing_time > 0 else 0)
        },
        'detection_stats': {
            'total_detections': len(all_detections),
            'unique_plates': list(unique_plates),
            'unique_plates_count': len(unique_plates),
            'stable_plates': list(stable_plates),
            'stable_plates_count': len(stable_plates)
        },
        'stable_plate_details': stable_results_serializable,
        'detections': all_detections
    }
    
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n\n✅ Processing Complete!")
    print(f"   Stable plates detected: {len(stable_plates)}")
    print(f"   Total detections: {len(all_detections)}")
    print(f"   Output saved to: {os.path.basename(output_video_path)}")
    
    return output_video_path, output_json_path

def main():
    # CONFIGURATION
    MODEL_PATH = "models/anpr_system.pt"
    VIDEO_SOURCE = "test_videos/2103099-uhd_3840_2160_30fps.mp4"  # Folder or single video file
    OUTPUT_DIR = "video_results"
    SKIP_FRAMES = 1  # 1 = all frames
    
    print("="*60)
    print("ANPR SYSTEM - TIGHT BOXES | NO '??' PLACEHOLDERS")
    print("="*60)
    print()
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model not found at {MODEL_PATH}")
        return
    
    if not os.path.exists(VIDEO_SOURCE):
        print(f"❌ Error: Video source not found: {VIDEO_SOURCE}")
        return
    
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
    video_files = []
    
    if os.path.isfile(VIDEO_SOURCE):
        if VIDEO_SOURCE.lower().endswith(video_extensions):
            video_files.append(VIDEO_SOURCE)
    else:
        for root, dirs, files in os.walk(VIDEO_SOURCE):
            for file in files:
                if file.lower().endswith(video_extensions):
                    video_files.append(os.path.join(root, file))
    
    if not video_files:
        print(f"❌ No video files found")
        return
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(OUTPUT_DIR, f"tight_run_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"📹 Found {len(video_files)} video(s) to process")
    print(f"📁 Output: {output_dir}\n")
    
    processor = VideoANPRProcessor(MODEL_PATH, device='cpu', skip_frames=SKIP_FRAMES)
    
    for video_path in video_files:
        process_single_video(video_path, processor, output_dir)
    
    print("\n" + "="*60)
    print("✅ All videos processed successfully!")
    print(f"📁 Results saved to: {output_dir}")
    print("="*60)

if __name__ == "__main__":
    main()