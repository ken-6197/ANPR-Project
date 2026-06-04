import cv2
from ultralytics import YOLO
from paddleocr import PaddleOCR
import os
import re
import json
from datetime import datetime
import numpy as np
from collections import OrderedDict

# ============================================
# USER CONFIGURATION SECTION
# ============================================

MODEL_PATH = os.path.join("models", "anpr_system.pt")
SOURCE_PATH = "test_images/test_images/archive/vid-2/frame-4095.jpg"  # YOUR INPUT IMAGE
OUTPUT_DIR = "results"
DEVICE = 'cpu'

# ============================================

class ANPRImageProcessor:
    def __init__(self, model_path, device='cpu'):
        print(f"Loading YOLOv8 model from: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = 0.35  # Lowered for better detection
        self.device = device
        
        print("Initializing PaddleOCR...")
        self.ocr = PaddleOCR(
            use_angle_cls=True, 
            lang='en', 
            use_gpu=(device=='cuda'), 
            show_log=False
        )
        print("✓ ANPR system ready!\n")
    
    def preprocess_plate(self, plate_img):
        """Enhanced preprocessing for different coloured plates"""
        if plate_img is None or plate_img.size == 0:
            return None
        
        # Store original for reference
        original = plate_img.copy()
        
        # Convert to HSV for better colour handling
        if len(plate_img.shape) == 3:
            hsv = cv2.cvtColor(plate_img, cv2.COLOR_BGR2HSV)
            
            # Increase saturation for better colour distinction
            hsv[:, :, 1] = cv2.multiply(hsv[:, :, 1], 1.5)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255).astype(np.uint8)
            plate_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_img
        
        # Aggressive resizing for small text
        h, w = gray.shape
        if w < 400 or h < 60:
            scale = max(2, int(500 / w) if w > 0 else 2)
            gray = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        
        # Multiple denoising techniques
        denoised = cv2.bilateralFilter(gray, 11, 90, 90)
        denoised = cv2.GaussianBlur(denoised, (3, 3), 0)
        
        # CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6))
        enhanced = clahe.apply(denoised)
        
        # Try multiple threshold methods
        # Method 1: Adaptive threshold
        thresh1 = cv2.adaptiveThreshold(enhanced, 255, 
                                        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                        cv2.THRESH_BINARY, 15, 5)
        
        # Method 2: Otsu threshold
        _, thresh2 = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Method 3: Simple threshold with mean value
        mean_val = np.mean(enhanced)
        _, thresh3 = cv2.threshold(enhanced, mean_val * 0.6, 255, cv2.THRESH_BINARY)
        
        # Method 4: Morphological gradient for edge enhancement
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        gradient = cv2.morphologyEx(enhanced, cv2.MORPH_GRADIENT, kernel)
        _, thresh4 = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Pick the best threshold based on text clarity
        thresholds = [thresh1, thresh2, thresh3, thresh4]
        best_thresh = thresh2  # default
        best_score = 0
        
        for thresh in thresholds:
            # Count non-zero pixels (potential text)
            text_pixels = np.count_nonzero(thresh)
            # Count edges
            edges = cv2.Canny(thresh, 50, 150)
            edge_count = np.count_nonzero(edges)
            score = text_pixels * 0.001 + edge_count * 0.01
            if score > best_score:
                best_score = score
                best_thresh = thresh
        
        # Morphological operations to clean
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(best_thresh, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        # Sharpen the result
        sharpen_kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(cleaned, -1, sharpen_kernel)
        
        return sharpened
    
    def get_characters_with_positions(self, plate_img):
        """Extract characters with their exact positions"""
        if plate_img is None or plate_img.size == 0:
            return []
        
        # Try multiple preprocessing methods for better character detection
        processed_versions = []
        
        # Version 1: Standard preprocessing
        proc1 = self.preprocess_plate(plate_img)
        if proc1 is not None:
            processed_versions.append(proc1)
        
        # Version 2: Inverted colours (for dark text on light background)
        if len(plate_img.shape) == 3:
            inverted = cv2.bitwise_not(plate_img)
            proc2 = self.preprocess_plate(inverted)
            if proc2 is not None:
                processed_versions.append(proc2)
        
        all_char_regions = []
        
        for processed in processed_versions:
            h, w = processed.shape
            
            # Multiple threshold methods for contour detection
            _, binary_otsu = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            binary_adapt = cv2.adaptiveThreshold(processed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                  cv2.THRESH_BINARY_INV, 15, 8)
            
            for binary in [binary_otsu, binary_adapt]:
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    x, y, cw, ch = cv2.boundingRect(contour)
                    
                    # More flexible filtering for different plate colours
                    if (ch > h * 0.25 and           # Height at least 25% of plate height
                        cw > 6 and                   # Minimum width
                        cw < w * 0.35 and            # Maximum width
                        ch > cw * 0.4 and            # Not too wide
                        ch < cw * 4):                # Not too tall
                        
                        pad = 5
                        x1 = max(0, x - pad)
                        y1 = max(0, y - pad)
                        x2 = min(w, x + cw + pad)
                        y2 = min(h, y + ch + pad)
                        
                        char_img = processed[y1:y2, x1:x2]
                        
                        if char_img.size > 0:
                            char_img = cv2.resize(char_img, (35, 45))
                            
                            all_char_regions.append({
                                'x': x,
                                'y': y,
                                'width': cw,
                                'height': ch,
                                'image': char_img
                            })
        
        # Remove overlapping regions
        all_char_regions = self.remove_overlapping_regions(all_char_regions)
        
        # Sort by x position
        all_char_regions.sort(key=lambda r: r['x'])
        
        return all_char_regions
    
    def remove_overlapping_regions(self, regions):
        """Remove overlapping character regions"""
        if not regions:
            return []
        
        filtered = []
        regions_sorted = sorted(regions, key=lambda r: r['x'])
        
        for current in regions_sorted:
            overlap = False
            
            for kept in filtered:
                x_overlap = max(0, min(current['x'] + current['width'], 
                                       kept['x'] + kept['width']) - 
                                   max(current['x'], kept['x']))
                
                min_width = min(current['width'], kept['width'])
                if min_width > 0 and x_overlap / min_width > 0.5:
                    overlap = True
                    break
            
            if not overlap:
                filtered.append(current)
        
        return filtered
    
    def recognize_single_character(self, char_img):
        """Recognize a single character with high accuracy"""
        if char_img is None or char_img.size == 0:
            return "", 0
        
        best_char = ""
        best_conf = 0
        
        # Try multiple variations
        variations = [
            char_img,
            cv2.bitwise_not(char_img),
            cv2.GaussianBlur(char_img, (3, 3), 0),
            cv2.dilate(char_img, np.ones((2, 2), np.uint8), iterations=1)
        ]
        
        for img in variations:
            result = self.ocr.ocr(img, cls=True)
            if result and result[0]:
                for line in result[0]:
                    if line and len(line[1][0]) == 1:
                        char = line[1][0].upper()
                        conf = line[1][1]
                        if conf > best_conf:
                            best_char = char
                            best_conf = conf
        
        return best_char, best_conf
    
    def extract_plate_text(self, plate_img):
        """Extract plate text using position-based character detection"""
        if plate_img is None or plate_img.size == 0:
            return "", 0
        
        print(f"    Debug: Plate size = {plate_img.shape}")
        
        # Try direct OCR first (faster for clear plates)
        direct_result = self.try_direct_ocr(plate_img)
        if direct_result[0] and len(direct_result[0]) >= 4:
            print(f"    → Direct OCR successful: '{direct_result[0]}'")
            return direct_result
        
        # Method 1: Position-based character extraction
        char_regions = self.get_characters_with_positions(plate_img)
        print(f"    → Found {len(char_regions)} unique character regions")
        
        if len(char_regions) >= 3:
            recognized = []
            confidences = []
            
            for i, region in enumerate(char_regions):
                char, conf = self.recognize_single_character(region['image'])
                if char and conf > 0.45:  # Lowered threshold
                    recognized.append(char)
                    confidences.append(conf)
                    print(f"       Char {i+1}: '{char}' (x:{region['x']}, conf:{conf:.2f})")
            
            if len(recognized) >= 3:
                plate_text = ''.join(recognized)
                avg_conf = sum(confidences) / len(confidences)
                
                plate_text = self.clean_plate_text(plate_text)
                print(f"    → Combined text: '{plate_text}'")
                
                if len(plate_text) >= 4:
                    return plate_text, avg_conf
        
        return "", 0
    
    def try_direct_ocr(self, plate_img):
        """Try direct OCR on the plate image"""
        # Try multiple preprocessing approaches
        approaches = [
            ("original", plate_img),
            ("grayscale", cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY) if len(plate_img.shape) == 3 else plate_img),
            ("preprocessed", self.preprocess_plate(plate_img)),
            ("inverted", cv2.bitwise_not(plate_img) if len(plate_img.shape) == 3 else cv2.bitwise_not(plate_img))
        ]
        
        best_text = ""
        best_conf = 0
        
        for name, img in approaches:
            if img is None:
                continue
            
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
            try:
                result = self.ocr.ocr(img, cls=True)
                if result and result[0]:
                    texts = []
                    confs = []
                    for line in result[0]:
                        if line:
                            texts.append(line[1][0])
                            confs.append(line[1][1])
                    
                    if texts:
                        full_text = ''.join(texts)
                        avg_conf = sum(confs) / len(confs)
                        cleaned = self.clean_plate_text(full_text)
                        if cleaned and avg_conf > best_conf:
                            best_text = cleaned
                            best_conf = avg_conf
            except:
                pass
        
        return best_text, best_conf
    
    def clean_plate_text(self, text):
        """Clean and deduplicate plate text - works for various formats"""
        if not text:
            return ""
        
        # Remove any non-alphanumeric and convert to upper
        cleaned = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        # Remove consecutive duplicates (but keep legitimate repeats)
        result = []
        prev_char = ''
        repeat_count = 0
        for char in cleaned:
            if char == prev_char:
                repeat_count += 1
                # Keep at most 2 repeats for characters that might repeat legitimately
                if repeat_count <= 2:
                    result.append(char)
            else:
                result.append(char)
                prev_char = char
                repeat_count = 0
        
        cleaned = ''.join(result)
        
        # General cleaning
        if len(cleaned) > 15:
            # Try to find a reasonable substring
            match = re.search(r'([A-Z0-9]{6,12})', cleaned)
            if match:
                cleaned = match.group(1)
        
        # Accept plates with 4-12 characters
        if 4 <= len(cleaned) <= 12:
            return cleaned
        
        return cleaned[:12] if cleaned else ""
    
    def detect_and_read_plate(self, image):
        """Detect plates and read text"""
        result_image = image.copy()
        results = self.model(image, conf=self.conf_threshold)
        plates_info = []
        
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            
            for idx, (box, conf) in enumerate(zip(boxes, confidences)):
                x1, y1, x2, y2 = map(int, box[:4])
                
                # Moderate padding
                padding = 15
                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(image.shape[1], x2 + padding)
                y2 = min(image.shape[0], y2 + padding)
                
                plate_region = image[y1:y2, x1:x2]
                
                if plate_region.size > 0:
                    print(f"\n  📍 Processing plate {idx+1}...")
                    plate_text, ocr_conf = self.extract_plate_text(plate_region)
                    
                    plates_info.append({
                        'id': idx + 1,
                        'bbox': (x1, y1, x2, y2),
                        'detection_conf': float(conf),
                        'plate_text': plate_text,
                        'ocr_conf': ocr_conf
                    })
                    
                    # Draw annotation with color based on success
                    if plate_text:
                        color = (0, 255, 0)
                        label = f"{plate_text} ({ocr_conf:.0%})"
                        print(f"\n  ✅ SUCCESS!")
                        print(f"     Plate Text: {plate_text}")
                        print(f"     OCR Confidence: {ocr_conf:.2f}")
                    else:
                        color = (0, 0, 255)
                        label = f"Plate Detected ({conf:.0%})"
                        print(f"\n  ⚠️  Plate detected but text not recognized")
                    
                    cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(result_image, label, (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                    print(f"     Detection Confidence: {conf:.2f}")
        
        return result_image, plates_info


def get_image_files(source_path):
    """Get all image files from path"""
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp')
    image_files = []
    
    if not os.path.exists(source_path):
        return image_files
    
    if os.path.isfile(source_path):
        if source_path.lower().endswith(image_extensions):
            image_files.append(source_path)
    else:
        for root, dirs, files in os.walk(source_path):
            for file in files:
                if file.lower().endswith(image_extensions):
                    image_files.append(os.path.join(root, file))
    
    return image_files


def main():
    print("="*60)
    print("ANPR SYSTEM - ENHANCED FOR ALL PLATE COLOURS")
    print("="*60)
    print(f"Input: {SOURCE_PATH}")
    print(f"Output: {OUTPUT_DIR}")
    print()
    
    # Check paths
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        return
    
    if not os.path.exists(SOURCE_PATH):
        print(f"❌ Source not found: {SOURCE_PATH}")
        return
    
    # Get images
    image_files = get_image_files(SOURCE_PATH)
    if not image_files:
        print(f"❌ No images found")
        return
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(OUTPUT_DIR, f"run_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"📸 Found {len(image_files)} image(s)")
    print(f"📁 Output: {output_dir}\n")
    
    # Initialize processor
    processor = ANPRImageProcessor(MODEL_PATH, device=DEVICE)
    
    all_results = []
    
    # Process each image
    for img_path in image_files:
        print(f"\n{'='*50}")
        print(f"Processing: {os.path.basename(img_path)}")
        print(f"{'='*50}")
        
        image = cv2.imread(img_path)
        if image is None:
            print("  ❌ Failed to load")
            continue
        
        # Process
        result_image, plates = processor.detect_and_read_plate(image)
        
        # Save
        output_filename = f"{os.path.splitext(os.path.basename(img_path))[0]}_result.jpg"
        output_path = os.path.join(output_dir, output_filename)
        cv2.imwrite(output_path, result_image)
        
        # Save results JSON
        results_path = output_path.replace('.jpg', '.json')
        with open(results_path, 'w') as f:
            json.dump({
                'image': os.path.basename(img_path),
                'timestamp': timestamp,
                'plates': plates
            }, f, indent=2)
        
        all_results.extend(plates)
        
        print(f"\n  💾 Saved: {output_path}")
    
    # Print final summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    for plate in all_results:
        if plate['plate_text']:
            print(f"✅ {plate['plate_text']} (Confidence: {plate['ocr_conf']:.2f})")
        else:
            print(f"⚠️  No text read (Detection: {plate['detection_conf']:.2f})")
    print(f"\n📁 Results saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()