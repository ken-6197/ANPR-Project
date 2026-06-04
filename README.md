# ANPR System Project

## Folder Structure
- models/ - Place your YOLOv8 model (anpr_system.pt) here
- 	est_images/ - Add test images with license plates
- output_images/ - Processed images with detected plates
- 	est_videos/ - Add test videos for processing
- output_videos/ - Processed videos with detected plates
- live_captures/ - Screenshots from live stream
- logs/ - Log files
- config/ - Configuration files

## How to Run
1. Place your model in models/anpr_system.pt
2. Add test images to 	est_images/
3. Run: python main.py

## Requirements
Python 3.12 with packages: ultralytics, opencv, paddleocr, etc.
