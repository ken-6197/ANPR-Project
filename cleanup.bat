@echo off
echo Cleaning output folders...
rmdir /s /q output_images 2>nul
rmdir /s /q output_videos 2>nul
rmdir /s /q live_captures 2>nul
mkdir output_images 2>nul
mkdir output_videos 2>nul
mkdir live_captures 2>nul
echo Cleanup complete!
pause
