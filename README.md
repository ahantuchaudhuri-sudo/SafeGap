# SafeGap

Social distancing alarm built with Python, YOLOv8 and OpenCV.

## Features
- Detects and tracks people in webcam or video input
- Estimates the distance between people and marks those too close in red
- Shows a warning and sounds an alarm
- Logs violations to `violations.csv`

## Setup (macOS / Linux)
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Setup (Windows)
Run these in PowerShell:
```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
If activation is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

## Run
```
python sda_alarm.py                                   # webcam
python sda_alarm.py --source pedestrians.mp4 --output my_output.avi
streamlit run base_app.py                             # webcam in browser
streamlit run changed_app.py                          # upload a video
```

## Limitation
Distance is estimated from bounding-box height, assuming people are 1.7 m tall
and fully visible. It is approximate.

## Credits
- `pedestrians.mp4` is the first 21 seconds of the OpenCV sample video `vtest.avi`
- The sound in the uploaded `my_output.avi` was added after processing
- `coco.names.txt` and `yolov3.cfg.txt` are Darknet reference files and are not used by the code
