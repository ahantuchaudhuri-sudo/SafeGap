# SafeGap
Social distancing alarm built with Python, YOLOv8 and OpenCV.

**Requirements:** Python 3 and the packages in `requirements.txt`.

    pip install -r requirements.txt
    python sda_alarm.py --source pedestrians.mp4 --output my_output.avi
    streamlit run base_app.py      # webcam
    streamlit run changed_app.py   # uploaded video

`my_output.avi` is created by the first command. Violations are logged to `violations.csv`.
`coco.names.txt` and `yolov3.cfg.txt` are Darknet reference files; this YOLOv8 code does not read them.
The test clip is the first 21 seconds of the OpenCV sample video `vtest.avi`.
