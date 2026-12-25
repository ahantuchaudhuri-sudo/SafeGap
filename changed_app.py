"""SafeGap for uploaded videos. Run with: streamlit run changed_app.py"""
import tempfile

import cv2
import pygame
import streamlit as st
from ultralytics import YOLO

from sda_alarm import find_violations, make_beep
from violation_log import ViolationLog

st.title("SafeGap: Video Check")
upload = st.file_uploader("Video", type=["mp4", "avi", "mov"])
distance = st.slider("Minimum distance (metres)", 0.5, 3.0, 1.5, 0.1)
run = st.checkbox("Run")
frame_window = st.empty()
status = st.empty()

if run and upload:
    model = YOLO("yolov8n.pt")
    beep = make_beep()
    log = ViolationLog()
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp.write(upload.getvalue())
    temp.close()
    camera = cv2.VideoCapture(temp.name)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                st.success("Video finished.")
                break
            result = model.track(frame, persist=True, classes=[0], conf=0.4, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().tolist()
            close = find_violations(boxes, distance)
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                color = (0, 0, 255) if i in close else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            log.record(len(close))
            if close and not pygame.mixer.get_busy():
                beep.play()
            frame_window.image(frame, channels="BGR")
            status.write(f"People: {len(boxes)} | Too close: {len(close)}")
    finally:
        camera.release()
else:
    status.write("Stopped")
