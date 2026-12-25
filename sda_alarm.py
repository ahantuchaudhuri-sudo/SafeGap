"""SafeGap: YOLOv8 person tracking with an audio alert."""
import argparse
import csv
import os
from datetime import datetime
import itertools
import math
import time

import cv2
import numpy as np
import pygame
from ultralytics import YOLO


PERSON_HEIGHT_M = 1.7  # assumed average height, used to estimate scale


class ViolationLog:
    def __init__(self, path="violations.csv"):
        self.path = path
        self.last = 0.0

    def record(self, count):
        if count == 0 or time.time() - self.last < 1:
            return
        new_file = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as file:
            writer = csv.writer(file)
            if new_file:
                writer.writerow(["time", "people_too_close"])
            writer.writerow([datetime.now().isoformat(timespec="seconds"), count])
        self.last = time.time()


def make_beep(freq=880, seconds=0.25, rate=44100):
    pygame.mixer.init(frequency=rate, size=-16, channels=1)
    rate, _, channels = pygame.mixer.get_init()
    t = np.arange(int(rate * seconds)) / rate
    wave = (np.sin(2 * np.pi * freq * t) * 12000).astype(np.int16)
    if channels > 1:
        wave = np.column_stack([wave] * channels)
    return pygame.sndarray.make_sound(wave)


def find_violations(boxes, min_distance):
    """Return indexes of people estimated to be closer than min_distance metres."""
    close = set()
    for (i, a), (j, b) in itertools.combinations(enumerate(boxes), 2):
        # distance between foot points (bottom centre of each box)
        pixels = math.hypot((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2, a[3] - b[3])
        avg_height = ((a[3] - a[1]) + (b[3] - b[1])) / 2
        if avg_height > 0 and pixels / avg_height * PERSON_HEIGHT_M < min_distance:
            close.update((i, j))
    return close


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="webcam number, video file or RTSP URL")
    parser.add_argument("--output", help="save annotated video, e.g. out.mp4")
    parser.add_argument("--distance", type=float, default=1.5, help="minimum metres")
    parser.add_argument("--conf", type=float, default=0.4)
    args = parser.parse_args()

    model = YOLO("yolov8n.pt")  # downloads automatically on first run
    beep = make_beep()
    log = ViolationLog()
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")

    writer = None
    previous = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = model.track(frame, persist=True, classes=[0], conf=args.conf, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().tolist()
        ids = result.boxes.id.int().tolist() if result.boxes.id is not None else [None] * len(boxes)
        close = find_violations(boxes, args.distance)

        for i, (box, track_id) in enumerate(zip(boxes, ids)):
            x1, y1, x2, y2 = map(int, box)
            color = (0, 0, 255) if i in close else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            if track_id is not None:
                cv2.putText(frame, f"ID {track_id}", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        log.record(len(close))
        if close and not pygame.mixer.get_busy():
            beep.play()

        now = time.time()
        fps = 1 / max(now - previous, 1e-6)
        previous = now
        cv2.putText(frame, f"Too close: {len(close)}  FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        if close:
            cv2.putText(frame, "VIOLATION - ALARM!", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        if args.output:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*("MJPG" if args.output.lower().endswith(".avi") else "mp4v")),
                                         cap.get(cv2.CAP_PROP_FPS) or 25, (w, h))
            writer.write(frame)

        cv2.imshow("SafeGap (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
