"""Save violations to a CSV file, at most once per second."""
import csv
import os
import time
from datetime import datetime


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
