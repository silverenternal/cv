"""Open an OpenCV camera index on Windows or a V4L2 device on Linux."""
import sys

import cv2

DEFAULT_DEVICE = "0" if sys.platform == "win32" else "/dev/video0"


def video_capture(device):
    if sys.platform == "win32":
        if not str(device).isdecimal():
            raise ValueError("Use a numeric Windows camera index, for example 0 or 1.")
        return cv2.VideoCapture(int(device), cv2.CAP_DSHOW)
    return cv2.VideoCapture(device, cv2.CAP_V4L2)
