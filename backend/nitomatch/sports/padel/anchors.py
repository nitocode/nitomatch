"""Service lines stay visible when the near back wall is out of frame."""

import cv2
import numpy as np

from .court import CORNERS, NET_Y, SERVICE_FROM_NET, WIDTH, Court


def outer(clicks):
    a, b = NET_Y - SERVICE_FROM_NET, NET_Y + SERVICE_FROM_NET
    marks = np.float32([[0, a], [WIDTH, a], [WIDTH, b], [0, b]])
    transform = cv2.getPerspectiveTransform(marks, np.float32(clicks))
    return Court._apply(transform, CORNERS)
