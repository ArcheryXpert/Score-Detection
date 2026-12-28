"""Find the target close-ups in a broadcast: one per arrow shot."""
from dataclasses import dataclass

import cv2
import numpy as np

SCAN_STEP = 5            # look at every 5th frame
SCAN_SIZE = (320, 180)
MAX_GAP_FRAMES = 10      # detector dropouts shorter than this do not split a shot
MAX_CENTRE_JUMP = 0.03   # fraction of frame width; larger means a different camera
MIN_SECONDS = 0.6
MIN_SATURATION = 50      # colours wash out when the target stands in the sun
MIN_GOLD_AREA = 300      # px at SCAN_SIZE; smaller golds are wide shots, not close-ups


@dataclass
class Shot:
    start: int           # first and last frame index showing the target
    end: int
    centre: tuple[float, float]   # gold centre in full-resolution pixels
    gold: tuple[float, float]     # gold width and height in pixels


def find_gold(frame):
    """Return (cx, cy, w, h) of a close-up gold in full-resolution pixels, or None."""
    fh, fw = frame.shape[:2]
    small = cv2.resize(frame, SCAN_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (18, MIN_SATURATION, 120), (36, 255, 255))
    n, _, stats, centroids = cv2.connectedComponentsWithStats(yellow)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    _, _, w, h, area = stats[k]
    if area < MIN_GOLD_AREA or area / (w * h * np.pi / 4) < 0.75 or not 0.7 < w / h < 1.5:
        return None
    red = cv2.inRange(hsv, (0, MIN_SATURATION, 90), (10, 255, 255)) | cv2.inRange(hsv, (168, MIN_SATURATION, 90), (180, 255, 255))
    cx, cy = centroids[k]
    t = np.arange(0, 2 * np.pi, np.pi / 12)
    px = (cx + 0.75 * w * np.cos(t)).astype(int)
    py = (cy + 0.75 * h * np.sin(t)).astype(int)
    inside = (px >= 0) & (px < SCAN_SIZE[0]) & (py >= 0) & (py < SCAN_SIZE[1])
    if np.count_nonzero(red[py[inside], px[inside]]) < 18:
        return None
    sx, sy = fw / SCAN_SIZE[0], fh / SCAN_SIZE[1]
    return cx * sx, cy * sy, w * sx, h * sy


def group_shots(detections, fps, frame_width):
    """Merge (frame_index, gold) detections into shots."""
    shots = []
    for i, (cx, cy, w, h) in detections:
        last = shots[-1] if shots else None
        if last and i - last.end <= MAX_GAP_FRAMES and abs(cx - last.centre[0]) < MAX_CENTRE_JUMP * frame_width:
            last.end = i
        else:
            shots.append(Shot(i, i, (cx, cy), (w, h)))
    return [s for s in shots if (s.end - s.start) / fps >= MIN_SECONDS]
