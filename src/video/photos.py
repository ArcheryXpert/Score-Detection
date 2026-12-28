"""Score arrows from photos taken by a phone that stands near the target.

The first photo shows the target without arrows. Every later photo shows one more.
"""
import re
from pathlib import Path

import cv2
import numpy as np

from .arrow import EXTENT, SIZE, find_new_shaft, match_light, nock_direction
from .face import FaceNotFound, apply, fit_face, rectify
from .pipeline import FACE_RADIUS_CM, write_results
from .scoring import line_distance, ring_value

LOOK_SIZE = 900              # longest side of the picture in which the gold is searched
YELLOWS = ((22, 110, 90), (18, 70, 90)), (40, 255, 255)     # vivid first, then washed out
REDS = ((0, 70, 80), (12, 255, 255)), ((165, 70, 80), (180, 255, 255))
MIN_GOLD_PIXELS = 60
MIN_FILL = 0.85              # share of its own ellipse a gold fills
MIN_RED_AROUND = 0.6         # share of the circle at 1.5 times the gold's size
FEATURES = 4000
MATCH_PX = 2.0               # two photos agree on a mark when it lies this close
MIN_MATCHES = 60             # fewer agreeing marks: not the same target
EDGE_PX = 3                  # printed edges may be this many rectified pixels wide out of place
SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_target(photo):
    """Return (centre, (width, height)) in pixels of the largest gold with red around it."""
    scale = min(1.0, LOOK_SIZE / max(photo.shape[:2]))
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, *REDS[0]) | cv2.inRange(hsv, *REDS[1])
    kernel = np.ones((max(3, round(max(small.shape) / 40)) | 1,) * 2, np.uint8)
    for lowest in YELLOWS[0]:
        yellow = cv2.morphologyEx(cv2.inRange(hsv, lowest, YELLOWS[1]), cv2.MORPH_CLOSE, kernel)
        count, labels, stats, centres = cv2.connectedComponentsWithStats(yellow)
        for k in sorted(range(1, count), key=lambda k: -stats[k, cv2.CC_STAT_AREA]):
            if stats[k, cv2.CC_STAT_AREA] < MIN_GOLD_PIXELS:
                break
            if _is_gold(labels == k, centres[k], red):
                return centres[k] / scale, tuple(stats[k, 2:4] / scale)
    raise FaceNotFound("no target face in the photo")


def _is_gold(patch, centre, red):
    spread, directions = np.linalg.eigh(np.cov(np.nonzero(patch)[::-1]))
    if spread[0] <= 0 or np.count_nonzero(patch) < MIN_FILL * 4 * np.pi * np.sqrt(spread.prod()):
        return False
    angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    around = centre + np.stack([np.cos(angles), np.sin(angles)], 1) * 3 * np.sqrt(spread) @ directions.T
    x, y = around.astype(int).T
    inside = (x >= 0) & (y >= 0) & (x < red.shape[1]) & (y < red.shape[0])
    return np.count_nonzero(red[y[inside], x[inside]]) > MIN_RED_AROUND * len(angles)


class FixedCamera:
    """Finds the arrow each new photo adds. The phone may move a little between photos."""

    def __init__(self, empty):
        """empty: photo of the target without arrows; raises FaceNotFound when it shows none."""
        self._to_target, _ = fit_face(empty, *find_target(empty))
        self._marks = self._find_marks(empty)
        self._clean = self._last = rectify(empty, self._to_target, SIZE, EXTENT)

    def _find_marks(self, photo):
        """Recognisable points on the target, at half size: twice as fast and just as exact."""
        grey = cv2.resize(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        angles = np.linspace(0, 2 * np.pi, 90)
        outline = apply(np.linalg.inv(self._to_target), 1.05 * np.stack([np.cos(angles), np.sin(angles)], 1)) / 2
        mask = np.zeros(grey.shape, np.uint8)
        cv2.fillPoly(mask, [outline.astype(np.int32)], 255)
        points, codes = cv2.ORB_create(FEATURES, fastThreshold=10).detectAndCompute(grey, mask)
        return np.array([p.pt for p in points]) * 2 + 0.5, codes

    def _line_up(self, photo):
        """Homography from this photo to target coordinates, through the empty target's photo.

        The marks on the paper line two photos up more exactly than fitting the rings twice.
        """
        (known, known_codes), (seen, seen_codes) = self._marks, self._find_marks(photo)
        if known_codes is not None and seen_codes is not None:
            pairs = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(seen_codes, known_codes)
            if len(pairs) >= MIN_MATCHES:
                h, agree = cv2.findHomography(seen[[p.queryIdx for p in pairs]], known[[p.trainIdx for p in pairs]],
                                              cv2.RANSAC, MATCH_PX)
                if h is not None and np.count_nonzero(agree) >= MIN_MATCHES:
                    return self._to_target @ h
        raise FaceNotFound("the photo does not show the same target from about the same place")

    def add(self, photo):
        """Return (Impact of the new arrow or None, the target seen straight on)."""
        h = self._line_up(photo)
        now = rectify(photo, h, SIZE, EXTENT)
        before, clean = match_light(self._last, now), match_light(self._clean, now)
        # Taking the darkest neighbour hides printed edges that are a hair out of place.
        before = cv2.erode(before, np.ones((EDGE_PX, EDGE_PX), np.uint8))
        self._last = now
        return find_new_shaft(before, now, clean, nock_direction(h)), now


def _read(path):
    photo = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        raise ValueError(f"cannot read photo: {path}")
    return photo


def score_photos(folder, output):
    """Score a folder of photos in the order of the numbers in their names; write and return the result."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"folder not found: {folder}")
    paths = sorted((p for p in folder.iterdir() if p.suffix.lower() in SUFFIXES),
                   key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name.lower())])
    if len(paths) < 2:
        raise ValueError("at least two photos are needed: the empty target, then one per arrow")
    camera, arrows, pictures, warnings = FixedCamera(_read(paths[0])), [], [], []
    for number, path in enumerate(paths[1:], 1):
        photo, problem = _read(path), "no new arrow found in the gold, red or blue"
        try:
            impact, picture = camera.add(photo)
        except FaceNotFound as error:
            impact, picture, problem = None, photo, str(error)
        arrow = {"id": number, "photo": path.name, "set": 1, "number": number, "team": None, "x": None, "y": None,
                 "radius_cm": None, "line_cm": None, "score": None, "check": "not shown"}
        if impact:
            arrow.update(x=round(impact.x, 4), y=round(impact.y, 4), score=ring_value(impact.radius),
                         radius_cm=round(impact.radius * FACE_RADIUS_CM, 1),
                         line_cm=round(line_distance(impact.radius) * FACE_RADIUS_CM, 1))
        else:
            warnings.append(f"{path.name}: {problem}.")
        arrows.append(arrow)
        pictures.append(picture)
    result = {"title": folder.name, "teams": [], "set_points": {}, "sets": [], "arrows": arrows, "warnings": warnings}
    write_results(result, pictures, Path(output) / re.sub(r"[^\w-]+", "-", folder.name).strip("-"))
    return result
