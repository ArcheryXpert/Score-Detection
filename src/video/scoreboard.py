"""Read the on-screen scoreboard: who is shooting and what each arrow officially scored.

The layout is learned from the video. Two names that stay in one place next to numbers
are the two sides (countries or athletes). The two number columns that are always
there are the running set total and the set points.
"""
import re
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

LAYOUT_SAMPLES = 40
SAMPLE_SECONDS = 0.5
HOLD_SAMPLES = 3            # a new number must stay this long to count
MIN_PRESENCE = 0.4          # share of samples in which a name is visible
MIN_NUMBER_PRESENCE = 0.2   # share of a name's samples in which a number beside it is read alone
UI_WORDS = re.compile(r"SET|WIN|MAX|PTS|TOTAL|SCAN|SUBSCRIBE|WATCH|ARROW|TARGET|MEASURE|SHOOT", re.I)
SHOOT_OFF = re.compile(r"SHOOT\W*OFF", re.I)
MAX_SET_TOTAL = 60
MAX_LINE_GAP = 0.5          # between the two lines of one name, in line heights
MAX_REVISION = 2            # a judge's correction moves a total by no more than this
MIN_WHITE = 110             # brightness of a white digit in its darkest colour channel
MIN_DIGIT_PIXELS = 15
GAIN_GREEN = (40, 120, 120), (80, 255, 255)   # HSV range of the chevron beside points just gained
GAIN_SHARE = 0.003, 0.15      # share of the cell the chevron fills
ZERO_LOOKALIKES = "。OoＯ○"  # how the recogniser reads a zero that stands alone


class ScoreboardNotFound(ValueError):
    pass


@dataclass(frozen=True)
class Side:
    name: str
    total: tuple            # x0, y0, x1, y1 of the running set total
    set_points: tuple


@dataclass(frozen=True)
class ScoreEvent:
    time: float
    side: int               # 0 or 1
    set_number: int
    points: int             # change of the set total; negative after a correction


def _clusters(readings, wanted, width, least):
    """Group text that appears in one place at least `least` times; most frequent first."""
    groups = []
    for boxes in readings:
        for x0, y0, x1, y1, text in boxes:
            if not wanted(text):
                continue
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            for g in groups:
                if abs(g["cx"] - cx) < 0.015 * width and abs(g["cy"] - cy) < 0.008 * width:
                    g["items"].append((x0, y0, x1, y1, text))
                    break
            else:
                groups.append({"cx": cx, "cy": cy, "items": [(x0, y0, x1, y1, text)]})
    return sorted((g for g in groups if len(g["items"]) >= least), key=lambda g: -len(g["items"]))


def _text(group):
    return Counter(i[4] for i in group["items"]).most_common(1)[0][0]


def _letters(text):
    return len(re.findall(r"[^\W\d_]", text))


def _separate_rows(a, b, numbers):
    """Whether two lines each have their own numbers; numbers beside a two-line name stand between its lines."""
    near = abs(a["cy"] - b["cy"]) / 4
    return all(sum(abs(c["cy"] - line["cy"]) < near for c in numbers) >= 2 for line in (a, b))


def _join_lines(names, numbers):
    """Join a first name and the family name right below it into one name."""
    joined = []
    for name in sorted(names, key=lambda n: n["cy"]):
        x0, y0, x1, y1 = np.median([i[:4] for i in name["items"]], axis=0)
        for k, other in enumerate(joined):
            a0, b0, a1, b1 = np.median([i[:4] for i in other["items"]], axis=0)
            if (y0 - b1 < MAX_LINE_GAP * (b1 - b0) and x0 < a1 and a0 < x1
                    and not _separate_rows(name, other, numbers)):
                box = min(x0, a0), b0, max(x1, a1), y1
                count = min(len(name["items"]), len(other["items"]))
                joined[k] = {"cx": (box[0] + box[2]) / 2, "cy": (b0 + y1) / 2,
                             "items": [(*box, f"{_text(other)} {_text(name)}")] * count}
                break
        else:
            joined.append(name)
    return sorted(joined, key=lambda g: -len(g["items"]))


def _box(group, width):
    x0, y0, x1, y1 = np.array([i[:4] for i in group["items"]]).T
    pad = 0.006 * width
    # Percentiles, because now and then the recogniser includes a divider or a neighbour.
    return tuple(int(v) for v in (np.percentile(x0, 10) - pad, np.median(y0) - pad / 2,
                                  np.percentile(x1, 90) + pad, np.median(y1) + pad / 2))


def graphic_box(sides, names, width):
    """Box around the whole scoreboard, including the strips above and below it."""
    boxes = np.array([b for s in sides for b in (s.total, s.set_points)] + [_box(n, width) for n in names])
    margin = 0.03 * width
    x0, y0 = boxes[:, :2].min(axis=0) - margin
    x1, y1 = boxes[:, 2:].max(axis=0) + margin
    return int(max(x0, 0)), int(max(y0, 0)), int(x1), int(y1)


def find_layout(readings, width):
    """Return ([Side, Side], box of the graphic) from text readings [(x0, y0, x1, y1, text), ...]."""
    same_row = lambda a, b: abs(a["cy"] - b["cy"]) < 0.012 * width
    lines = _clusters(readings, lambda t: _letters(t) >= 2 and not UI_WORDS.search(t), width,
                      MIN_PRESENCE * len(readings))
    if not lines:
        raise ScoreboardNotFound("no names stay in one place")
    # Neighbouring numbers are often read as one, so a column is seen alone less often than a name.
    numbers = _clusters(readings, lambda t: re.fullmatch(r"\d{1,2}", t), width,
                        MIN_NUMBER_PRESENCE * len(lines[0]["items"]))
    names = [n for n in _join_lines(lines, numbers) if _letters(_text(n)) >= 3]     # AN SAN, but not AN
    names = [n for n in names if sum(same_row(n, c) for c in numbers) >= 2][:2]
    if len(names) < 2:
        raise ScoreboardNotFound("no pair of names with two number columns each was found")

    a, b = names
    if same_row(a, b):      # NAME total sets | sets total NAME
        names = sorted(names, key=lambda n: n["cx"])
        row = [c for c in numbers if same_row(a, c)]
        middle = (a["cx"] + b["cx"]) / 2
        columns = [sorted((c for c in row if (c["cx"] < middle) == (n["cx"] < middle)),
                          key=lambda c: abs(c["cx"] - n["cx"]))[:2] for n in names]
    else:                   # NAME arrow arrow ... total sets, one row per side
        names = sorted(names, key=lambda n: n["cy"])
        columns = [sorted((c for c in numbers if same_row(n, c)), key=lambda c: c["cx"])[-2:]
                   for n in names]
    if any(len(c) < 2 for c in columns):
        raise ScoreboardNotFound("the set total or set points column is missing")
    sides = [Side(_text(n), *(_box(c, width) for c in cols))
             for n, cols in zip(names, columns)]
    return sides, graphic_box(sides, names, width)


def shoot_off_boxes(sides, width):
    """Boxes of the two shoot-off scores, which stand either side of the scoreboard's middle.

    Only known for a scoreboard with the sides next to each other; None otherwise.
    """
    a, b = (s.set_points for s in sides)
    if a[3] < b[1] or b[3] < a[1]:
        return None
    middle, y = (a[0] + a[2] + b[0] + b[2]) / 4, (a[1] + a[3]) / 2
    near, far, half = 0.007 * width, 0.031 * width, 0.013 * width
    return [tuple(int(v) for v in (x0, y - half, x1, y + half))
            for x0, x1 in ((middle - far, middle - near), (middle + near, middle + far))]


class Reader:
    """OCR wrapper that skips cells whose picture has not changed."""

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self._ocr = RapidOCR()
        self._last = {}

    def full_frame(self, frame):
        found, _ = self._ocr(frame, use_cls=False)       # television text is upright
        return [(*b[0], *b[2], text.strip()) for b, text, _ in found or []]

    def number(self, frame, box):
        x0, y0, x1, y1 = box
        cell = frame[max(y0, 0):y1, max(x0, 0):x1]
        seen = self._last.get(box)
        if seen is not None and np.abs(cell.astype(int) - seen[0]).mean() < 2.5:
            return seen[1]
        value = None if shows_gain(cell) else self._recognise(
            cv2.resize(cell, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        self._last[box] = (cell.astype(int), value)
        return value

    def boxed_number(self, frame, box):
        """Read white digits in a small frame, whose edges the recogniser would take for strokes."""
        x0, y0, x1, y1 = box
        white = frame[y0:y1, x0:x1][3:-3, 3:-3].min(axis=2)
        ys, xs = np.nonzero(white > MIN_WHITE)
        if len(xs) < MIN_DIGIT_PIXELS:
            return None
        digits = white[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h = len(digits)
        digits = cv2.copyMakeBorder(digits, h // 3, h // 3, h // 2, h // 2, cv2.BORDER_CONSTANT)
        big = cv2.resize(digits, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        return self._recognise(cv2.cvtColor(big, cv2.COLOR_GRAY2BGR))

    def _recognise(self, picture):
        found, _ = self._ocr(picture, use_det=False, use_cls=False)
        text, confidence = (found[0][0].strip(), float(found[0][1])) if found else ("", 0.0)
        if re.fullmatch(r"\d{1,2}", text) and confidence > 0.6:
            return int(text)
        return 0 if len(text) == 1 and text in ZERO_LOOKALIKES else None


def shows_gain(cell):
    """Whether a small green chevron marks the number as the points of one arrow, not the total."""
    if not cell.size:
        return False
    green = cv2.inRange(cv2.cvtColor(cell, cv2.COLOR_BGR2HSV), *GAIN_GREEN)
    return GAIN_SHARE[0] <= np.count_nonzero(green) / green.size <= GAIN_SHARE[1]


def held(values):
    """Replace unreadable or fleeting values with the last one that was held."""
    out, current = [], None
    for i, v in enumerate(values):
        if v is not None and v != current and all(w == v for w in values[i:i + HOLD_SAMPLES]):
            current = v
        out.append(current)
    return out


def score_events(times, totals):
    """Return (one ScoreEvent per change of a set total, times at which a new set began).

    Both totals fall when a set starts, but the graphic may update them a moment apart.
    """
    series = [held(t) for t in totals]
    events, set_starts, previous = [], [], [0, 0]
    waiting = None          # the side whose total has not fallen yet for the current set
    for i, time in enumerate(times):
        for side in (0, 1):
            value = series[side][i]
            if value is None or value == previous[side] or value > MAX_SET_TOTAL:
                continue
            if value < previous[side] - MAX_REVISION:
                if waiting == side:
                    waiting = None
                else:
                    # Points already there were shot while the board was hidden, so the set began before.
                    old = [t for t, total in zip(times[:i], totals[side]) if total == previous[side]]
                    set_starts.append(old[-1] if value and old else time)
                    waiting = 1 - side
                previous[side] = 0
            if value != previous[side]:
                events.append(ScoreEvent(time, side, len(set_starts) + 1, value - previous[side]))
            previous[side] = value
    return events, set_starts


def set_points_won(times, set_points, events):
    """Return {set number: (points of side 0, points of side 1)} where the board makes it clear.

    A set hands out two points: 2-0, 1-1 or 0-2. Anything else means a reading is missing.
    """
    series = [held(c) for c in set_points]
    first_score = {}
    for e in events:
        first_score.setdefault(e.set_number, e.time)
    won, before = {}, (0, 0)
    for number in sorted(first_score):
        # The points of a set stand on the board until the next set's first score.
        until = first_score.get(number + 1, float("inf"))
        now = [next((v for t, v in zip(reversed(times), reversed(s)) if t < until and v is not None), None)
               for s in series]
        if None in now:
            continue
        gain = now[0] - before[0], now[1] - before[1]
        if min(gain) >= 0 and sum(gain) == 2:
            won[number] = gain
        before = tuple(now)
    return won
