"""Locate a newly landed arrow by comparing the target before and after it."""
from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np

EXTENT = 0.62            # rectified picture covers +-0.62 target radii (gold, red, blue)
SIZE = 1200
PX = SIZE / (2 * EXTENT)       # rectified pixels per target radius
DARKENING = 22           # grey levels a shaft must darken the target by
INLIER_PX = 2.5
MIN_LENGTH = 0.05        # a shaft is at least this long in the picture (target radii)
MIN_RUN_PX = 6           # shortest piece of visible shaft that counts as its end
MAX_GAP = 0.02           # unexplained break in a shaft, in target radii
SAME_TIP = 0.008         # tips closer than this are the same measurement
MAX_TILT = np.deg2rad(50)
MAX_BEND_GAP = 0.08      # a shaft ends and its shadow begins this near their crossing
MIN_SHADOW_SHARE = 0.6   # share of a shadow that must be visibly dark
MIN_BEND = np.sin(np.deg2rad(6))       # the least angle between a shaft and its shadow
MIN_SHAFT_SHARE = 0.1    # strength of a shaft compared with its longer, darker shadow
MIN_OWN_SHARE = 0.5      # a fainter line within the shot is only the arrow trembling
ZONES = (0.0, 0.2, 0.4, 0.6, 1.0)      # gold, red, blue, black


@dataclass
class Impact:
    x: float             # target coordinates, 1.0 = edge of ring 1
    y: float
    strength: float      # summed darkening along the shaft; compares two references
    nock: tuple[float, float]

    @property
    def radius(self):
        return float(np.hypot(self.x, self.y))


def nock_direction(h):
    """Unit vector (target coords) in which shafts lean, i.e. away from the camera side."""
    h = h / h[2, 2]
    d = -np.linalg.inv(h[:2, :2]).T @ h[2, :2]
    n = np.linalg.norm(d)
    return d / n if n > 1e-3 else np.array([0.0, -1.0])


@cache
def _zone_masks():
    xy = (np.arange(SIZE) + 0.5) / PX - EXTENT
    radius = np.hypot(*np.meshgrid(xy, xy))
    return [((radius >= a) & (radius < b)).astype(np.uint8) for a, b in zip(ZONES, ZONES[1:])]


def _brightest(picture):
    """The largest of the three colour values of every pixel."""
    blue, green, red = cv2.split(picture)
    return cv2.max(cv2.max(blue, green), red)


def _medians(picture, mask):
    """Median of each colour channel under the mask, from histograms: far faster than sorting."""
    out = []
    for channel in range(3):
        below = np.cumsum(cv2.calcHist([picture], [channel], mask, [256], [0, 256]).ravel().astype(np.int64))
        middle = [np.searchsorted(below, k, side="right") for k in ((below[-1] - 1) // 2, below[-1] // 2)]
        out.append(sum(middle) / 2)
    return np.array(out)


def match_light(reference, picture):
    """Return `reference` as it would look in the light of `picture`.

    Clouds and automatic exposure change a colour by more than an arrow darkens it.
    """
    out = reference.copy()
    shown = cv2.min(_brightest(reference), _brightest(picture))       # not under the scoreboard
    for mask in _zone_masks():
        visible = cv2.bitwise_and(shown, shown, mask=mask)
        if cv2.countNonZero(visible):
            gain = _medians(picture, visible) / np.maximum(_medians(reference, visible), 1)
            table = (np.arange(256)[:, None] * gain).astype(np.float32).clip(0, 255).astype(np.uint8)
            cv2.copyTo(cv2.LUT(reference, table[None]), mask, out)
    return out


def darkening(before, after):
    return cv2.GaussianBlur(_brightest(cv2.subtract(before, after)).astype(np.float32), (3, 3), 0)


def find_new_shaft(before, after, clean, nock_dir):
    """Return the Impact seen between two rectified pictures, or None.

    `clean` shows the target without arrows. It tells which parts of the target were
    already dark before the shot, where a new shaft cannot darken it any further.
    """
    rng = np.random.default_rng(0)
    dark = darkening(before, after)
    ys, xs = np.nonzero(dark > DARKENING)
    if len(xs) < 40:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float64)
    weight = np.minimum(dark[ys, xs], 80.0)
    covered = darkening(clean, before)
    line = _segment(dark, covered, pts, weight, nock_dir, rng)
    if line is None:
        return None
    tip, nock, strength = _shaft_above(line, dark, covered, pts, weight, nock_dir, rng) or line
    tip, nock = [(v - SIZE / 2) / PX for v in (tip, nock)]
    return Impact(float(tip[0]), float(tip[1]), strength, (float(nock[0]), float(nock[1])))


def _segment(dark, covered, pts, weight, nock_dir, rng):
    """Strongest dark line as (tip end, nock end, strength) in pixels, or None."""
    line = _strongest_line(pts, weight, nock_dir, rng)
    if line is None:
        return None
    origin, along, strength = line
    profile, t = _profile(dark, origin, along, pts)
    hidden, _ = _profile(covered, origin, along, pts)
    end, start = _visible_ends(profile, hidden > DARKENING, t)
    if end is None or end - start < MIN_LENGTH * PX:
        return None
    return origin + along * end, origin + along * start, strength


def _shaft_above(line, dark, covered, pts, weight, nock_dir, rng):
    """The shaft that ends where `line` begins, or None when `line` is the shaft itself.

    In sunlight an arrow casts a shadow on the target that is longer and darker than its
    shaft. Both start at the entry point, so together they look like one bent line.
    """
    far, bend, strength = line
    along = (far - bend) / np.linalg.norm(far - bend)
    offset = pts - bend
    beside = np.abs(offset @ [-along[1], along[0]]) > 2 * INLIER_PX
    rest = beside & (offset @ along < MAX_BEND_GAP * PX)
    if np.count_nonzero(rest) < 40:
        return None
    shaft = _segment(dark, covered, pts[rest], weight[rest], nock_dir, rng)
    if shaft is None or shaft[2] < MIN_SHAFT_SHARE * strength:
        return None
    low, nock, strength = shaft
    down = (low - nock) / np.linalg.norm(low - nock)
    sine = down[0] * along[1] - down[1] * along[0]
    # A shadow turns away from the lean of the shafts. Scraps above a real shaft do that instead.
    if abs(sine) < MIN_BEND or down @ nock_dir > along @ nock_dir:
        return None
    # Where the two lines cross is the entry point: the shaft ends there, the shadow begins.
    offset = bend - low
    entry = low + down * (offset[0] * along[1] - offset[1] * along[0]) / sine
    if np.linalg.norm(entry - low) > MAX_BEND_GAP * PX or (entry - bend) @ along > MAX_BEND_GAP * PX \
            or _share_dark(dark, *((v - SIZE / 2) / PX for v in (entry, far))) < MIN_SHADOW_SHARE:
        return None
    return entry, nock, strength


def _strongest_line(pts, weight, nock_dir, rng, trials=1500):
    """RANSAC line through the darkened pixels; direction points towards the tip."""
    p = weight / weight.sum()
    a, b = pts[rng.choice(len(pts), (2, trials), p=p)]
    d = b - a
    n = np.linalg.norm(d, axis=1)
    ok = n > 25
    a, d = a[ok], d[ok] / n[ok, None]
    ok = np.abs(d @ nock_dir) > np.cos(MAX_TILT)
    a, d = a[ok], d[ok]
    if not len(a):
        return None
    normal = np.stack([-d[:, 1], d[:, 0]], 1)
    dist = np.abs(pts @ normal.T - (a * normal).sum(1))
    score = weight @ (dist < INLIER_PX)
    k = int(np.argmax(score))
    origin, direction = a[k], d[k]
    for _ in range(3):
        nrm = np.array([-direction[1], direction[0]])
        near = np.abs((pts - origin) @ nrm) < INLIER_PX
        w = weight[near][:, None]
        origin = (pts[near] * w).sum(0) / w.sum()
        _, _, vt = np.linalg.svd((pts[near] - origin) * np.sqrt(w), full_matrices=False)
        direction = vt[0]
    if direction @ nock_dir > 0:
        direction = -direction
    return origin, direction, float(score[k])


def _profile(dark, origin, along, pts):
    """Darkening along the line relative to its immediate surroundings, in 0.5 px steps.

    Subtracting both sides cancels the soft shadow below an arrow and any change in
    exposure, neither of which is as narrow as a shaft.
    """
    span = (pts - origin) @ along
    t = np.arange(span.min() - 20, span.max() + 20, 0.5)
    side = np.array([-along[1], along[0]])
    xy = origin + np.outer(t, along)

    def strip(offsets):
        return np.array([cv2.remap(dark, (xy[:, 0] + o * side[0]).astype(np.float32)[None],
                                   (xy[:, 1] + o * side[1]).astype(np.float32)[None],
                                   cv2.INTER_LINEAR)[0] for o in offsets])

    around = np.minimum(strip((-9, -8, -7)).mean(axis=0), strip((7, 8, 9)).mean(axis=0))
    return strip((-2, -1, 0, 1, 2)).max(axis=0) - around, t


def _visible_ends(profile, covered, t):
    """(tip end, nock end) positions along the line; the tip end is sub-pixel."""
    runs, start = [], None
    for i, on in enumerate(np.append(profile > DARKENING, False)):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if (i - start) * 0.5 >= MIN_RUN_PX:
                runs.append((start, i))
            start = None
    if not runs:
        return None, None
    # Grow outwards from the strongest piece. A break is bridged when older shafts or
    # holes explain it; otherwise what lies beyond is another object, e.g. a graphic.
    def joined(k):
        gap = slice(runs[k][1], runs[k + 1][0])
        return np.count_nonzero(~covered[gap]) * 0.5 <= MAX_GAP * PX

    first = last = max(range(len(runs)), key=lambda k: profile[slice(*runs[k])].sum())
    while last + 1 < len(runs) and joined(last):
        last += 1
    while first > 0 and joined(first - 1):
        first -= 1
    lo, hi = runs[last]
    # The shadow under the entry point is a faint ramp; the shaft itself is a step.
    level = np.median(profile[max(lo, hi - 60):hi])
    above = np.nonzero(profile[lo:hi] > max(level / 2, DARKENING))[0]
    return float(t[lo + above[-1]]), float(t[runs[first][0]])


def _share_dark(dark, start, end):
    """Share of the straight line between two target points that is darkened."""
    ends = (np.array([start, end]) + EXTENT) * PX
    line = np.linspace(ends[0], ends[1], 200).astype(np.float32)
    values = cv2.remap(dark, line[None, :, 0], line[None, :, 1], cv2.INTER_LINEAR)
    return float(np.mean(values > DARKENING))


def was_collected(impact, clean, current):
    """True when an arrow found earlier is no longer in the target."""
    return _share_dark(darkening(clean, current), (impact.x, impact.y), impact.nock) < 0.5


def locate(own_before, previous, previous_impact, clean, after, nock_dir):
    """Find the arrow this shot shows, given up to three "before" pictures.

    own_before: the target at the start of this shot
    previous:   the same target at the end of its previous shot, and
    previous_impact: the arrow found there; both None for the first shot
    clean:      the same target without arrows
    Returns (Impact or None, name of the reference used).
    """
    own_before, clean = match_light(own_before, after), match_light(clean, after)
    own = find_new_shaft(own_before, after, clean, nock_dir)
    if previous_impact and not was_collected(previous_impact, clean, after):
        name, other = "previous shot", find_new_shaft(match_light(previous, after), after, clean, nock_dir)
    else:
        name, other = "clean target", find_new_shaft(clean, after, clean, nock_dir)
    if own is None or other is None:
        return (own, "same shot") if own else (other, name if other else "none")
    if _is_shadow_of(own, other):
        return other, name
    if _is_shadow_of(other, own):
        return own, "same shot"
    weak = own.strength < MIN_OWN_SHARE * other.strength
    if _same_line(own, other):
        # An arrow that landed before the close-up still vibrates: its lower part is
        # then missing from the comparison, so the tip further down is the real one.
        deeper = (own.x - other.x) * nock_dir[0] + (own.y - other.y) * nock_dir[1] > SAME_TIP
        shaft = _share_dark(darkening(clean, after), (own.x, own.y), (other.x, other.y))
        return (other, name) if deeper and (weak or shaft > 0.9) else (own, "same shot")
    return (other, name) if weak else (own, "same shot")


def _is_shadow_of(line, shaft):
    """True when `line` starts at the entry point of `shaft` and turns away from it."""
    down, down_shaft = [np.subtract((i.x, i.y), i.nock) for i in (line, shaft)]
    sine = (down[0] * down_shaft[1] - down[1] * down_shaft[0]) / np.linalg.norm(down) / np.linalg.norm(down_shaft)
    beyond = np.subtract((line.x, line.y), (shaft.x, shaft.y)) @ down_shaft > 0
    return bool(_same_line(line, shaft) and beyond and abs(sine) > MIN_BEND)


def _same_line(a, b):
    axis = np.subtract(a.nock, (a.x, a.y))
    axis /= np.linalg.norm(axis)
    offset = np.subtract((b.x, b.y), (a.x, a.y))
    return abs(axis[0] * offset[1] - axis[1] * offset[0]) < 0.015
