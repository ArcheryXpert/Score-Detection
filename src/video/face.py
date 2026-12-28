"""Map close-up pixels to target coordinates using the coloured ring boundaries.

Target coordinates: origin at the centre, x right, y down, 1.0 = outer edge of ring 1.

The camera stands a few metres from the target and looks up at it, so the rings are
not concentric ellipses in the picture. One homography is fitted to every visible
colour boundary at once; a per-ellipse affine would misplace the centre by ~5 mm.
"""
import cv2
import numpy as np

ANGLES = np.deg2rad(np.arange(0, 360, 1.5))
SEARCH = 0.12            # look for a boundary within +-12 % of where it is expected
MIN_POINTS = 80          # per fit; 240 angles x 3 boundaries are sampled
MAX_ERROR = 0.006        # median boundary residual, in target radii
GOLD = (18, 50, 90), (40, 255, 255)       # hue, saturation and value of the gold, washed out or not
MARK = 0.12              # widest thing drawn or stuck on the gold, as a share of its width


class FaceNotFound(ValueError):
    pass


def apply(h, points):
    """Apply a 3x3 homography to an (n, 2) array."""
    return cv2.perspectiveTransform(np.asarray(points, np.float64).reshape(-1, 1, 2), h)[:, 0]


def _boundary(score, to_image, radius):
    """Image points where `score` drops fastest going outward across `radius`."""
    steps = np.arange(radius * (1 - SEARCH), radius * (1 + SEARCH), 0.0008)
    grid = np.stack([np.outer(np.cos(ANGLES), steps), np.outer(np.sin(ANGLES), steps)], -1)
    xy = apply(to_image, grid.reshape(-1, 2)).reshape(grid.shape).astype(np.float32)
    prof = cv2.remap(score, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    prof = cv2.GaussianBlur(prof, (9, 1), 0)
    drop = prof[:, :-4] - prof[:, 4:]
    k = np.argmax(drop, axis=1)
    pts = xy[np.arange(len(k)), k + 2]
    h, w = score.shape
    ok = (drop.max(axis=1) > 6) & (pts > 3).all(axis=1) & (pts[:, 0] < w - 4) & (pts[:, 1] < h - 4)
    return pts[ok]


def _matrix(p):
    """7 parameters -> image-to-target homography. No rotation: the target hangs upright."""
    a, b, d, tx, ty, u, v = p
    return np.array([[a, b, tx], [b, d, ty], [u, v, 1.0]])


def _fit(points, radii, p):
    """Gauss-Newton on (distance from centre - ring radius), with outlier rejection."""
    def residual(q):
        return np.linalg.norm(apply(_matrix(q), points), axis=1) - radii

    eps = np.array([1e-7, 1e-7, 1e-7, 1e-4, 1e-4, 1e-8, 1e-8])
    keep = np.ones(len(points), bool)
    for _ in range(12):
        r = residual(p)
        limit = max(0.003, 3 * np.median(np.abs(r)))
        keep = np.abs(r) < limit
        if keep.sum() < MIN_POINTS:
            raise FaceNotFound("too few ring boundary points")
        jac = np.stack([(residual(p + e) - r) / e[i] for i, e in enumerate(np.diag(eps))], 1)[keep]
        scale = np.linalg.norm(jac, axis=0)
        p = p - np.linalg.lstsq(jac / scale, r[keep], rcond=None)[0] / scale
    return p, float(np.median(np.abs(residual(p)[keep]))), int(keep.sum())


def _first_guess(frame, centre, gold_wh):
    """Parameters that turn the outline of the gold into a circle.

    A target seen from a corner shows a slanted gold. Starting from an upright one, the
    search for the ring boundaries misses them.
    """
    axes, turn = np.asarray(gold_wh) / 2, np.eye(2)
    reach = 0.75 * np.asarray(gold_wh)
    x0, y0 = np.maximum(np.asarray(centre) - reach, 0).astype(int)
    x1, y1 = (np.asarray(centre) + reach).astype(int) + 1
    yellow = cv2.inRange(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV), *GOLD)
    side = max(3, round(max(gold_wh) * MARK)) | 1         # closes over shafts, holes and printed marks
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((side, side), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(yellow)
    if count > 1:
        spread, directions = np.linalg.eigh(np.cov(np.nonzero(labels == 1 + np.argmax(stats[1:, 4]))[::-1]))
        if spread[0] > 1:
            axes, turn = 2 * np.sqrt(spread), directions
    a, b, _, d = (turn @ np.diag(0.2 / axes) @ turn.T).ravel()
    return np.array([a, b, d, 0, 0, 0, 0])


def fit_face(frame, centre, gold_wh):
    """Return (3x3 homography from image pixels to target coordinates, quality dict)."""
    b, g, r = [c.astype(np.float32) for c in cv2.split(cv2.GaussianBlur(frame, (3, 3), 0))]
    boundaries = [(0.2, g - b), (0.4, r - b), (0.6, b - r)]   # yellow|red, red|blue, blue|black
    # Work relative to the gold centre so that the parameters are well scaled.
    shift = np.array([[1, 0, -centre[0]], [0, 1, -centre[1]], [0, 0, 1.0]])
    unshift = np.linalg.inv(shift)
    p = _first_guess(frame, centre, gold_wh)
    for _ in range(3):
        to_image = unshift @ np.linalg.inv(_matrix(p))
        found = [(_boundary(score, to_image, radius), radius) for radius, score in boundaries]
        points = np.concatenate([pts for pts, _ in found]).astype(np.float64)
        radii = np.concatenate([np.full(len(pts), radius) for pts, radius in found])
        p, error, used = _fit(apply(shift, points), radii, p)
    if error > MAX_ERROR:
        raise FaceNotFound(f"ring boundaries do not fit a target (error {error:.4f})")
    return _matrix(p) @ shift, {"error": round(error, 5), "points": used}


def rectify(frame, h, size, extent):
    """Warp to a size x size picture of the target covering +-extent target radii."""
    s = size / (2 * extent)
    canvas = np.array([[s, 0, size / 2], [0, s, size / 2], [0, 0, 1.0]])
    return cv2.warpPerspective(frame, canvas @ h, (size, size), flags=cv2.INTER_CUBIC)
