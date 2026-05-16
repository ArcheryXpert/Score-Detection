import numpy as np
from config import WA_122_RINGS, BOUNDARY_TOLERANCE


def resolve_geometry(target_data, detections):
    """
    Determine the best center and radius for score calculation.

    Parameters
    ----------
    target_data : dict or None
        From perspective.py: {"cx", "cy", "radius"} in pixels.
    detections : dict
        From detection.py: all values are now in pixels.

    Returns
    -------
    center : (float, float) in pixels
    radius : float in pixels
    error  : str or None
    """
    print("=== RESOLVING GEOMETRY ===")
    tf = detections['target_face']
    tc = detections['target_center']

    if not target_data and not tc and not tf:
        return None, None, "No target detected"

    # Cross-check: compare ellipse center vs YOLO center (both now in pixels)
    if target_data and tc:
        dx = target_data["cx"] - tc['cx']
        dy = target_data["cy"] - tc['cy']
        dist = np.sqrt(dx**2 + dy**2)
        if dist > 30:   # 30 px tolerance
            print(f"  Center mismatch: {dist:.1f}px — using YOLO center")

    # Best center:
    # YOLO target_center is a tight bounding box around the X-ring;
    # its center-point is the most precise locator we have.
    if tc:
        center = (tc['cx'], tc['cy'])
        print(f"  Using YOLO center: ({center[0]:.1f}, {center[1]:.1f})")
    elif target_data:
        center = (target_data["cx"], target_data["cy"])
        print(f"  Using ellipse center: ({center[0]:.1f}, {center[1]:.1f})")
    else:
        center = (tf['cx'], tf['cy'])
        print(f"  Using face center: ({center[0]:.1f}, {center[1]:.1f})")

    # Best radius:
    # Ellipse-based radius already accounts for RED_ZONE_RATIO scaling.
    if target_data:
        radius = target_data["radius"]
        print(f"  Using ellipse radius: {radius:.1f}px")
    elif tf:
        # target_face bbox width ≈ full target diameter
        radius = tf['w'] / 2
        print(f"  Using face radius: {radius:.1f}px")
    else:
        return None, None, "Cannot determine radius"

    return center, radius, None


# def refine_tip(tip, shafts):
#     """
#     Use nearest shaft direction to refine tip position.
#     Returns (x, y) in pixel coordinates.
#     """
#     if not shafts:
#         return tip['cx'], tip['cy']

#     nearest = min(shafts, key=lambda s: np.sqrt(
#         (tip['cx'] - s['cx'])**2 + (tip['cy'] - s['cy'])**2
#     ))
#     dist = np.sqrt(
#         (tip['cx'] - nearest['cx'])**2 +
#         (tip['cy'] - nearest['cy'])**2
#     )

#     if dist > 50:
#         return tip['cx'], tip['cy']

#     # Direction vector FROM shaft center TOWARD tip (always correct direction)
#     dx = tip['cx'] - nearest['cx']
#     dy = tip['cy'] - nearest['cy']
#     norm = np.sqrt(dx**2 + dy**2)
#     if norm == 0:
#         return tip['cx'], tip['cy']
#     dx, dy = dx / norm, dy / norm  # unit vector

#     # Project half the shaft length along that direction from shaft center
#     length = max(nearest['w'], nearest['h'])
#     rx = nearest['cx'] + dx * length / 2
#     ry = nearest['cy'] + dy * length / 2

#     # Weighted blend — high confidence tip barely moves, low confidence moves more
#     w = tip['conf']
#     final_x = tip['cx'] * w + rx * (1 - w)
#     final_y = tip['cy'] * w + ry * (1 - w)

#     return final_x, final_y


def score_tip(tip_x, tip_y, center, radius):
    """
    Calculate score for a single arrow tip.

    All inputs are in pixel coordinates. The ratio
    (distance / radius) still yields 0-1, so ring lookup is unchanged.

    Returns dict with score, ratio, angle, is_boundary.
    """
    dx = tip_x - center[0]
    dy = tip_y - center[1]

    distance = np.sqrt(dx**2 + dy**2)
    ratio    = distance / radius
    angle    = np.degrees(np.arctan2(dy, dx))

    # Score lookup
    score = 0
    for threshold, points in WA_122_RINGS:
        if ratio <= threshold:
            score = points
            break

    # Boundary check
    is_boundary = any(
        abs(ratio - t) < BOUNDARY_TOLERANCE
        for t, _ in WA_122_RINGS[:-1]
    )

    return {
        'score':       score,
        'ratio':       round(ratio, 4),
        'angle':       round(angle, 1),
        'is_boundary': is_boundary,
        'x':           round(tip_x, 1),
        'y':           round(tip_y, 1)
    }


def calculate_scores(detections, center, radius):
    """
    Score all detected arrow tips.
    Returns list of score dicts sorted by score descending.
    """
    scored = []

    for tip in detections['arrow_tips']:
        # fx, fy = refine_tip(tip, detections['arrow_shafts'])
        result = score_tip(tip['cx'], tip['cy'], center, radius)
        result['confidence'] = round(tip['conf'], 3)
        scored.append(result)

    scored.sort(key=lambda x: x['score'], reverse=True)
    return scored