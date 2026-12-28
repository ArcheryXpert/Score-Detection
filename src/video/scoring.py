"""Ring value of an arrow from where it landed."""

ARROW_RADIUS = 0.0045    # 5.5 mm shaft on a 122 cm face, in target radii
RING = 0.1
INNER_TEN = 0.05


def ring_value(radius):
    """Return 0-10. A shaft that touches a line scores the higher ring."""
    inside = max(radius - ARROW_RADIUS, 0.0)
    return max(0, 10 - int(inside / RING - 1e-9))


def line_distance(radius):
    """How far the shaft's edge is from the nearest scoring line, in target radii."""
    inside = max(radius - ARROW_RADIUS, 0.0)
    nearest = min(max(round(inside / RING), 1), 10) * RING
    return abs(inside - nearest)
