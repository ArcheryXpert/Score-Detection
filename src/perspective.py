import cv2
import numpy as np
import matplotlib.pyplot as plt
from config import (
    MORPH_KERNEL_SIZE,
    IMAGES_DIR,
    ZONE_DEFS,
)


GOLD_REACH = 0.03    # a red piece this close to the gold (share of the image size) is part of the target
EDGE_DEPTH = 0.01    # how far inside the outline a point still counts as its edge (share of the zone size)


def _points_on_ellipse(center, axes, angle_deg):
    """Return four cardinal points on the rotated ellipse boundary."""
    cx, cy = center
    a = axes[0] / 2.0
    b = axes[1] / 2.0
    phi = np.deg2rad(angle_deg)

    def ellipse_point(t):
        return np.array([
            cx + a * np.cos(t) * np.cos(phi) - b * np.sin(t) * np.sin(phi),
            cy + a * np.cos(t) * np.sin(phi) + b * np.sin(t) * np.cos(phi),
        ], dtype=np.float32)

    t_y = np.arctan2(b * np.cos(phi), a * np.sin(phi))
    t_x = np.arctan2(-b * np.sin(phi), a * np.cos(phi))

    candidates = [
        ellipse_point(t_y),
        ellipse_point(t_y + np.pi),
        ellipse_point(t_x),
        ellipse_point(t_x + np.pi),
    ]

    pts = np.vstack(candidates)
    top = pts[np.argmin(pts[:, 1])]
    right = pts[np.argmax(pts[:, 0])]
    bot = pts[np.argmax(pts[:, 1])]
    left = pts[np.argmin(pts[:, 0])]

    return top, right, bot, left


def _create_zone_mask(hsv, ranges):
    """Create a combined binary mask from multiple HSV threshold ranges."""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    range_masks = []

    for lo, hi in ranges:
        range_mask = cv2.inRange(hsv, lo, hi)
        range_masks.append(range_mask)
        mask = cv2.bitwise_or(mask, range_mask)

    return mask, range_masks


def _clean_mask(mask):
    """Apply morphological closing and opening to clean the mask."""
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    clean = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
    return closed, clean


def _find_largest_contour(binary_mask):
    """Return the largest external contour from a binary mask."""
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def _red_outline(hsv, red_mask):
    """Return the points on the outer edge of the red zone, or None.

    Arrow shafts can cut the red zone into pieces, and one piece alone fits a wrong ellipse. The pieces that
    touch the gold belong to the target; other red areas, such as logos, do not.
    """
    largest = _find_largest_contour(red_mask)
    gold_ranges = next(zone["ranges"] for zone in ZONE_DEFS if zone["name"] == "yellow")
    _, gold_mask = _clean_mask(_create_zone_mask(hsv, gold_ranges)[0])
    gold = _find_largest_contour(gold_mask)
    if largest is None or gold is None:
        return largest

    reach = 2 * round(GOLD_REACH * max(red_mask.shape)) + 1
    near_gold = np.zeros_like(red_mask)
    cv2.drawContours(near_gold, [gold], -1, 255, -1)
    near_gold = cv2.dilate(near_gold, np.ones((reach, reach), np.uint8))

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pieces = [c for c in contours if near_gold[c[:, 0, 1], c[:, 0, 0]].any()]
    if not pieces:
        return largest
    points = np.vstack(pieces)
    hull = cv2.convexHull(points)
    depth = np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), True) for x, y in points[:, 0]])
    return points[depth <= EDGE_DEPTH * np.sqrt(cv2.contourArea(hull))]


def _fit_ellipse(contour):
    """Fit an ellipse to the contour if enough points are available."""
    if contour is None or len(contour) < 5:
        return None
    return cv2.fitEllipse(contour)


def _build_transform_points(center, axes, angle_deg, radius):
    """Compute the source and destination points for perspective correction."""
    src_top, src_right, src_bot, src_left = _points_on_ellipse(center, axes, angle_deg)
    cx, cy = center

    dst_top = np.float32([cx, cy - radius])
    dst_right = np.float32([cx + radius, cy])
    dst_bot = np.float32([cx, cy + radius])
    dst_left = np.float32([cx - radius, cy])

    src_pts = np.float32([src_top, src_right, src_bot, src_left])
    dst_pts = np.float32([dst_top, dst_right, dst_bot, dst_left])

    return src_pts, dst_pts, (src_top, src_right, src_bot, src_left), (dst_top, dst_right, dst_bot, dst_left)


def _plot_grid(images_and_titles, filename):
    """Render a 3x3 debug grid and save it to disk."""
    fig, axs = plt.subplots(3, 3, figsize=(15, 15))
    fig.suptitle('Perspective Correction Steps', fontsize=16)
    axs = axs.ravel()

    for ax, (image, title, cmap) in zip(axs, images_and_titles):
        if cmap:
            ax.imshow(image, cmap=cmap)
        else:
            ax.imshow(image)
        ax.set_title(title)
        ax.axis('off')

    plt.tight_layout()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()


def _save_debug_failure(image, masks, closed, clean, reason, zone_name):
    """Save a debug figure when detection fails early."""
    empty_img = np.zeros((10, 10, 3), dtype=np.uint8)
    combined_mask = masks[-1] if masks else np.zeros(image.shape[:2], dtype=np.uint8)
    save_path = IMAGES_DIR / f'perspective_steps_{zone_name}.png'

    images_and_titles = [
        (cv2.cvtColor(image, cv2.COLOR_BGR2RGB), '1. Original Image', None),
    ]

    for i, mask in enumerate(masks, start=1):
        images_and_titles.append((mask, f'2.{i} Mask', 'gray'))

    images_and_titles.extend([
        (combined_mask, '2c. Combined Mask', 'gray'),
        (closed, '3a. After MORPH_CLOSE (gaps filled)', 'gray'),
        (clean, '3b. After MORPH_OPEN (noise removed)', 'gray'),
        (empty_img, f'Skipped — {reason}', None),
        (empty_img, f'Skipped — {reason}', None),
        (empty_img, f'Skipped — {reason}', None),
    ])

    _plot_grid(images_and_titles, save_path)


def correct_perspective(image, zone_name='red'):
    zone = next((zone for zone in ZONE_DEFS if zone['name'] == zone_name), None)
    if zone is None:
        raise ValueError(f'No zone named {zone_name} defined in ZONE_DEFS')
    return correct_perspective_contour(image, zone)


def correct_perspective_contour(image, zone):
    """Correct the target perspective by warping the detected zone ellipse into a circle."""
    print('=== PERSPECTIVE CORRECTION ===')
    ranges = zone['ranges']
    h, w = image.shape[:2]

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    combined_mask, range_masks = _create_zone_mask(hsv, ranges)
    closed_mask, clean_mask = _clean_mask(combined_mask)

    if zone['name'] == 'red':
        largest_contour = _red_outline(hsv, clean_mask)
    else:
        largest_contour = _find_largest_contour(clean_mask)
    if largest_contour is None:
        print(f"  No contours found for zone '{zone['name']}'")
        _save_debug_failure(image, range_masks, closed_mask, clean_mask,
                            f"no contours for zone '{zone['name']}'", zone['name'])
        return image, None, None

    ellipse = _fit_ellipse(largest_contour)
    if ellipse is None:
        print(f"  Zone contour too small to fit ellipse for zone '{zone['name']}'")
        _save_debug_failure(image, range_masks, closed_mask, clean_mask,
                            f"contour < 5 pts for zone '{zone['name']}'", zone['name'])
        return image, None, None

    center, axes, angle_deg = ellipse
    semi_major = max(axes) / 2.0
    semi_minor = min(axes) / 2.0
    ratio = semi_minor / semi_major
    print(
        f'  Ellipse: axes=({axes[0]:.1f} x {axes[1]:.1f}) '
        f'angle={angle_deg:.1f}° ratio={ratio:.3f} '
        f'center=({center[0]:.1f}, {center[1]:.1f})'
    )

    contour_img = image.copy()
    for x, y in largest_contour[:, 0]:
        cv2.circle(contour_img, (int(x), int(y)), 2, (0, 255, 0), -1)
    cv2.ellipse(contour_img, ellipse, (255, 0, 0), 3)
    cv2.circle(contour_img, (int(center[0]), int(center[1])), 5, (0, 255, 255), -1)

    r = semi_major
    full_target_radius_px = r / zone['fraction']
    target = {
        'cx': center[0],
        'cy': center[1],
        'radius': full_target_radius_px,
    }

    src_pts, dst_pts, src_points, dst_points = _build_transform_points(center, axes, angle_deg, r)

    points_img = image.copy()
    dot_radius = max(8, int(min(h, w) * 0.012))
    cv2.ellipse(points_img, ellipse, (0, 255, 0), 2)
    cv2.circle(points_img, (int(center[0]), int(center[1])), int(r), (0, 165, 255), 2)

    for src_pt, dst_pt in zip(src_points, dst_points):
        cv2.line(
            points_img,
            (int(src_pt[0]), int(src_pt[1])),
            (int(dst_pt[0]), int(dst_pt[1])),
            (255, 255, 255),
        )

    for pt in src_points:
        cv2.circle(points_img, (int(pt[0]), int(pt[1])), dot_radius, (0, 0, 255), -1)
        cv2.circle(points_img, (int(pt[0]), int(pt[1])), dot_radius + 2, (255, 255, 255), 2)

    for pt in dst_points:
        cv2.circle(points_img, (int(pt[0]), int(pt[1])), dot_radius, (255, 0, 0), -1)
        cv2.circle(points_img, (int(pt[0]), int(pt[1])), dot_radius + 2, (255, 255, 255), 2)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    corrected = cv2.warpPerspective(
        image,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    center_pt = np.array([[[center[0], center[1]]]], dtype=np.float32)
    new_center = cv2.transform(center_pt, M)[0][0]
    target['cx'] = float(new_center[0])
    target['cy'] = float(new_center[1])

    final_img = corrected.copy()
    cv2.circle(final_img, (int(new_center[0]), int(new_center[1])), 5, (0, 255, 255), -1)

    debug_masks = [(mask, f'2.{i+1} Mask') for i, mask in enumerate(range_masks)]
    images_and_titles = [
        (cv2.cvtColor(image, cv2.COLOR_BGR2RGB), '1. Original Image', None),
    ]
    images_and_titles.extend([(mask, title, 'gray') for mask, title in debug_masks])
    images_and_titles.extend([
        (combined_mask, '2c. Combined Mask', 'gray'),
        (closed_mask, '3a. After MORPH_CLOSE (gaps filled)', 'gray'),
        (clean_mask, '3b. After MORPH_OPEN (noise removed)', 'gray'),
        (cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB),
         f'4. Contour + Fitted Ellipse\nangle={angle_deg:.1f}° ratio={ratio:.3f}', None),
        (cv2.cvtColor(points_img, cv2.COLOR_BGR2RGB),
         '5. Transform Points\nsrc=ellipse points  dst=circle points  white lines=mapping', None),
        (cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB), '6. FINAL: Perspective Corrected Image', None),
    ])

    save_path = IMAGES_DIR / f'perspective_steps_{zone["name"]}.png'
    _plot_grid(images_and_titles, save_path)

    return corrected, M, target
