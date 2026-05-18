import cv2
import numpy as np
import matplotlib.pyplot as plt
from config import (
    RED_HSV_LOWER_1, RED_HSV_UPPER_1,
    RED_HSV_LOWER_2, RED_HSV_UPPER_2,
    MORPH_KERNEL_SIZE, RED_ZONE_RATIO, IMAGES_DIR
)

def _points_on_ellipse(center, axes, angle_deg):
    """
    Return three points on the rotated ellipse boundary.
    """
    cx, cy = center
    a = axes[0] / 2.0  # Semi-axis along local x
    b = axes[1] / 2.0  # Semi-axis along local y
    phi = np.deg2rad(angle_deg)

    def ellipse_point(t):
        return np.array([
            cx + a * np.cos(t) * np.cos(phi) - b * np.sin(t) * np.sin(phi),
            cy + a * np.cos(t) * np.sin(phi) + b * np.sin(t) * np.cos(phi)
        ], dtype=np.float32)

    # Candidate extreme parameter angles
    # dy/dt = 0 gives true top/bottom positions.
    t_y = np.arctan2(b * np.cos(phi), a * np.sin(phi))
    # dx/dt = 0 gives true left/right positions.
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

def correct_perspective(image):
    """
    Detect the red zone of the archery target, fit an ellipse to it,
    and warp the image so that ellipse becomes a circle.

    Returns
    -------
    corrected  : warped (or original) image
    M          : affine matrix used, or None if no warp was applied
    target     : dict with keys cx, cy, radius (all in pixels, no normalization)
                 or None if detection failed
    """
    print("=== PERSPECTIVE CORRECTION ===")

    h, w = image.shape[:2]

    
    # Set up the 3x3 debug figure (9 subplots, same layout as original)
    fig, axs = plt.subplots(3, 3, figsize=(15, 15))
    fig.suptitle('Perspective Correction Steps', fontsize=16)
    axs = axs.ravel()

    # Plot 1 — original image
    axs[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axs[0].set_title('1. Original Image')
    axs[0].axis('off')

    
    # 1. Isolate red pixels (two HSV ranges)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, RED_HSV_LOWER_1, RED_HSV_UPPER_1)
    mask2 = cv2.inRange(hsv, RED_HSV_LOWER_2, RED_HSV_UPPER_2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    # Plot 2a, 2b, 2c — the two individual masks and their union
    axs[1].imshow(mask1, cmap='gray')
    axs[1].set_title('2a. Red Mask 1 (hue 0–10°)')
    axs[1].axis('off')

    axs[2].imshow(mask2, cmap='gray')
    axs[2].set_title('2b. Red Mask 2 (hue 170–180°)')
    axs[2].axis('off')

    axs[3].imshow(red_mask, cmap='gray')
    axs[3].set_title('2c. Combined Red Mask')
    axs[3].axis('off')

    
    # 2. Morphological cleanup
    #    CLOSE first: seal gaps inside the red blob
    #    OPEN  second: remove small noise outside it
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
    red_mask_closed = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
    red_mask_clean  = cv2.morphologyEx(red_mask_closed, cv2.MORPH_OPEN, kernel)

    # Plot 3a, 3b — morphological steps
    axs[4].imshow(red_mask_closed, cmap='gray')
    axs[4].set_title('3a. After MORPH_CLOSE (gaps filled)')
    axs[4].axis('off')

    axs[5].imshow(red_mask_clean, cmap='gray')
    axs[5].set_title('3b. After MORPH_OPEN (noise removed)')
    axs[5].axis('off')

    
    # 3. Find contours and take the largest one (the red zone)
    contours, _ = cv2.findContours(
        red_mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    def _save_and_bail(reason):
        """Fill remaining subplots and save when we have to abort early."""
        for i in range(6, 9):
            axs[i].imshow(np.zeros((10, 10, 3), dtype=np.uint8))
            axs[i].set_title(f'Skipped — {reason}')
            axs[i].axis('off')
        plt.tight_layout()
        save_path = IMAGES_DIR / 'perspective_steps.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    if not contours:
        print("  No red contours found")
        _save_and_bail("no red contours")
        return image, None, None

    largest = max(contours, key=cv2.contourArea)

    # fitEllipse requires at least 5 points
    if len(largest) < 5:
        print("  Red contour too small to fit ellipse")
        _save_and_bail("contour < 5 pts")
        return image, None, None

    
    # 4. Fit ellipse, get center, axes, and angle
    ellipse = cv2.fitEllipse(largest)
    center, axes, angle_deg = ellipse

    semi_major = max(axes) / 2   # larger  semi-axis  (pixels)
    semi_minor = min(axes) / 2   # smaller semi-axis  (pixels)
    ratio = semi_minor / semi_major   # 1.0 = circle, lower = more tilted

    print(f"  Ellipse: "
          f"axes=({axes[0]:.1f} x {axes[1]:.1f})  "
          f"angle={angle_deg:.1f}°  "
          f"ratio={ratio:.3f}  "
          f"center=({center[0]:.1f}, {center[1]:.1f})")

    # Plot 4 — contour (green) + fitted ellipse (blue) on original image
    contour_img = image.copy()
    cv2.drawContours(contour_img, [largest], -1, (0, 255, 0), 3)
    cv2.ellipse(contour_img, ellipse, (255, 0, 0), 3)
    axs[6].imshow(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB))
    axs[6].set_title('4. Contour (green) + Fitted Ellipse (blue)\n'
                     f'angle={angle_deg:.1f}°  ratio={ratio:.3f}')
    axs[6].axis('off')

    
    # 5. Decide the output circle radius.
    r = semi_major   # output circle radius = largest semi-axis (pixels)

    full_target_radius_px = r / RED_ZONE_RATIO

    target = {
        "cx":     center[0],
        "cy":     center[1],
        "radius": full_target_radius_px,   # full target radius, in pixels
    }

    
    # 6. Compute the correct src points on the *rotated* ellipse.
    #    Then build matching dst points on the output circle.
    src_top, src_right, src_bot, src_left = _points_on_ellipse(center, axes, angle_deg)

    cx, cy = center
    dst_top   = np.float32([cx,     cy - r])
    dst_right = np.float32([cx + r, cy    ])
    dst_bot   = np.float32([cx,     cy + r])
    dst_left  = np.float32([cx - r, cy    ])

    src_pts = np.float32([src_top,  src_right,  src_bot, src_left])
    dst_pts = np.float32([dst_top,  dst_right,  dst_bot, dst_left])

    # Plot 5 — transformation point pairs overlaid on original image
    points_img = image.copy()
    dot_radius = max(8, int(min(h, w) * 0.012))   # scale dot size to image resolution

    # Draw reference shapes first (so dots appear on top)
    cv2.ellipse(points_img, ellipse, (0, 255, 0), 2)                        # green ellipse
    cv2.circle(points_img, (int(cx), int(cy)), int(r), (0, 165, 255), 2)   # orange circle

    # Draw src→dst connecting lines
    for src_pt, dst_pt in zip([src_top, src_right, src_bot, src_left],
                               [dst_top, dst_right, dst_bot, dst_left]):
        cv2.line(points_img,
                 (int(src_pt[0]), int(src_pt[1])),
                 (int(dst_pt[0]), int(dst_pt[1])),
                 (255, 255, 255), 2)

    # Draw src points (red = on ellipse)
    for pt in [src_top, src_right, src_bot, src_left]:
        cv2.circle(points_img, (int(pt[0]), int(pt[1])), dot_radius, (0, 0, 255), -1)
        cv2.circle(points_img, (int(pt[0]), int(pt[1])), dot_radius + 2, (255, 255, 255), 2)  # white ring

    # Draw dst points (blue = on output circle)
    for pt in [dst_top, dst_right, dst_bot, dst_left]:
        cv2.circle(points_img, (int(pt[0]), int(pt[1])), dot_radius, (255, 0, 0), -1)
        cv2.circle(points_img, (int(pt[0]), int(pt[1])), dot_radius + 2, (255, 255, 255), 2)  # white ring

    axs[7].imshow(cv2.cvtColor(points_img, cv2.COLOR_BGR2RGB))
    axs[7].set_title('5. Transform Points\n'
                     'red=src (on ellipse)  blue=dst (on circle)  white lines=mapping')
    axs[7].axis('off')

    
    # 7. Apply the affine warp
    print(f"  Applying affine warp  r={r:.1f}px")

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    corrected = cv2.warpPerspective(image, M, (w, h),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)

    # Track the center pixel shift safely using cv2.transform
    center_pt = np.array([[[cx, cy]]], dtype=np.float32)
    new_center = cv2.transform(center_pt, M)[0][0]
    
    target["cx"] = float(new_center[0])
    target["cy"] = float(new_center[1])

    # Plot 6 — final corrected image
    axs[8].imshow(cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB))
    axs[8].set_title('6. FINAL: Perspective Corrected Image')
    axs[8].axis('off')

    plt.tight_layout()
    save_path = IMAGES_DIR / 'perspective_steps.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    return corrected, M, target