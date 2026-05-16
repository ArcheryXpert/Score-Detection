import cv2
import matplotlib.pyplot as plt
from config import RED_ZONE_RATIO

COLORS = {
    'arrow_tip':     (0,   255, 0),
    'arrow_shaft':   (255, 165, 0),
    'target_center': (255, 0,   0),
    'target_face':   (0,   255, 255),
}

SCORE_COLORS = {
    10: (255, 215, 0),   # gold
    9:  (255, 215, 0),
    8:  (255, 0,   0),   # red
    7:  (255, 0,   0),
    6:  (0,   0,   255), # blue
    5:  (0,   0,   255),
    4:  (30,  30,  30),  # black
    3:  (30,  30,  30),
    2:  (200, 200, 200), # white
    1:  (200, 200, 200),
    0:  (128, 128, 128), # miss
}


def draw_yolo_detections(image, detections):
    """
    Draw YOLO detections on the image.
    """
    vis = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()

    # Draw target face box if present
    if detections['target_face']:
        face = detections['target_face']
        x1 = int(face['cx'] - face['w'] / 2)
        y1 = int(face['cy'] - face['h'] / 2)
        x2 = int(face['cx'] + face['w'] / 2)
        y2 = int(face['cy'] + face['h'] / 2)
        cv2.rectangle(vis, (x1, y1), (x2, y2), COLORS['target_face'], 2)
        cv2.putText(vis, 'target_face', (x1, y1 - 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['target_face'], 1, cv2.LINE_AA)

    # Draw target center if present
    if detections['target_center']:
        ct = detections['target_center']
        center = (int(ct['cx']), int(ct['cy']))
        cv2.circle(vis, center, 8, COLORS['target_center'], 2)
        cv2.putText(vis, 'target_center', (center[0] + 10, center[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['target_center'], 1, cv2.LINE_AA)

    # Draw shafts
    for shaft in detections['arrow_shafts']:
        x1 = int(shaft['cx'] - shaft['w'] / 2)
        y1 = int(shaft['cy'] - shaft['h'] / 2)
        x2 = int(shaft['cx'] + shaft['w'] / 2)
        y2 = int(shaft['cy'] + shaft['h'] / 2)
        cv2.rectangle(vis, (x1, y1), (x2, y2), COLORS['arrow_shaft'], 2)

    # Draw arrow tips
    for i, tip in enumerate(detections['arrow_tips'], start=1):
        tx = int(tip['cx'])
        ty = int(tip['cy'])
        cv2.circle(vis, (tx, ty), 6, COLORS['arrow_tip'], -1)
        cv2.putText(vis, f'tip{i}', (tx + 8, ty - 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['arrow_tip'], 1, cv2.LINE_AA)

    return vis


def draw_score_results(image, scored_arrows):
    """
    Draw score prediction overlays on the image with transparent-style markers.
    """
    vis = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()

    for arrow in scored_arrows:
        tx = int(arrow['x'])
        ty = int(arrow['y'])
        score_color = SCORE_COLORS.get(arrow['score'], (255, 255, 255))
        border_color = (0, 165, 255) if arrow['is_boundary'] else score_color

        # Draw a lightweight score marker with a visible tip center.
        cv2.circle(vis, (tx, ty), 14, border_color, 2)
        cv2.circle(vis, (tx, ty), 5, (255, 255, 255), -1)
        cv2.circle(vis, (tx, ty), 3, score_color, -1)
        cv2.putText(vis, str(arrow['score']), (tx + 16, ty + 6),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, score_color, 2, cv2.LINE_AA)

    return vis


def draw_geometry_debug(image, target_data, detections, center, radius):
    """
    Draw geometry debug information on the corrected image.
    Shows the resolved score circle, the chosen center, and YOLO targets.
    """
    vis = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()
    cx_px = int(center[0])
    cy_px = int(center[1])
    r_px = int(radius)

    # Resolved target circle and center.
    cv2.circle(vis, (cx_px, cy_px), r_px, (255, 255, 255), 1)
    cv2.circle(vis, (cx_px, cy_px), int(RED_ZONE_RATIO * r_px), (255, 255, 255), 1)
    cv2.circle(vis, (cx_px, cy_px), 5, (255, 255, 255), -1)
    cv2.putText(vis, 'resolved center', (cx_px + 8, cy_px - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Perspective-derived target_data center if available.
    if target_data is not None:
        td_cx = int(target_data['cx'])
        td_cy = int(target_data['cy'])
        cv2.circle(vis, (td_cx, td_cy), 6, (0, 255, 255), 2)
        cv2.putText(vis, 'persp center', (td_cx + 8, td_cy - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    # YOLO detections for comparison.
    if detections.get('target_center'):
        ct = detections['target_center']
        center_pt = (int(ct['cx']), int(ct['cy']))
        cv2.circle(vis, center_pt, 6, COLORS['target_center'], 2)
        cv2.putText(vis, 'yolo center', (center_pt[0] + 8, center_pt[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['target_center'], 1, cv2.LINE_AA)

    if detections.get('target_face'):
        face = detections['target_face']
        fx1 = int(face['cx'] - face['w'] / 2)
        fy1 = int(face['cy'] - face['h'] / 2)
        fx2 = int(face['cx'] + face['w'] / 2)
        fy2 = int(face['cy'] + face['h'] / 2)
        cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), COLORS['target_face'], 2)
        cv2.putText(vis, 'yolo face', (fx1, fy1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['target_face'], 1, cv2.LINE_AA)

    for tip in detections.get('arrow_tips', []):
        tx = int(tip['cx'])
        ty = int(tip['cy'])
        cv2.circle(vis, (tx, ty), 4, COLORS['arrow_tip'], -1)

    return vis


def show(image, title='', save_path=None):
    plt.figure(figsize=(10, 8))
    plt.imshow(image)
    plt.title(title, fontsize=11)
    plt.axis('off')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()