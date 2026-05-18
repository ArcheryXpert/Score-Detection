from pathlib import Path
import sys
from src.visualize_inference import visualize_by_class
import cv2

from src.detection    import detect
from src.perspective  import correct_perspective
from src.geometry     import resolve_geometry, calculate_scores
from src.visualize    import draw_yolo_detections, draw_score_results, draw_geometry_debug, show
from config import IMAGES_DIR

def score_image(image_path, visualize=True, save=False):
    """
    Full pipeline: image path in, scored arrows out.
    """
    image_path = Path(image_path)
    
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        return None
    
    # Load
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Could not read image: {image_path}")
        return None
    
    print(f"Processing: {image_path.name}")
    
    # Perspective correction
    # Returns: corrected image, affine matrix, target dict {cx, cy, radius} in pixels
    corrected, affine_matrix, target_data = correct_perspective(image)
    
    if target_data:
        print(f"  Target → center=({target_data['cx']:.1f}, "
              f"{target_data['cy']:.1f}) radius={target_data['radius']:.1f}px")
    else:
        print("  Warning: perspective correction failed, relying on YOLO geometry")
    
    # YOLO detection (on the corrected image)
    detections = detect(corrected)
    print(f"  Detected: "
          f"{len(detections['arrow_tips'])} tips, "
          f"{len(detections['arrow_shafts'])} shafts, "
          f"center={'yes' if detections['target_center'] else 'no'}, "
          f"face={'yes' if detections['target_face'] else 'no'}")
    
    # Resolve geometry (find best center + radius)
    center, radius, error = resolve_geometry(target_data, detections)
    if error:
        print(f"  Error: {error}")
        return None
    print(f"  Center=({center[0]:.1f}, {center[1]:.1f}) "
          f"Radius={radius:.1f}px")
    
    # Score arrows
    if not detections['arrow_tips']:
        print("  No arrow tips detected")
        return None
    
    scored = calculate_scores(detections, center, radius)
    
    # Print results
    total = sum(a['score'] for a in scored)
    print(f"\n=== Results ===")
    print(f"  Arrows: {len(scored)}")
    print(f"  Total:  {total}")
    for i, arrow in enumerate(scored):
        boundary = " *** BOUNDARY" if arrow['is_boundary'] else ""
        print(f"  Arrow {i+1}: {arrow['score']} pts | "
              f"ratio={arrow['ratio']} | "
              f"angle={arrow['angle']}°{boundary}")
    
    # Visualize
    if visualize:
        detection_img = draw_yolo_detections(corrected, detections)
        score_img = draw_score_results(corrected, scored)
        debug_img = draw_geometry_debug(corrected, target_data, detections, center, radius)

        if save:
            IMAGES_DIR.mkdir(parents=True, exist_ok=True)
            detection_path = IMAGES_DIR / f"output_detection_{image_path.stem}.png"
            score_path = IMAGES_DIR / f"output_score_{image_path.stem}.png"
            debug_path = IMAGES_DIR / f"output_debug_{image_path.stem}.png"
        else:
            detection_path = None
            score_path = None
            debug_path = None

        show(detection_img,
             title=f"{image_path.name} — YOLO Detections",
             save_path=detection_path)
        show(score_img,
             title=f"{image_path.name} — Score Predictions",
             save_path=score_path)
        show(debug_img,
             title=f"{image_path.name} — Geometry Debug",
             save_path=debug_path)

    return {
        'image':      image_path.name,
        'arrows':     scored,
        'total':      total,
        'arrow_count': len(scored),
        'boundaries': [i for i, a in enumerate(scored) if a['is_boundary']]
    }

if __name__ == "__main__":
    
    if len(sys.argv) > 2:
        action = sys.argv[1]
        image_path = sys.argv[2]
    else:
        image_path = input("Enter image path: ")
        action = input("Enter action (infer or score): ")
        
    image_path = Path(image_path)
    if action == "infer":
        visualize_by_class(image_path)
    elif action == "score":
        result = score_image(image_path, visualize=True, save=True)
    else:
        print("Invalid action.")