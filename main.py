import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from pathlib import Path
import sys

model = YOLO('./data/archery_yolo26_model/best.pt')

COLORS = {
    'arrow_shaft':   (255, 165, 0),
    'arrow_tip':     (0, 255, 0),
    'target_center': (255, 0, 0),
    'target_face':   (0, 255, 255),
}

def visualize_by_class(image_path, conf_threshold=0.25):
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

    results = model.predict(
        source=str(image_path),
        conf=conf_threshold,
        iou=0.45,
        max_det=20,
        verbose=False
    )


    by_class = {name: [] for name in model.names.values()}
    for box in results[0].boxes:
        name = model.names[int(box.cls)]
        conf = float(box.conf)
        cx, cy, bw, bh = box.xywhn[0].tolist()
        x1 = int((cx - bw/2) * w)
        y1 = int((cy - bh/2) * h)
        x2 = int((cx + bw/2) * w)
        y2 = int((cy + bh/2) * h)
        by_class[name].append((conf, x1, y1, x2, y2))
        print(f"Detected {name} with confidence {conf:.2f} at [{x1}, {y1}, {x2}, {y2}]")

    classes = list(model.names.values())
    fig, axes = plt.subplots(1, len(classes), figsize=(5 * len(classes), 6))

    for ax, cls_name in zip(axes, classes):

        img_copy = image.copy()
        color = COLORS.get(cls_name, (255, 255, 255))
        detections = by_class[cls_name]

        for conf, x1, y1, x2, y2 in detections:
            cv2.rectangle(img_copy, (x1,y1), (x2,y2), color, 2)

            # cx_px = (x1 + x2) // 2
            # cy_px = (y1 + y2) // 2
            # cv2.circle(img_copy, (cx_px, cy_px), 5, color, -1)

            label = f"{conf:.2f}"
            cv2.putText(img_copy, label, (x1, max(y1-5, 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        ax.imshow(img_copy)
        ax.set_title(f"{cls_name}\n({len(detections)} detected)",
                    fontsize=10, fontweight='bold',
                    color='green' if detections else 'red')
        ax.axis('off')

    plt.suptitle(Path(image_path).name, fontsize=12)
    plt.tight_layout()
    plt.savefig('./images/detection_by_class.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: detection_by_class.png")


if __name__ == "__main__":
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = input("Enter image path: ")
        
    image_path = Path(image_path)
    visualize_by_class(image_path)
