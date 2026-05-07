import cv2
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
from pathlib import Path
import random

def autolabel():
    model = YOLO('./data/archery_yolo26_model/best.pt')

    INPUT_DIR  = Path('./data/images/unlabeled')
    OUTPUT_DIR = Path('./data/images/autolabeled')

    (OUTPUT_DIR / 'images').mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / 'labels').mkdir(parents=True, exist_ok=True)

    CONF = 0.20

    images = list(INPUT_DIR.glob('*.jpg')) + \
            list(INPUT_DIR.glob('*.png'))

    print(f"Found {len(images)} images to label")

    skipped = 0
    labeled = 0

    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        
        results = model.predict(
            source=image,
            conf=CONF,
            iou=0.45,
            max_det=20,
            verbose=False
        )
        
        boxes = results[0].boxes
        
        if len(boxes) == 0:
            skipped += 1
            print(f"  Skipped (no detections): {img_path.name}")
            continue
        
        label_lines = []
        for box in boxes:
            cls_id = int(box.cls)
            cx, cy, w, h = box.xywhn[0].tolist()
            label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        
        label_path = OUTPUT_DIR / 'labels' / (img_path.stem + '.txt')
        with open(label_path, 'w') as f:
            f.write('\n'.join(label_lines))
        
        import shutil
        shutil.copy(img_path, OUTPUT_DIR / 'images' / img_path.name)
        
        labeled += 1
        print(f"  Labeled ({len(label_lines)} boxes): {img_path.name}")

    print(f"\nDone: {labeled} labeled, {skipped} skipped")
    print(f"Output: {OUTPUT_DIR}")

def verify():

    OUTPUT_DIR = Path('./data/images/autolabeled')
    CLASS_NAMES = ['arrow_shaft', 'arrow_tip', 'target_center', 'target_face']
    COLORS = [(255,165,0), (0,255,0), (255,0,0), (0,255,255)]

    images = list((OUTPUT_DIR / 'images').glob('*.jpg'))
    samples = random.sample(images, min(6, len(images)))

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    for ax, img_path in zip(axes.flatten(), samples):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        
        label_path = OUTPUT_DIR / 'labels' / (img_path.stem + '.txt')
        if label_path.exists():
            for line in open(label_path):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])
                x1 = int((cx - bw/2) * w)
                y1 = int((cy - bh/2) * h)
                x2 = int((cx + bw/2) * w)
                y2 = int((cy + bh/2) * h)
                color = COLORS[cls]
                cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
                cv2.putText(img, CLASS_NAMES[cls],
                        (x1, max(y1-5, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        
        ax.imshow(img)
        ax.set_title(img_path.name[:35], fontsize=7)
        ax.axis('off')

    plt.suptitle('Auto-labeled samples — do these look correct?',
                color='red', fontsize=13)
    plt.tight_layout()
    plt.savefig('./images/autolabel_check.png', dpi=150)
    plt.show()
    
if __name__ == "__main__":
    autolabel()
    verify()