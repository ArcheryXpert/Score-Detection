from ultralytics import YOLO
from config import MODEL_PATH, CONF_THRESHOLD, IOU_THRESHOLD, MAX_DETECTIONS

_model = None

def get_model():
    global _model
    if _model is None:
        _model = YOLO(str(MODEL_PATH))
    return _model


def detect(image):
    """
    Run YOLO on an image and return structured detections.
    
    Args:
        image: numpy array (BGR, as read by cv2)
    
    Returns:
        dict with keys:
            target_face:   {cx, cy, w, h, conf} or None
            target_center: {cx, cy, conf} or None
            arrow_tips:    [{cx, cy, conf}, ...]
            arrow_shafts:  [{cx, cy, w, h, conf}, ...]
    """
    print("=== YOLO DETECTION ===")
    model = get_model()
    
    results = model.predict(
        source=image,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        max_det=MAX_DETECTIONS,
        verbose=False
    )
    
    detections = {
        'target_face':   None,
        'target_center': None,
        'arrow_tips':    [],
        'arrow_shafts':  []
    }
    
    for box in results[0].boxes:
        name = model.names[int(box.cls)]
        xywh = box.xywh[0].tolist()     # pixel coordinates
        conf = float(box.conf)
        
        obj = {
            'cx':   xywh[0],
            'cy':   xywh[1],
            'w':    xywh[2],
            'h':    xywh[3],
            'conf': conf
        }
        
        if name == 'target_face':
            # Keep highest confidence if multiple detected
            if detections['target_face'] is None or \
               conf > detections['target_face']['conf']:
                detections['target_face'] = obj
                
        elif name == 'target_center':
            if detections['target_center'] is None or \
               conf > detections['target_center']['conf']:
                detections['target_center'] = obj
                
        elif name == 'arrow_tip':
            detections['arrow_tips'].append(obj)
            
        elif name == 'arrow_shaft':
            detections['arrow_shafts'].append(obj)
    
    return detections