from pathlib import Path

# Paths
MODEL_PATH = Path('./models/best.pt')
IMAGES_DIR = Path('./images/results')

# Model settings
CONF_THRESHOLD = 0.25
IOU_THRESHOLD  = 0.45
MAX_DETECTIONS = 50

# Perspective correction
RED_HSV_LOWER_1    = (0,   80, 80)
RED_HSV_UPPER_1    = (10,  255, 255)
RED_HSV_LOWER_2    = (170, 80, 80)
RED_HSV_UPPER_2    = (180, 255, 255)
MORPH_KERNEL_SIZE  = 7
RED_ZONE_RATIO = 0.4

# Scoring
BOUNDARY_TOLERANCE = 0.015

# Official WA 122cm target ring ratios
# (outer edge of each ring as fraction of total target radius)
WA_122_RINGS = [
    (0.05, 10),
    (0.1, 10),
    (0.2, 9),
    (0.3, 8),
    (0.4, 7),
    (0.5, 6),
    (0.6, 5),
    (0.7, 4),
    (0.8, 3),
    (0.9, 2),
    (1.0, 1)
]