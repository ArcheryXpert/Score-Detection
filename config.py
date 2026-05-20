from pathlib import Path
import numpy as np

# Paths
MODEL_PATH = Path('./models/best.pt')
IMAGES_DIR = Path('./images/results')

# Model settings
CONF_THRESHOLD = 0.25
IOU_THRESHOLD  = 0.45
MAX_DETECTIONS = 50

# Perspective correction
MORPH_KERNEL_SIZE  = 7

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

ZONE_DEFS = [
    {
        "name": "yellow",
        "fraction": 0.20,           # outer radius as fraction of full target R
        "ranges": [
            (np.array([15,  80,  80]), np.array([35, 255, 255])),
        ],
    },
    {
        "name": "red",
        "fraction": 0.40,
        "ranges": [
            (np.array([0,   80, 80]), np.array([10,  255, 255])),
            (np.array([170, 80, 80]), np.array([180, 255, 255])),
        ],
    },
    {
        "name": "blue",
        "fraction": 0.60,
        "ranges": [
            (np.array([95, 60, 60]), np.array([115, 255, 255])),
        ],
    },
    {
        "name": "black",
        "fraction": 0.80,
        "ranges": [
            (np.array([0, 0, 0]), np.array([180, 255, 50])),
        ],
    },
    {
        "name": "white",
        "fraction": 1.00,
        "ranges": [
            (np.array([0, 0, 180]), np.array([180, 30, 255])),
        ],
    },
]