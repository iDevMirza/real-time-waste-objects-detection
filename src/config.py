from pathlib import Path
import torch


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "MobileNetV3-Large-FT.pt"

YOLO_MODEL_PATH = MODEL_DIR / "yolo11n.pt"

IMAGE_PATH = BASE_DIR / "images" / "test.jpg"

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# HARDWARE CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

YOLO_DEVICE = 0 if DEVICE.type == "cuda" else "cpu"

USE_FP16 = DEVICE.type == "cuda"


# ==========================================
# MOBILENETV3 CONFIGURATION
# ==========================================

MODEL_NAME = "mobilenetv3_large_100"

IMAGE_SIZE = 224

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

NUM_CLASSES = len(CLASS_NAMES)

MEAN = [0.485, 0.456, 0.406]

STD = [0.229, 0.224, 0.225]

CONFIDENCE_THRESHOLD = 0.45

BATCH_SIZE = 8

USE_FP16 = DEVICE.type == "cuda"


# ==========================================
# YOLO CONFIGURATION
# ==========================================

YOLO_IMAGE_SIZE = 640

YOLO_CONFIDENCE = 0.25

YOLO_IOU_THRESHOLD = 0.45

MAX_DETECTIONS = 50

MIN_BOX_SIZE = 16


# Only process potential waste objects
YOLO_ALLOWED_CLASSES = {
    "bottle",
    "cup",
    "wine glass",
    "bowl",
    "fork",
    "knife",
    "spoon",
    "book"
}


# ==========================================
# CAMERA CONFIGURATION
# ==========================================

CAMERA_INDEX = 0

CAMERA_WIDTH = 640

CAMERA_HEIGHT = 480

CAMERA_FPS = 30

DETECTION_INTERVAL = 0.05

MAX_RESULT_AGE = 1.0

WINDOW_NAME = "Hybrid Waste Detection System"


# ==========================================
# OBJECT TRACKING
# ==========================================

TRACK_IOU_THRESHOLD = 0.25

TRACK_SMOOTHING = 0.65

LABEL_HISTORY_SIZE = 10

MIN_CONFIRMATIONS = 3

MAX_MISSED = 8

MAX_TRACK_AGE = 0.75

MAX_RESULT_AGE = 1.0

# ==========================================
# CONFIDENCE HYSTERESIS
# ==========================================

NEW_TRACK_CONFIDENCE = 0.70

EXISTING_TRACK_CONFIDENCE = 0.45

PROBABILITY_SMOOTHING = 0.25

LABEL_SWITCH_MARGIN = 0.15

LABEL_SWITCH_CONFIRMATIONS = 4

DEBUG_DETECTIONS = False

# ==========================================
# CAMERA CONFIGURATION
# ==========================================

CAMERA_INDEX = 0

CAMERA_WIDTH = 640

CAMERA_HEIGHT = 480

CAMERA_FPS = 30

DETECTION_INTERVAL = 0.03

WINDOW_NAME = "Hybrid Waste Detection System"


# ==========================================
# CLASS COLOURS (BGR)
# ==========================================

CLASS_COLORS = {

    "cardboard": (0, 140, 255),

    "glass": (60, 200, 60),

    "metal": (0, 220, 255),

    "paper": (220, 80, 180),

    "plastic": (255, 170, 0),

    "trash": (40, 40, 240)
}