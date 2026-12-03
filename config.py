from pathlib import Path

# Application information
APP_NAME = "PCB Recovery Planner"
APP_VERSION = "1.0.0"

PROJECT_TITLE = (
    "AI-Based PCB Component Detection and "
    "Safe Material-Recovery Planner for E-Waste Recycling"
)

# Project directories
BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
SAMPLE_IMAGES_DIR = BASE_DIR / "sample_images"
OUTPUT_DIR = BASE_DIR / "outputs"
ANNOTATED_DIR = OUTPUT_DIR / "annotated"
REPORTS_DIR = OUTPUT_DIR / "reports"
DB_DIR = BASE_DIR / "db"
ASSETS_DIR = BASE_DIR / "assets"

# Model and database paths
MODEL_PATH = MODELS_DIR / "pcb_yolo.pt"
DATABASE_PATH = DB_DIR / "analyses.db"

# Detection configuration
IMAGE_SIZE = 1024
CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD = 0.50
MAX_DETECTIONS = 500
DEVICE = "cpu"

# Image upload configuration
MAX_UPLOAD_MB = 20
ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png")

# Tiled inference configuration
TILE_SIZE = 1024
TILE_OVERLAP = 0.25

# Model classes - preserve exact training order
CLASS_NAMES = {
    0: "Resistor",
    1: "Capacitor",
    2: "Electrolytic Capacitor",
    3: "IC",
    4: "Inductor",
    5: "Diode",
    6: "LED",
    7: "Transistor",
    8: "Oscillator",
    9: "Connector",
    10: "Switch/Button",
    11: "Other",
    12: "Marker",
}

SAFETY_DISCLAIMER = (
    "This application provides preliminary decision support "
    "based on visual component detection. It cannot determine "
    "chemical composition, electrical condition, or actual "
    "component safety. All recovery recommendations require "
    "manual verification and authorized e-waste handling."
)


def initialize_directories():
    """Create application directories if they do not exist."""

    directories = [
        MODELS_DIR,
        SAMPLE_IMAGES_DIR,
        OUTPUT_DIR,
        ANNOTATED_DIR,
        REPORTS_DIR,
        DB_DIR,
        ASSETS_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    initialize_directories()

    print("Configuration loaded successfully")
    print("Project directory:", BASE_DIR)
    print("Model path:", MODEL_PATH)
    print("Number of classes:", len(CLASS_NAMES))
    print("Model available:", MODEL_PATH.exists())
    print("Device:", DEVICE)