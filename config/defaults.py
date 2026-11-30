"""Default constants, model specs, and safe limits for AI Training Studio."""

from __future__ import annotations

APP_NAME = "AI Training Studio"
APP_VERSION = "0.1.0-mvp"
APP_PHASE = "Phase 1 — End-to-End MVP"

# Detection families share one Ultralytics train/predict path. The UI picks a family, then a size.
DEFAULT_MODEL_FAMILY = "yolo11"
DEFAULT_MODEL_SIZE = "s"
DEFAULT_TASK = "detect"

_SIZE_SPECS = (
    ("n", "Nano", "fastest training and lowest VRAM usage"),
    ("s", "Small", "balanced speed and accuracy"),
    ("m", "Medium", "higher accuracy with moderate VRAM"),
    ("l", "Large", "high accuracy for larger GPUs"),
    ("x", "Extra Large", "highest capacity and VRAM demand"),
)


def _detection_family(label: str, weight_stem: str) -> dict:
    sizes: dict[str, dict[str, str]] = {}
    for key, size_label, detail in _SIZE_SPECS:
        model_id = f"{weight_stem}{key}"
        sizes[key] = {
            "model_id": model_id,
            "pretrained_weights": f"{model_id}.pt",
            "size_label": size_label,
            "description": f"{size_label} — {detail}",
        }
    return {"label": label, "sizes": sizes}


DETECT_MODEL_FAMILIES = {
    "yolov8": _detection_family("YOLOv8", "yolov8"),
    "yolo11": _detection_family("YOLO11", "yolo11"),
    "yolo26": _detection_family("YOLO26", "yolo26"),
}

# Legacy single-dropdown map used by the unused training page.
YOLO11_MODEL_VARIANTS = {
    f"YOLO11{size}": {
        "model_id": info["model_id"],
        "pretrained_weights": info["pretrained_weights"],
        "description": info["description"],
    }
    for size, info in DETECT_MODEL_FAMILIES["yolo11"]["sizes"].items()
}

DEFAULT_MODEL_VARIANT_LABEL = "YOLO11s"


def family_choices() -> list[tuple[str, str]]:
    return [(meta["label"], family_id) for family_id, meta in DETECT_MODEL_FAMILIES.items()]


def size_choices(family_id: str | None) -> list[tuple[str, str]]:
    family = DETECT_MODEL_FAMILIES.get(family_id or "") or DETECT_MODEL_FAMILIES[DEFAULT_MODEL_FAMILY]
    return [(f"{size} — {info['size_label']}", size) for size, info in family["sizes"].items()]


def model_spec(family_id: str | None, size: str | None) -> dict[str, str] | None:
    family = DETECT_MODEL_FAMILIES.get(family_id or "")
    if family is None:
        return None
    return family["sizes"].get(size or "")


def official_pretrained_names() -> set[str]:
    return {
        info["pretrained_weights"]
        for family in DETECT_MODEL_FAMILIES.values()
        for info in family["sizes"].values()
    }

# Training defaults & safety bounds
DEFAULT_EPOCHS = 50
MIN_EPOCHS = 1
MAX_EPOCHS = 1000

DEFAULT_BATCH_SIZE = 16
MIN_BATCH_SIZE = 1
MAX_BATCH_SIZE = 256

DEFAULT_IMG_SIZE = 640
ALLOWED_IMG_SIZES = [320, 416, 512, 640, 768, 800, 960, 1024, 1280]

DEFAULT_SEED = 42
DEFAULT_PATIENCE = 50
DEFAULT_WORKERS = 2

# Inference defaults
DEFAULT_CONF_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.45

# Export formats (Phase 1 = PyTorch .pt only)
PHASE1_EXPORT_FORMATS = ["pt"]
PLANNED_EXPORT_FORMATS = [
    ("torchscript", "TorchScript (.torchscript) — เพิ่มเติมใน Phase 5"),
    ("openvino", "OpenVINO — เพิ่มเติมใน Phase 5"),
    ("tensorrt", "TensorRT (.engine) — เพิ่มเติมใน Phase 5"),
]

# Upload & Archive safety limits
MAX_UPLOAD_ARCHIVE_MB = 2048  # 2 GB
MAX_EXTRACTED_SIZE_MB = 8192  # 8 GB
MAX_ARCHIVE_FILES = 100_000
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ALLOWED_LABEL_EXTENSIONS = {".txt"}
ALLOWED_YAML_EXTENSIONS = {".yaml", ".yml"}

# Monitoring & process settings
DEFAULT_MONITOR_REFRESH_SECONDS = 3.0
MIN_MONITOR_REFRESH_SECONDS = 1.5
MAX_MONITOR_REFRESH_SECONDS = 30.0
HEARTBEAT_STALE_SECONDS = 120.0
GRACEFUL_STOP_TIMEOUT_SECONDS = 45.0
MAX_LOG_LINES_UI = 250
SAMPLE_PREVIEW_COUNT = 8
