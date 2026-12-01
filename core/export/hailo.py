"""Read a trained Ultralytics .pt and compile it to a Hailo .hef file.

Image size, task, family, and class names come from the checkpoint. The caller
chooses the chip and the validation images used to quantize the model.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from config.defaults import DETECT_MODEL_FAMILIES

HAILO_CHIP_CHOICES: list[tuple[str, str]] = [
    ("Hailo-8", "hailo8"),
    ("Hailo-8L", "hailo8l"),
    ("Hailo-10H", "hailo10h"),
    ("Hailo-15H", "hailo15h"),
    ("Hailo-15L", "hailo15l"),
]
HAILO_ARCHS = {value for _, value in HAILO_CHIP_CHOICES}
_NMS_BAKED_FAMILIES = {"yolov8", "yolo11"}
_FAMILY_PREFIXES = ("yolov8", "yolo11", "yolo26")


@dataclass
class HailoWeightInfo:
    ok: bool
    message: str = ""
    weights_path: str = ""
    task: str = ""
    family: str = ""
    size: str = ""
    imgsz: int | None = None
    class_names: list[str] = field(default_factory=list)
    data_yaml: str | None = None
    bake_nms: bool = False

    def summary(self) -> str:
        if not self.ok:
            return self.message
        label = DETECT_MODEL_FAMILIES.get(self.family, {}).get("label", self.family or "Unknown model")
        size_info = DETECT_MODEL_FAMILIES.get(self.family, {}).get("sizes", {}).get(self.size, {})
        size_text = size_info.get("description") or self.size or "unknown size"
        names = ", ".join(self.class_names[:8]) or "—"
        if len(self.class_names) > 8:
            names += f" +{len(self.class_names) - 8}"
        lines = [
            f"**{label}** · {size_text} · detect · image size **{self.imgsz}** · classes: {names}",
            "Image size follows this file.",
        ]
        if self.bake_nms:
            lines.append("Confidence and IoU are written into the .hef for this model.")
        else:
            lines.append("Confidence and IoU stay on the device for this model, so they are not set here.")
        return "\n\n".join(lines)


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def build_uploaded_calibration_yaml(image_paths: list[str], dest_dir: str | Path) -> tuple[Path, int]:
    """Turn loose images into a one-folder dataset the Hailo exporter can read."""
    images = [Path(path) for path in image_paths if Path(path).is_file() and Path(path).suffix.lower() in _IMAGE_SUFFIXES]
    if not images:
        raise ValueError("Upload at least one image. These images quantize the file. They do not train it again.")
    root = Path(dest_dir)
    image_dir = root / "images"
    label_dir = root / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(images):
        stem = f"{index:04d}"
        shutil.copy2(source, image_dir / f"{stem}{source.suffix.lower()}")
        (label_dir / f"{stem}.txt").write_text("", encoding="utf-8")
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        f"path: {root.as_posix()}\ntrain: images\nval: images\nnames:\n  0: object\n",
        encoding="utf-8",
    )
    return yaml_path, len(images)


def calibration_note(dataset_name: str | None, val_count: int) -> str:
    """Explain the images used to quantize a .hef file. They are not a second training run."""
    if not dataset_name or val_count <= 0:
        return (
            "Choose a dataset that has validation images. "
            "Those images quantize the file so it fits the Hailo chip. They do not train it again."
        )
    note = (
        f"Calibration dataset: **{dataset_name}** · {val_count} validation images. "
        "These images quantize the file. They do not train it again."
    )
    if val_count < 300:
        note += " Hailo recommends at least 300 validation images. Conversion still uses the images in this dataset."
    return note


def unsupported_host_reason() -> str | None:
    """Hailo Dataflow Compiler compiles only on Linux x86_64."""
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Linux" and machine in {"x86_64", "amd64"}:
        return None
    return (
        "Hailo compilation runs on Linux x86_64. "
        "On Colab, install the Hailo Dataflow Compiler wheel in this environment, then convert again."
    )


def parse_checkpoint(ckpt: Any) -> HailoWeightInfo:
    """Read export settings from an Ultralytics checkpoint dict."""
    if not isinstance(ckpt, dict):
        return HailoWeightInfo(False, "This .pt file does not contain Ultralytics training details.")
    model = ckpt.get("model")
    if model is None:
        return HailoWeightInfo(False, "This .pt file does not contain a model.")
    args = _mapping(ckpt.get("train_args"))
    task = str(args.get("task") or getattr(model, "task", "") or "")
    if task != "detect":
        return HailoWeightInfo(False, "Hailo export in this studio supports detection models.")
    yaml_info = _mapping(getattr(model, "yaml", None))
    family, size = _family_and_size(str(yaml_info.get("yaml_file") or ""))
    imgsz = _positive_int(args.get("imgsz"))
    if imgsz is None:
        return HailoWeightInfo(False, "This .pt file does not record the image size used for training.")
    names = _class_names(getattr(model, "names", None))
    data_yaml = _existing_file(args.get("data"))
    return HailoWeightInfo(
        ok=True,
        task=task,
        family=family,
        size=size,
        imgsz=imgsz,
        class_names=names,
        data_yaml=data_yaml,
        bake_nms=family in _NMS_BAKED_FAMILIES,
    )


def load_weight_info(path: str | Path) -> HailoWeightInfo:
    """Load a .pt file and return the settings the Hailo export must follow."""
    weight_path = Path(path)
    if not weight_path.is_file():
        return HailoWeightInfo(False, "The .pt file was not found.", weights_path=str(weight_path))
    try:
        import torch
        import ultralytics  # noqa: F401  (registers checkpoint classes)

        checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return HailoWeightInfo(False, f"Could not read this .pt file: {exc}", weights_path=str(weight_path))
    info = parse_checkpoint(checkpoint)
    info.weights_path = str(weight_path)
    return info


def match_calibration_dataset(data_yaml: str | None, datasets: list[dict[str, Any]]) -> str | None:
    """Pick the workspace dataset that still contains the yaml path stored in the checkpoint."""
    if not data_yaml:
        return None
    try:
        wanted = str(Path(data_yaml).resolve())
    except OSError:
        wanted = str(data_yaml)
    for dataset in datasets:
        for key in ("resolved_yaml_path", "data_yaml_path"):
            candidate = dataset.get(key)
            if not candidate:
                continue
            try:
                if str(Path(candidate).resolve()) == wanted:
                    return str(dataset.get("dataset_id") or "")
            except OSError:
                continue
        root = dataset.get("dataset_root")
        if root:
            try:
                Path(wanted).resolve().relative_to(Path(root).resolve())
                return str(dataset.get("dataset_id") or "")
            except (OSError, ValueError):
                continue
    return None


def hailo_python() -> Path | None:
    """Return a Python that has the Hailo compiler, when the app itself is on a newer Python."""
    candidates: list[Path] = []
    configured = os.environ.get("HAILO_PYTHON")
    if configured:
        candidates.append(Path(configured))
    marker = Path("/content/hailo-python.txt")
    if marker.is_file():
        recorded = marker.read_text(encoding="utf-8").strip()
        if recorded:
            candidates.append(Path(recorded))
    candidates.append(Path("/content/hailo-py310/bin/python"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _ensure_hailo_user() -> None:
    """Hailo reads the USER name while placing the model. Colab does not set it."""
    if not os.environ.get("USER"):
        os.environ["USER"] = "hailo"


def compile_hef(
    weights_path: str | Path,
    chip: str,
    data_yaml: str | Path,
    imgsz: int,
    dest_dir: str | Path,
    conf: float = 0.25,
    iou: float = 0.5,
    bake_nms: bool = False,
    on_stage: Callable[[str], None] | None = None,
) -> Path:
    """Compile one detection checkpoint to a .hef file and copy it into dest_dir."""
    _ensure_hailo_user()
    reason = unsupported_host_reason()
    if reason:
        raise RuntimeError(reason)
    arch = str(chip or "").lower()
    if arch not in HAILO_ARCHS:
        raise ValueError(f"Choose a Hailo chip. Valid targets are {', '.join(sorted(HAILO_ARCHS))}.")
    yaml_path = Path(data_yaml)
    if not yaml_path.is_file():
        raise FileNotFoundError("The calibration dataset yaml was not found.")
    if os.environ.get("HAILO_COMPILE_CHILD") == "1" or _hailo_sdk_installed():
        return _compile_hef_here(weights_path, arch, yaml_path, imgsz, dest_dir, conf, iou, bake_nms, on_stage)
    helper = hailo_python()
    if helper is None:
        raise RuntimeError(
            "Install the Hailo Dataflow Compiler into Python 3.10, then convert again. "
            "On Colab, upload the wheel to /content and run the installer cell."
        )
    return _compile_hef_with(helper, weights_path, arch, yaml_path, imgsz, dest_dir, conf, iou, bake_nms, on_stage)


def _hailo_sdk_installed() -> bool:
    try:
        from hailo_sdk_client import ClientRunner  # noqa: F401
    except ImportError:
        return False
    return True


_STAGE_MARK = "HAILO_STAGE\t"
_PATH_MARK = "HAILO_HEF_PATH="

_RUNNER_STAGES = (
    ("translate_onnx_model", "Translating the model for the Hailo chip"),
    ("load_model_script", "Loading the optimization settings"),
    ("optimize", "Tuning the model from the calibration images"),
    ("compile", "Placing the model onto the Hailo chip"),
)


def _stage(on_stage: Callable[[str], None] | None, message: str) -> None:
    if on_stage is not None:
        on_stage(message)
    elif os.environ.get("HAILO_COMPILE_CHILD") == "1":
        print(_STAGE_MARK + message, flush=True)


def _meminfo_kib(meminfo: str, key: str) -> int:
    prefix = key if key.endswith(":") else f"{key}:"
    for line in meminfo.splitlines():
        if line.startswith(prefix):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
    return 0


def compiler_memory_is_tight(meminfo: str, minimum_gib: float = 20) -> bool:
    """Hailo's chip-placement step is killed when RAM plus swap is about 12 GB."""
    available = _meminfo_kib(meminfo, "MemAvailable:") + _meminfo_kib(meminfo, "SwapFree:")
    return available / (1024 * 1024) < minimum_gib


def _ensure_compiler_memory(on_stage: Callable[[str], None] | None) -> None:
    """Add a swap file on Linux when the machine would otherwise kill the compiler."""
    if platform.system() != "Linux":
        return
    meminfo_path = Path("/proc/meminfo")
    if not meminfo_path.is_file():
        return
    meminfo = meminfo_path.read_text(encoding="utf-8", errors="replace")
    if not compiler_memory_is_tight(meminfo):
        return
    swap_path = Path("/swapfile-hailo")
    swaps = Path("/proc/swaps")
    if swaps.is_file() and str(swap_path) in swaps.read_text(encoding="utf-8", errors="replace"):
        return
    _stage(on_stage, "Adding disk memory so the model can be placed on the Hailo chip")
    if not swap_path.is_file() or swap_path.stat().st_size < 15 * 1024**3:
        created = subprocess.run(["fallocate", "-l", "16G", str(swap_path)], check=False).returncode == 0
        if not created:
            subprocess.run(["dd", "if=/dev/zero", f"of={swap_path}", "bs=1M", "count=16384"], check=False)
    subprocess.run(["chmod", "600", str(swap_path)], check=False)
    subprocess.run(["mkswap", str(swap_path)], check=False)
    subprocess.run(["swapon", str(swap_path)], check=False)


def _compile_hef_here(
    weights_path: str | Path,
    arch: str,
    yaml_path: Path,
    imgsz: int,
    dest_dir: str | Path,
    conf: float,
    iou: float,
    bake_nms: bool,
    on_stage: Callable[[str], None] | None,
) -> Path:
    if not _hailo_sdk_installed():
        raise RuntimeError(
            "Install the Hailo Dataflow Compiler into Python 3.10, then convert again. "
            "On Colab, upload the wheel to /content and run the installer cell."
        )
    _ensure_compiler_memory(on_stage)
    from ultralytics import YOLO

    import hailo_sdk_client

    export_args: dict[str, Any] = {
        "format": "hailo",
        "name": arch,
        "imgsz": int(imgsz),
        "data": str(yaml_path),
    }
    if bake_nms:
        export_args["conf"] = float(conf)
        export_args["iou"] = float(iou)
    runner_cls = hailo_sdk_client.ClientRunner
    saved = {name: getattr(runner_cls, name) for name, _message in _RUNNER_STAGES}
    for name, message in _RUNNER_STAGES:
        original = saved[name]

        def _wrapped(original=original, message=message):
            def _call(self, *args, **kwargs):
                _stage(on_stage, message)
                return original(self, *args, **kwargs)

            return _call

        setattr(runner_cls, name, _wrapped())
    try:
        _stage(on_stage, "Exporting the model to ONNX")
        output = YOLO(str(weights_path)).export(**export_args)
    finally:
        for name, original in saved.items():
            setattr(runner_cls, name, original)
    produced = _find_hef(Path(output))
    destination_dir = Path(dest_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _stage(on_stage, "Saving the .hef file")
    destination = destination_dir / f"{Path(weights_path).stem}_{arch}_{stamp}.hef"
    shutil.copy2(produced, destination)
    return destination


_PROGRESS_RE = re.compile(
    r"(?P<name>Calibration|Full Quant Analysis):\s*(?P<pct>\d+)%.*?(?P<done>\d+)/(?P<total>\d+)"
)


def progress_status(piece: str) -> str | None:
    """Turn one Hailo progress-bar update into a short step name."""
    match = _PROGRESS_RE.search(piece)
    if match is None:
        return None
    return f"{match.group('name')} {match.group('pct')}% ({match.group('done')}/{match.group('total')})"


def compiler_failure_message(stderr: str, return_code: int, notes: list[str] | None = None) -> str:
    """Drop finished progress bars and keep the compiler's actual failure."""
    kept: list[str] = []
    for line in stderr.replace("\r", "\n").splitlines():
        stripped = line.strip()
        if not stripped or progress_status(stripped):
            continue
        kept.append(stripped)
    for note in notes or []:
        stripped = note.strip()
        if stripped and progress_status(stripped) is None:
            kept.append(stripped)
    if kept:
        return "\n".join(kept[-30:])
    if return_code in {137, -9, 9}:
        return (
            "The compiler ran out of memory while placing the model onto the Hailo chip. "
            "Calibration had already finished. Use a Colab runtime with more memory."
        )
    return (
        "The compiler stopped while placing the model onto the Hailo chip "
        f"(exit code {return_code}). Calibration had already finished."
    )


def read_compile_stream(
    lines: Iterator[str],
    on_stage: Callable[[str], None] | None = None,
    notes: list[str] | None = None,
) -> str | None:
    """Read compiler output and report each stage line. Returns the .hef path when one is printed."""
    produced: str | None = None
    for line in lines:
        text = line.strip()
        if text.startswith(_STAGE_MARK):
            _stage(on_stage, text[len(_STAGE_MARK) :].strip())
        elif text.startswith(_PATH_MARK):
            produced = text[len(_PATH_MARK) :].strip()
        elif text and notes is not None:
            notes.append(text)
    return produced


def _compile_hef_with(
    python: Path,
    weights_path: str | Path,
    arch: str,
    yaml_path: Path,
    imgsz: int,
    dest_dir: str | Path,
    conf: float,
    iou: float,
    bake_nms: bool,
    on_stage: Callable[[str], None] | None,
) -> Path:
    """Run the compiler with the Python 3.10 environment prepared on Colab."""
    project_root = Path(__file__).resolve().parents[2]
    payload = {
        "weights_path": str(weights_path),
        "chip": arch,
        "data_yaml": str(yaml_path),
        "imgsz": int(imgsz),
        "dest_dir": str(dest_dir),
        "conf": float(conf),
        "iou": float(iou),
        "bake_nms": bool(bake_nms),
    }
    code = (
        "import json, os, sys\n"
        "os.environ['HAILO_COMPILE_CHILD'] = '1'\n"
        "from core.export.hailo import compile_hef\n"
        "print('HAILO_HEF_PATH=' + str(compile_hef(**json.loads(sys.stdin.read()))), flush=True)\n"
    )
    env = os.environ.copy()
    env["HAILO_COMPILE_CHILD"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["USER"] = os.environ.get("USER") or "hailo"
    env["PYTHONPATH"] = str(project_root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [str(python), "-u", "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(project_root),
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    stderr_parts: list[str] = []
    stdout_notes: list[str] = []
    last_progress = ""

    def _drain_stderr() -> None:
        nonlocal last_progress
        pending = ""
        while True:
            chunk = proc.stderr.read(4096)
            if not chunk:
                break
            stderr_parts.append(chunk)
            pending += chunk
            while True:
                breaks = [index for index in (pending.find("\n"), pending.find("\r")) if index >= 0]
                if not breaks:
                    break
                cut = min(breaks)
                piece, pending = pending[:cut], pending[cut + 1 :]
                status = progress_status(piece)
                if status and status != last_progress:
                    last_progress = status
                    _stage(on_stage, status)
        status = progress_status(pending)
        if status and status != last_progress:
            _stage(on_stage, status)

    drain = threading.Thread(target=_drain_stderr, daemon=True)
    drain.start()
    proc.stdin.write(json.dumps(payload))
    proc.stdin.close()
    produced = read_compile_stream(proc.stdout, on_stage, stdout_notes)
    return_code = proc.wait()
    drain.join(timeout=30)
    if return_code != 0 or not produced:
        raise RuntimeError(compiler_failure_message("".join(stderr_parts), return_code, stdout_notes))
    return Path(produced)


def _find_hef(output: Path) -> Path:
    if output.is_file() and output.suffix == ".hef":
        return output
    if output.is_dir():
        files = sorted(output.glob("*.hef"))
        if files:
            return files[0]
    raise FileNotFoundError("Hailo compilation finished without a .hef file.")


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, SimpleNamespace):
        return vars(value)
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    return {}


def _family_and_size(yaml_file: str) -> tuple[str, str]:
    stem = Path(yaml_file).stem.lower()
    for prefix in _FAMILY_PREFIXES:
        if stem.startswith(prefix):
            return prefix, stem[len(prefix):]
    return "", ""


def _positive_int(value: Any) -> int | None:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return number


def _class_names(names: Any) -> list[str]:
    if isinstance(names, dict):
        ordered = sorted(names.items(), key=lambda item: int(item[0]) if str(item[0]).isdigit() else str(item[0]))
        return [str(name) for _, name in ordered]
    if isinstance(names, (list, tuple)):
        return [str(name) for name in names]
    return []


def _existing_file(value: Any) -> str | None:
    if not value:
        return None
    path = Path(str(value))
    if path.is_file():
        return str(path)
    return None
