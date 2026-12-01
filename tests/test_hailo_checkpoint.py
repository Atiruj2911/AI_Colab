"""Hailo export reads image size and model identity from the checkpoint."""

from __future__ import annotations

import platform
import tempfile
import os
import unittest
from pathlib import Path

from core.export.hailo import (
    _ensure_hailo_user,
    build_uploaded_calibration_yaml,
    calibration_note,
    compile_hef,
    compiler_failure_message,
    compiler_memory_is_tight,
    hailo_python,
    match_calibration_dataset,
    parse_checkpoint,
    progress_status,
    read_compile_stream,
    unsupported_host_reason,
)


class _Model:
    def __init__(self, yaml_file: str, names: dict[int, str]) -> None:
        self.yaml = {"yaml_file": yaml_file}
        self.names = names


class HailoCheckpointTests(unittest.TestCase):
    def test_yolo26_locks_image_size_and_skips_nms_thresholds(self) -> None:
        info = parse_checkpoint(
            {
                "train_args": {"task": "detect", "imgsz": 640, "data": "missing.yaml"},
                "model": _Model("yolo26n.yaml", {0: "Board"}),
            }
        )
        self.assertTrue(info.ok)
        self.assertEqual(info.family, "yolo26")
        self.assertEqual(info.size, "n")
        self.assertEqual(info.imgsz, 640)
        self.assertEqual(info.class_names, ["Board"])
        self.assertFalse(info.bake_nms)
        self.assertIsNone(info.data_yaml)
        self.assertIn("640", info.summary())

    def test_yolo11_bakes_nms_thresholds(self) -> None:
        info = parse_checkpoint(
            {
                "train_args": {"task": "detect", "imgsz": [640, 640], "data": "missing.yaml"},
                "model": _Model("yolo11s.yaml", {0: "Board"}),
            }
        )
        self.assertTrue(info.ok)
        self.assertEqual(info.family, "yolo11")
        self.assertEqual(info.size, "s")
        self.assertEqual(info.imgsz, 640)
        self.assertTrue(info.bake_nms)

    def test_non_detection_is_rejected(self) -> None:
        info = parse_checkpoint(
            {
                "train_args": {"task": "segment", "imgsz": 640},
                "model": _Model("yolo11n-seg.yaml", {0: "A"}),
            }
        )
        self.assertFalse(info.ok)

    def test_dataset_match_uses_the_yaml_stored_in_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            yaml_path = root / "resolved_data.yaml"
            yaml_path.write_text("path: .\n", encoding="utf-8")
            matched = match_calibration_dataset(
                str(yaml_path),
                [
                    {
                        "dataset_id": "set-a",
                        "dataset_root": str(root),
                        "resolved_yaml_path": str(yaml_path),
                        "data_yaml_path": None,
                    }
                ],
            )
            self.assertEqual(matched, "set-a")
            self.assertIsNone(match_calibration_dataset(str(root / "gone.yaml"), []))

    def test_uploaded_images_become_a_calibration_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "board.jpg"
            image.write_bytes(b"not-a-real-jpeg")
            yaml_path, count = build_uploaded_calibration_yaml([str(image), str(root / "notes.txt")], root / "calib")
            self.assertEqual(count, 1)
            self.assertTrue(yaml_path.is_file())
            self.assertTrue((root / "calib" / "images" / "0000.jpg").is_file())
            text = yaml_path.read_text(encoding="utf-8")
            self.assertIn("val: images", text)

    def test_calibration_note_explains_quantization(self) -> None:
        empty = calibration_note(None, 0)
        self.assertIn("do not train", empty)
        small = calibration_note("boards", 4)
        self.assertIn("4 validation images", small)
        self.assertIn("300", small)

    def test_hailo_python_comes_from_the_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            python = Path(tmp) / "python"
            python.write_text("", encoding="utf-8")
            previous = os.environ.get("HAILO_PYTHON")
            os.environ["HAILO_PYTHON"] = str(python)
            try:
                self.assertEqual(hailo_python(), python)
            finally:
                if previous is None:
                    os.environ.pop("HAILO_PYTHON", None)
                else:
                    os.environ["HAILO_PYTHON"] = previous

    def test_compile_stream_reports_each_stage(self) -> None:
        seen: list[str] = []
        produced = read_compile_stream(
            [
                "HAILO_STAGE\tExporting the model to ONNX\n",
                "noise from the compiler\n",
                "HAILO_STAGE\tTuning the model from the calibration images\n",
                "HAILO_HEF_PATH=/tmp/model.hef\n",
            ],
            seen.append,
        )
        self.assertEqual(
            seen,
            [
                "Exporting the model to ONNX",
                "Tuning the model from the calibration images",
            ],
        )
        self.assertEqual(produced, "/tmp/model.hef")

    def test_progress_bar_becomes_a_step_and_is_not_the_error(self) -> None:
        raw = (
            "Calibration: 0%| | 0/48 [00:00<?, ?it/s]\r"
            "Calibration: 100%|████| 48/48 [01:10<00:00, 1.48s/it]\n"
            "Full Quant Analysis: 100%|█| 2/2 [02:28<00:00, 74.35s/it]\n"
        )
        self.assertEqual(progress_status(raw.splitlines()[-1]), "Full Quant Analysis 100% (2/2)")
        message = compiler_failure_message(raw + "Traceback (most recent call last):\nRuntimeError: compile failed\n", 1)
        self.assertIn("compile failed", message)
        self.assertNotIn("Calibration:", message)
        killed = compiler_failure_message(raw, 137)
        self.assertIn("ran out of memory", killed)

    def test_tight_colab_memory_needs_extra_swap(self) -> None:
        tight = "MemAvailable:    8000000 kB\nSwapFree:           0 kB\n"
        roomy = "MemAvailable:   24000000 kB\nSwapFree:    8000000 kB\n"
        self.assertTrue(compiler_memory_is_tight(tight))
        self.assertFalse(compiler_memory_is_tight(roomy))

    def test_missing_user_name_is_filled_for_hailo(self) -> None:
        previous = os.environ.pop("USER", None)
        try:
            _ensure_hailo_user()
            self.assertEqual(os.environ["USER"], "hailo")
        finally:
            if previous is None:
                os.environ.pop("USER", None)
            else:
                os.environ["USER"] = previous

    def test_compile_is_blocked_outside_linux_x86_64(self) -> None:
        reason = unsupported_host_reason()
        if platform.system() == "Linux" and platform.machine().lower() in {"x86_64", "amd64"}:
            self.assertIsNone(reason)
            return
        self.assertIn("Linux x86_64", reason or "")
        with self.assertRaises(RuntimeError) as caught:
            compile_hef("model.pt", "hailo8l", "data.yaml", 640, "out")
        self.assertIn("Linux x86_64", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
