"""Convert a detection .pt to a Hailo .hef file without leaving this page."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gradio as gr

from application.app_controller import AppController
from core.export.hailo import HAILO_CHIP_CHOICES, calibration_note
from ui.components.common import render_page_header


def _run_choices(controller: AppController) -> list[tuple[str, str]]:
    choices: list[tuple[str, str]] = []
    for job in controller.list_runs():
        candidates = []
        if job.best_checkpoint_path:
            candidates.append(Path(job.best_checkpoint_path))
        if job.run_dir:
            candidates.append(Path(job.run_dir) / "weights" / "best.pt")
        if any(path.is_file() for path in candidates):
            choices.append((job.run_name, job.run_id))
    return choices


def build_convert_page(controller: AppController) -> dict[str, Any]:
    """Standalone Hailo conversion: an existing dataset or newly uploaded images."""

    def _view(
        weight_source: str,
        run_id: str | None,
        weight_file: str | None,
        calib_source: str,
        dataset_id: str | None,
        image_files: list[str] | None,
    ):
        runs = _run_choices(controller)
        run_ids = {value for _, value in runs}
        selected_run = run_id if run_id in run_ids else (runs[0][1] if runs else None)
        inspected = controller.inspect_for_hef(weight_source or "upload", selected_run, weight_file)
        dataset_choices = inspected["dataset_choices"]
        dataset_ids = {value for _, value in dataset_choices}
        selected_dataset = dataset_id if dataset_id in dataset_ids else inspected["dataset_id"]
        if selected_dataset not in dataset_ids:
            selected_dataset = dataset_choices[0][1] if dataset_choices else None
        if not image_files:
            image_count = 0
        elif isinstance(image_files, (str, Path)):
            image_count = 1
        else:
            image_count = len(image_files)
        if calib_source == "upload":
            if image_count:
                note = (
                    f"{image_count} uploaded images. "
                    "These images quantize the file. They do not train it again."
                )
            else:
                note = "Upload images below. These images quantize the file. They do not train it again."
        else:
            matched = next((label for label, value in dataset_choices if value == selected_dataset), None)
            count = 0
            if matched and "val " in matched:
                try:
                    count = int(matched.split("val ", 1)[1].split(" ", 1)[0])
                except ValueError:
                    count = 0
            name = matched.split(" (val ", 1)[0] if matched else None
            note = calibration_note(name, count)
        show_thresholds = bool(inspected["bake_nms"])
        return (
            gr.update(visible=(weight_source == "upload")),
            gr.update(visible=(weight_source == "run"), choices=runs, value=selected_run),
            inspected.get("model_text", inspected["text"]) + "\n\n" + note,
            gr.update(visible=(calib_source == "upload")),
            gr.update(visible=(calib_source == "dataset"), choices=dataset_choices, value=selected_dataset),
            gr.update(visible=show_thresholds),
            gr.update(visible=show_thresholds),
        )

    initial_runs = _run_choices(controller)
    initial_weight_source = "run" if initial_runs else "upload"
    initial_datasets = controller.inspect_for_hef("upload", None, None)["dataset_choices"]
    initial_calib_source = "dataset" if initial_datasets else "upload"

    with gr.Column(visible=False) as container:
        gr.HTML(
            render_page_header(
                "Convert",
                "Turn a detection .pt into a Hailo .hef file. Image size is read from the file.",
            )
        )
        gr.Markdown(
            "Use a dataset already in this workspace, or upload images here. "
            "Compilation runs on Linux x86_64 after the Hailo Dataflow Compiler is installed, such as on Colab."
        )
        weight_source = gr.Radio(
            label="Weight source",
            choices=[("best.pt of a training run", "run"), ("Upload a .pt", "upload")],
            value=initial_weight_source,
        )
        run_dd = gr.Dropdown(
            label="Training run",
            choices=initial_runs,
            value=initial_runs[0][1] if initial_runs else None,
            visible=initial_weight_source == "run",
        )
        weight_file = gr.File(
            label="Upload .pt",
            file_types=[".pt"],
            type="filepath",
            visible=initial_weight_source == "upload",
        )
        info_md = gr.Markdown("Upload a .pt file, or choose a training run.")
        with gr.Row():
            chip_dd = gr.Dropdown(label="Hailo chip", choices=HAILO_CHIP_CHOICES, value="hailo8l")
            calib_source = gr.Radio(
                label="Calibration images",
                choices=[("Dataset in this workspace", "dataset"), ("Upload images", "upload")],
                value=initial_calib_source,
            )
        dataset_dd = gr.Dropdown(
            label="Dataset",
            choices=initial_datasets,
            value=initial_datasets[0][1] if initial_datasets else None,
            visible=initial_calib_source == "dataset",
        )
        image_files = gr.File(
            label="Upload images",
            file_count="multiple",
            file_types=[".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"],
            type="filepath",
            visible=initial_calib_source == "upload",
        )
        conf_slider = gr.Slider(
            label="Confidence in .hef",
            minimum=0.05,
            maximum=0.95,
            step=0.05,
            value=0.25,
            visible=False,
        )
        iou_slider = gr.Slider(
            label="IoU in .hef",
            minimum=0.05,
            maximum=0.95,
            step=0.05,
            value=0.50,
            visible=False,
        )
        convert_btn = gr.Button("Convert to .hef", variant="primary")
        hef_file = gr.File(label="HEF download", interactive=False)
        message_md = gr.Markdown("")

        refresh_inputs = [weight_source, run_dd, weight_file, calib_source, dataset_dd, image_files]
        refresh_outputs = [weight_file, run_dd, info_md, image_files, dataset_dd, conf_slider, iou_slider]

        def _refresh(weight_source, run_id, weight_file, calib_source, dataset_id, image_files):
            return _view(weight_source, run_id, weight_file, calib_source, dataset_id, image_files)

        def _convert(
            weight_source,
            run_id,
            weight_file,
            chip,
            calib_source,
            dataset_id,
            image_files,
            conf,
            iou,
            progress=gr.Progress(),
        ):
            import queue
            import threading

            events: queue.Queue = queue.Queue()

            def on_stage(message: str) -> None:
                events.put(("stage", message))

            def work() -> None:
                try:
                    result = controller.export_hef(
                        weight_source,
                        run_id,
                        weight_file,
                        chip,
                        dataset_id,
                        conf,
                        iou,
                        calib_source=calib_source,
                        images=image_files,
                        on_stage=on_stage,
                    )
                    events.put(("done", result))
                except Exception as exc:
                    events.put(("error", exc))

            threading.Thread(target=work, daemon=True).start()
            while True:
                kind, payload = events.get()
                if kind == "stage":
                    progress(None, desc=payload)
                    yield gr.skip(), f"**Current step:** {payload}"
                elif kind == "done":
                    yield payload["file_path"], payload["message"]
                    return
                else:
                    yield None, f"Convert error: {payload}"
                    return

        for trigger in (weight_source, run_dd, weight_file, calib_source, dataset_dd, image_files):
            trigger.change(fn=_refresh, inputs=refresh_inputs, outputs=refresh_outputs)
        convert_btn.click(
            fn=_convert,
            inputs=[
                weight_source,
                run_dd,
                weight_file,
                chip_dd,
                calib_source,
                dataset_dd,
                image_files,
                conf_slider,
                iou_slider,
            ],
            outputs=[hef_file, message_md],
        )

    return {
        "container": container,
        "refresh_fn": _refresh,
        "refresh_inputs": refresh_inputs,
        "refresh_outputs": refresh_outputs,
    }
