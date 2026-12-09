"""Shenzhen 0526 panel recognition for recorded video frames."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


COLOR_NAMES = ("蓝", "红", "暗", "混色")
CLASS_NAMES = (
    "哨兵", "英雄", "工程", "3 号步兵", "4 号步兵", "5 号步兵", "前哨站",
    "基地小装甲", "基地大装甲", "未知",
)
_INPUT_SIZE = 640
_CANDIDATE_CONFIDENCE = 0.5
_SCORE_THRESHOLD = 0.7
_NMS_IOU = 0.3
_COLOR_PRIORITY = (1, 0, 2, 3)
_CLASS_PRIORITY = (1, 2, 3, 4, 5, 0, 6, 7, 8)
_CPU = "CPUExecutionProvider"
_CUDA = "CUDAExecutionProvider"


@dataclass(frozen=True, slots=True)
class Detection:
    points: tuple[tuple[float, float], ...]
    color_id: int
    class_id: int
    confidence: float


def _prepare(frame: np.ndarray, dtype: type) -> tuple[np.ndarray, float]:
    height, width = frame.shape[:2]
    scale = float(np.float32(_INPUT_SIZE / max(height, width)))
    resized_width = max(1, int(width * scale))
    resized_height = max(1, int(height * scale))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    blob = np.zeros((1, 3, _INPUT_SIZE, _INPUT_SIZE), dtype=dtype)
    # The reference places the resized image in the top left and fills the rest with black.
    blob[0, :, :resized_height, :resized_width] = rgb.transpose(2, 0, 1).astype(np.float32) / 255
    return blob, scale


def _decode(output: np.ndarray, scale: float) -> tuple[Detection, ...]:
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 22:
        raise ValueError(f"模型输出应为 1 × N × 22，实际为 {output.shape}")

    rows = output[0]
    confidence = 1.0 / (1.0 + np.exp(-np.clip(rows[:, 8], -80, 80)))
    valid = (confidence > _CANDIDATE_CONFIDENCE) & np.isfinite(rows).all(axis=1)
    rows, confidence = rows[valid], confidence[valid]
    points = rows[:, :8].reshape(-1, 4, 2)
    minimum = points.min(axis=1)
    sizes = points.max(axis=1) - minimum
    boxes = np.column_stack((minimum, sizes))
    valid = np.isfinite(boxes).all(axis=1) & (sizes > 0).all(axis=1)
    rows, confidence, points, boxes = rows[valid], confidence[valid], points[valid], boxes[valid]
    kept = cv2.dnn.NMSBoxes(boxes.tolist(), confidence.tolist(), _SCORE_THRESHOLD, _NMS_IOU)

    detections = []
    for index in np.asarray(kept).ravel():
        row = rows[index]
        colors, classes = row[9:13], row[13:22]
        color_id = _COLOR_PRIORITY[colors[list(_COLOR_PRIORITY)].argmax()]
        class_id = _CLASS_PRIORITY[classes[list(_CLASS_PRIORITY)].argmax()]
        # The reference adapter compares the class logits with an implicit unknown score of zero.
        if classes[class_id] <= 0:
            class_id = len(CLASS_NAMES) - 1
        corners = tuple((float(x) / scale, float(y) / scale) for x, y in points[index])
        detections.append(Detection(corners, color_id, class_id, float(confidence[index])))
    return tuple(detections)


class PanelDetector:
    def __init__(self, model_path: Path):
        path = model_path.expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"模型路径不是文件：{path}")
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("录像识别需要 ONNX Runtime，请在当前 Python 环境安装 onnxruntime") from error

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")

        providers = [_CPU]
        if _CUDA in ort.get_available_providers():
            preload = getattr(ort, "preload_dlls", None)
            if callable(preload):
                try:
                    preload()
                except Exception:
                    # ORT may still find CUDA libraries through the system loader.
                    pass
            providers.insert(0, _CUDA)
        try:
            self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        except Exception:
            if providers[0] != _CUDA:
                raise
            self.session = ort.InferenceSession(str(path), sess_options=options, providers=[_CPU])

        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        dtypes = {"tensor(float16)": np.float16, "tensor(float)": np.float32}
        if len(inputs) != 1 or tuple(inputs[0].shape) != (1, 3, _INPUT_SIZE, _INPUT_SIZE):
            raise ValueError(f"模型必须有一个 1 × 3 × 640 × 640 输入，实际为 {[item.shape for item in inputs]}")
        if inputs[0].type not in dtypes:
            raise ValueError(f"模型输入须为 float16 或 float32，实际为 {inputs[0].type}")
        if len(outputs) != 1 or len(outputs[0].shape) != 3 or (
            outputs[0].shape[0] != 1 or outputs[0].shape[2] != 22 or outputs[0].type not in dtypes
        ):
            raise ValueError(f"模型必须有一个 1 × N × 22 浮点输出，实际为 {[item.shape for item in outputs]}")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        self.input_dtype = dtypes[inputs[0].type]

    @property
    def backend(self) -> str:
        return "CUDA" if _CUDA in self.session.get_providers() else "CPU"

    def predict(self, frame: np.ndarray) -> tuple[Detection, ...]:
        blob, scale = _prepare(frame, self.input_dtype)
        output = self.session.run([self.output_name], {self.input_name: blob})[0]
        return _decode(output.astype(np.float32, copy=False), scale)
