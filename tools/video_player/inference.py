"""Run panel recognition on the complete frames of an open recording."""

from contextlib import closing
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QThread, Signal

from detector import PanelDetector


class InferenceWorker(QThread):
    detector_ready = Signal(object)
    batch_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, recording, model_path, start, detector=None, parent=None):
        super().__init__(parent)
        self.recording = recording.duplicate()
        self.folder = recording.folder
        self.model_path = Path(model_path)
        self.start_index = start
        self.total = len(recording)
        self.detector = detector

    def run(self):
        batch = []
        frame_index = None
        failure = None
        try:
            with closing(self.recording) as recording:
                if self.isInterruptionRequested():
                    return
                detector = self.detector if self.detector is not None else PanelDetector(self.model_path)
                self.detector_ready.emit(detector)
                last_emit = monotonic()
                for index in range(self.start_index, self.total):
                    if self.isInterruptionRequested():
                        break
                    frame_index = index
                    image = recording.read_frame(index)
                    batch.append(detector.predict(image))
                    now = monotonic()
                    if len(batch) >= 8 or now - last_emit >= 0.1:
                        self.batch_ready.emit(tuple(batch))
                        batch.clear()
                        last_emit = now
        except Exception as error:
            failure = str(error) or type(error).__name__
            if frame_index is not None:
                failure = f"第 {frame_index + 1} 帧 · {failure}"
        finally:
            if batch:
                self.batch_ready.emit(tuple(batch))
            if failure is not None:
                self.failed.emit(failure)
