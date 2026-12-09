"""Export regularly spaced frames from an open recording in the background."""

from contextlib import closing
from time import monotonic

from PySide6.QtCore import QThread, Signal

from recording import save_frame


class ExtractionWorker(QThread):
    progress = Signal(int, int)
    failed = Signal(str)

    def __init__(self, recording, interval, source_root, output_root, parent=None):
        super().__init__(parent)
        if interval < 1:
            raise ValueError("抽帧间隔必须至少为 1 帧")
        self.indices = range(0, len(recording), interval)
        self.total = len(self.indices)
        self.recording = recording.duplicate()
        self.folder = recording.folder
        self.source_root = source_root
        self.output_root = output_root
        self.written = 0
        self.existing = 0

    @property
    def processed(self):
        return self.written + self.existing

    def run(self):
        failure = None
        frame_index = None
        last_emit = monotonic()
        last_processed = 0
        try:
            with closing(self.recording) as recording:
                for index in self.indices:
                    if self.isInterruptionRequested():
                        break
                    frame_index = index
                    image = recording.read_frame(index)
                    _, created = save_frame(recording, index, image, self.source_root, self.output_root)
                    if created:
                        self.written += 1
                    else:
                        self.existing += 1

                    now = monotonic()
                    if now - last_emit >= 0.1:
                        last_emit = now
                        last_processed = self.processed
                        self.progress.emit(last_processed, self.total)
        except Exception as error:
            failure = str(error) or type(error).__name__
            if frame_index is not None:
                failure = f"第 {frame_index + 1} 帧 · {failure}"

        if self.processed != last_processed:
            self.progress.emit(self.processed, self.total)
        if failure is not None:
            self.failed.emit(failure)
