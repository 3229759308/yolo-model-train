"""Desktop player for CSV-indexed RAW recordings."""

import argparse
from bisect import bisect_right
from math import isclose
from pathlib import Path
import sys
from time import monotonic

import cv2
from PySide6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QProgressBar, QPushButton, QSlider, QSpinBox, QSplitter, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from detector import CLASS_NAMES, COLOR_NAMES
from extraction import ExtractionWorker
from inference import InferenceWorker
from recording import Recording, find_recordings, save_frame


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_VIDEOS = WORKSPACE / "data" / "video"
DEFAULT_OUTPUT = WORKSPACE / "data" / "picture"
DEFAULT_BATCH_OUTPUT = WORKSPACE / "data" / "autoextract picture"
DEFAULT_MODEL = WORKSPACE / "models" / "teacher" / "shenzhen-0526.onnx"
SPEEDS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)
EXTRACTION_INTERVALS = (5, 10, 15, 30, 60)
PANEL_COLORS = tuple(QColor(color) for color in ("#58a6ff", "#ff6478", "#f4f4f5", "#bd8bfa"))

STYLE = """
QMainWindow, QWidget { background: #202833; color: #e0e6ee; }
QToolBar { spacing: 7px; padding: 7px; border-bottom: 1px solid #3a4656; }
QToolButton { padding: 5px 8px; }
QPushButton, QComboBox, QSpinBox {
    background: #2b3747; border: 1px solid #435166; border-radius: 4px; padding: 5px 8px;
}
QPushButton:hover, QToolButton:hover { background: #3a4b62; }
QPushButton:disabled, QComboBox:disabled, QSpinBox:disabled { color: #8996a7; }
QTreeWidget, QComboBox QAbstractItemView { background: #18212c; border: 1px solid #394759; }
QTreeWidget::item { min-height: 26px; }
QTreeWidget::item:selected, QComboBox QAbstractItemView::item:selected { background: #344d6c; }
QSplitter::handle { background: #293544; }
QSlider::groove:horizontal { height: 4px; background: #394759; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #669bd7; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #d2e2f3; border: 1px solid #58769a; border-radius: 6px;
    width: 12px; margin: -5px 0;
}
QSlider::handle:horizontal:disabled { background: #637285; }
QProgressBar { background: #18212c; border: 1px solid #435166; border-radius: 4px; text-align: center; }
QProgressBar::chunk { background: #344d6c; border-radius: 3px; }
QLabel[muted="true"], QStatusBar { color: #b6c8da; }
QLabel[warning="true"] { color: #ffbc7f; }
QToolTip { background: #29384c; color: #e0e6ee; border: 1px solid #435166; }
"""


def display_time(seconds):
    milliseconds = round(seconds * 1000)
    minutes, remainder = divmod(milliseconds, 60_000)
    whole_seconds, fraction = divmod(remainder, 1000)
    return f"{minutes:02d}:{whole_seconds:02d}.{fraction:03d}"


def detail_label():
    label = QLabel()
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setProperty("muted", True)
    return label


class VideoCanvas(QWidget):
    zoom_changed = Signal(float)
    PAN_BUTTONS = Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton

    def __init__(self):
        super().__init__()
        self.frame = None
        self.preview_frame = None
        self.preview_gain = 1.0
        self.image = QImage()
        self.detections = ()
        self.zoom = 1.0
        self.view_center = QPointF(0.5, 0.5)
        self.drag_position = None
        self.setMinimumSize(360, 260)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)

    def set_frame(self, frame):
        if frame is None:
            self.view_center = QPointF(0.5, 0.5)
            self.stop_dragging()
            if self.zoom != 1.0:
                self.zoom = 1.0
                self.zoom_changed.emit(self.zoom)
        self.frame = frame
        self.refresh_preview()

    def set_exposure(self, stops):
        self.preview_gain = 2.0 ** stops
        self.refresh_preview()

    def refresh_preview(self):
        frame = self.frame
        if frame is None:
            self.image = QImage()
        else:
            if self.preview_gain != 1.0:
                frame = cv2.convertScaleAbs(frame, alpha=self.preview_gain)
            height, width = frame.shape[:2]
            self.image = QImage(frame.data, width, height, frame.strides[0], QImage.Format.Format_BGR888)
        # Keep the buffer referenced by QImage alive until the next preview replaces it.
        self.preview_frame = frame
        self.update()

    def set_detections(self, detections):
        self.detections = detections
        self.update()

    def image_rect(self):
        fit = min(self.width() / self.image.width(), self.height() / self.image.height())
        width = self.image.width() * fit * self.zoom
        height = self.image.height() * fit * self.zoom
        # Clamp the normalized center so enlarged axes stay filled and fitted axes stay centered.
        margin_x = min(0.5, self.width() / (2 * width))
        margin_y = min(0.5, self.height() / (2 * height))
        center_x = max(margin_x, min(1 - margin_x, self.view_center.x()))
        center_y = max(margin_y, min(1 - margin_y, self.view_center.y()))
        return QRectF(self.width() / 2 - center_x * width,
                      self.height() / 2 - center_y * height, width, height)

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if self.image.isNull() or not delta:
            event.ignore()
            return
        event.accept()
        zoom = max(1.0, min(10.0, self.zoom * 1.2 ** (delta / 120)))
        if isclose(zoom, 1.0):
            zoom = 1.0
        if zoom == self.zoom:
            return

        target = self.image_rect()
        position = event.position()
        anchor = QPointF(max(target.left(), min(position.x(), target.right())),
                         max(target.top(), min(position.y(), target.bottom())))
        offset = (QRectF(self.rect()).center() - anchor) / (zoom / self.zoom)
        # Keep the source point under the cursor at the same screen position where the edges allow it.
        self.view_center = QPointF((anchor.x() + offset.x() - target.left()) / target.width(),
                                   (anchor.y() + offset.y() - target.top()) / target.height())
        self.zoom = zoom
        if zoom == 1.0:
            self.stop_dragging()
        self.zoom_changed.emit(zoom)
        self.update()

    def mousePressEvent(self, event):
        if event.button() & self.PAN_BUTTONS and not self.image.isNull() and self.zoom > 1.0:
            self.drag_position = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.drag_position is None or not event.buttons() & self.PAN_BUTTONS:
            self.stop_dragging()
            super().mouseMoveEvent(event)
            return

        position = event.position()
        delta = position - self.drag_position
        self.drag_position = position
        target = self.image_rect()
        # Start from the clamped rectangle so reversing at an edge moves the image right away.
        center = QRectF(self.rect()).center() - target.topLeft() - delta
        self.view_center = QPointF(center.x() / target.width(), center.y() / target.height())
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event):
        if self.drag_position is not None and not event.buttons() & self.PAN_BUTTONS:
            self.stop_dragging()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def event(self, event):
        if event.type() == QEvent.Type.UngrabMouse:
            self.stop_dragging()
        return super().event(event)

    def stop_dragging(self):
        if self.drag_position is not None:
            self.drag_position = None
            self.unsetCursor()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#11151c"))
        if self.image.isNull():
            painter.setPen(QColor("#9aa8b8"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "打开录像目录，选择一段录像")
            return

        target = self.image_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(target, self.image)
        self.draw_detections(painter, target)

    def draw_detections(self, painter, target):
        if not self.detections:
            return
        visible = target.intersected(QRectF(self.rect()))
        painter.setClipRect(visible)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale_x = target.width() / self.image.width()
        scale_y = target.height() / self.image.height()
        metrics = painter.fontMetrics()
        for detection in self.detections:
            polygon = QPolygonF([
                QPointF(target.x() + x * scale_x, target.y() + y * scale_y)
                for x, y in detection.points
            ])
            bounds = polygon.boundingRect()
            if not bounds.intersects(visible):
                continue
            color = PANEL_COLORS[detection.color_id]
            painter.setPen(QPen(color, 2))
            painter.drawPolygon(polygon)

            name = f"{COLOR_NAMES[detection.color_id]} {CLASS_NAMES[detection.class_id]}"
            caption = f"{name}  {detection.confidence:.0%}"
            width, height = metrics.horizontalAdvance(caption) + 10, metrics.height() + 4
            x = max(visible.left(), min(bounds.left(), visible.right() - width))
            y = max(visible.top(), min(bounds.top() - height, visible.bottom() - height))
            painter.fillRect(QRectF(x, y, width, height), QColor("#18212c"))
            painter.drawText(QPointF(x + 5, y + 2 + metrics.ascent()), caption)


class PlayerWindow(QMainWindow):
    def __init__(self, source, output, model=DEFAULT_MODEL):
        super().__init__()
        self.setWindowTitle("录像播放器")
        self.resize(1320, 820)
        self.source = Path(source).expanduser().resolve()
        self.source_root = self.source
        self.output_root = Path(output).expanduser().resolve()
        self.batch_output_root = DEFAULT_BATCH_OUTPUT
        self.model_path = Path(model).expanduser().resolve()
        self.detector = None
        self.inference_worker = None
        self.inference_results = {}
        self.clip_results = None
        self.job_results = None
        self.inference_error = False
        self.stop_requested = False
        self.extraction_worker = None
        self.extraction_error = None
        self.extraction_stopping = False
        self.close_after_jobs = False
        self.recording = None
        self.recording_items = []
        self.frame_index = None
        self.playback_start = 0.0
        self.playback_position = 0.0
        self.playback_speed = 1.0
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.advance_playback)

        toolbar = self.addToolBar("录像操作")
        toolbar.setMovable(False)
        open_action = toolbar.addAction("打开录像目录", self.choose_source)
        open_action.setShortcut(QKeySequence.StandardKey.Open)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.tree.currentItemChanged.connect(self.select_recording)
        self.library_count = detail_label()
        library = QWidget()
        library_layout = QVBoxLayout(library)
        library_layout.addWidget(QLabel("录像目录"))
        library_layout.addWidget(self.tree)
        library_layout.addWidget(self.library_count)

        self.canvas = VideoCanvas()
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setAccessibleName("播放进度")
        self.timeline.sliderPressed.connect(self.pause)
        self.timeline.valueChanged.connect(self.seek_frame)
        self.previous_button = QPushButton("上一帧 [A]")
        self.previous_button.clicked.connect(lambda: self.step(-1))
        self.play_button = QPushButton("播放 [空格]")
        self.play_button.clicked.connect(self.toggle_playback)
        self.next_button = QPushButton("下一帧 [D]")
        self.next_button.clicked.connect(lambda: self.step(1))
        self.speed = QComboBox()
        self.speed.setAccessibleName("播放倍速")
        for speed in SPEEDS:
            self.speed.addItem(f"{speed:g}×", speed)
        self.speed.setCurrentIndex(SPEEDS.index(1.0))
        self.speed.currentIndexChanged.connect(self.change_speed)
        self.time_label = QLabel()
        zoom_label = QLabel("100%")
        zoom_label.setAccessibleName("画面缩放")
        zoom_label.setToolTip("在画面上滚动鼠标滚轮缩放")
        zoom_label.setMinimumWidth(zoom_label.fontMetrics().horizontalAdvance("1000%"))
        zoom_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.canvas.zoom_changed.connect(lambda scale: zoom_label.setText(f"{scale:.0%}"))

        controls = QHBoxLayout()
        for widget in (self.previous_button, self.play_button, self.next_button, self.speed):
            controls.addWidget(widget)
        controls.addStretch()
        controls.addWidget(self.time_label)
        controls.addWidget(zoom_label)

        self.exposure_slider = QSlider(Qt.Orientation.Horizontal)
        self.exposure_slider.setAccessibleName("离线曝光")
        self.exposure_slider.setToolTip("调整预览亮度，0.0 EV 为原画面")
        self.exposure_slider.setRange(0, 50)
        self.exposure_slider.setPageStep(10)
        self.exposure_slider.setValue(0)
        self.exposure_slider.valueChanged.connect(self.change_exposure)
        self.exposure_value = QLabel("0.0 EV")
        self.exposure_value.setMinimumWidth(self.exposure_value.fontMetrics().horizontalAdvance("5.0 EV"))
        self.exposure_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        exposure_row = QHBoxLayout()
        exposure_row.addWidget(QLabel("离线曝光"))
        exposure_row.addWidget(self.exposure_slider, 1)
        exposure_row.addWidget(self.exposure_value)

        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 8)
        center_layout.addWidget(self.canvas, 1)
        center_layout.addWidget(self.timeline)
        center_layout.addLayout(controls)
        center_layout.addLayout(exposure_row)

        self.clip_name = detail_label()
        self.clip_info = detail_label()
        self.clip_warning = detail_label()
        self.clip_warning.setProperty("warning", True)
        self.frame_number = QSpinBox()
        self.frame_number.setAccessibleName("帧序号")
        self.frame_number.setKeyboardTracking(False)
        self.frame_number.valueChanged.connect(lambda value: self.seek_frame(value - 1))
        frame_row = QHBoxLayout()
        frame_row.addWidget(QLabel("帧序号"))
        frame_row.addWidget(self.frame_number, 1)

        model_label = detail_label()
        model_label.setText(self.model_path.name)
        model_label.setToolTip(str(self.model_path))
        self.inference_button = QPushButton("识别整段录像 [F]")
        self.inference_button.clicked.connect(self.toggle_inference)
        self.inference_progress = QProgressBar()
        self.inference_progress.setFormat("%v / %m 帧")
        self.inference_status = detail_label()
        self.detection_status = detail_label()
        self.show_overlay = QCheckBox("显示识别结果 [E]")
        self.show_overlay.setChecked(True)
        self.show_overlay.toggled.connect(self.refresh_detections)

        self.extraction_interval = QComboBox()
        self.extraction_interval.setAccessibleName("批量抽帧间隔")
        for interval in EXTRACTION_INTERVALS:
            self.extraction_interval.addItem(f"每 {interval} 帧抽一张", interval)
        self.extraction_interval.addItem("自定义间隔…")
        self.extraction_interval.setCurrentIndex(self.extraction_interval.findData(10))
        self.custom_interval = QSpinBox()
        self.custom_interval.setAccessibleName("自定义抽帧间隔")
        self.custom_interval.setRange(1, 2_147_483_647)
        self.custom_interval.setValue(10)
        self.custom_interval.setSuffix(" 帧")
        self.custom_interval.hide()
        self.extraction_interval.currentIndexChanged.connect(
            lambda: self.custom_interval.setVisible(self.extraction_interval.currentData() is None)
        )
        self.batch_output_label = detail_label()
        self.batch_output_label.setText(str(self.batch_output_root))
        self.batch_output_button = QPushButton("更换批量输出目录…")
        self.batch_output_button.clicked.connect(lambda: self.choose_output(batch=True))
        self.extraction_button = QPushButton("开始批量抽帧 [K]")
        self.extraction_button.clicked.connect(self.toggle_extraction)
        self.extraction_progress = QProgressBar()
        self.extraction_progress.setFormat("%v / %m 张")
        self.extraction_progress.hide()
        self.extraction_status = detail_label()
        self.extraction_status.hide()

        self.output_label = detail_label()
        self.output_label.setText(str(self.output_root))
        output_button = QPushButton("更换抽帧目录…")
        output_button.clicked.connect(self.choose_output)
        self.export_button = QPushButton("保存当前帧 [J]")
        self.export_button.clicked.connect(self.export_current_frame)
        details = QWidget()
        details_layout = QVBoxLayout(details)
        details_layout.addWidget(QLabel("当前录像"))
        details_layout.addWidget(self.clip_name)
        details_layout.addWidget(self.clip_info)
        details_layout.addWidget(self.clip_warning)
        details_layout.addLayout(frame_row)
        details_layout.addSpacing(12)
        details_layout.addWidget(QLabel("录像识别"))
        details_layout.addWidget(model_label)
        details_layout.addWidget(self.inference_button)
        details_layout.addWidget(self.inference_status)
        details_layout.addWidget(self.inference_progress)
        details_layout.addWidget(self.show_overlay)
        details_layout.addWidget(self.detection_status)
        details_layout.addSpacing(12)
        details_layout.addWidget(QLabel("批量抽帧"))
        details_layout.addWidget(self.extraction_interval)
        details_layout.addWidget(self.custom_interval)
        details_layout.addWidget(self.batch_output_label)
        details_layout.addWidget(self.batch_output_button)
        details_layout.addWidget(self.extraction_button)
        details_layout.addWidget(self.extraction_progress)
        details_layout.addWidget(self.extraction_status)
        details_layout.addStretch()
        details_layout.addWidget(QLabel("单帧保存目录"))
        details_layout.addWidget(self.output_label)
        details_layout.addWidget(output_button)
        details_layout.addWidget(self.export_button)
        details.setMinimumWidth(200)

        panes = QSplitter(Qt.Orientation.Horizontal)
        panes.setChildrenCollapsible(False)
        for pane in (library, center, details):
            panes.addWidget(pane)
        panes.setSizes([270, 800, 230])
        panes.setStretchFactor(1, 1)
        self.setCentralWidget(panes)

        QShortcut(QKeySequence("Space"), self, self.toggle_playback, autoRepeat=False)
        QShortcut(QKeySequence("A"), self, lambda: self.step(-1))
        QShortcut(QKeySequence("D"), self, lambda: self.step(1))
        QShortcut(QKeySequence("J"), self, self.export_current_frame, autoRepeat=False)
        recording_shortcuts = {
            "E": self.show_overlay.click,
            "F": self.inference_button.click,
            "K": self.extraction_button.click,
            "W": lambda: self.navigate_recording(-1),
            "S": lambda: self.navigate_recording(1),
            "Shift+W": lambda: self.navigate_recording(-1, by_folder=True),
            "Shift+S": lambda: self.navigate_recording(1, by_folder=True),
        }
        self.recording_shortcut_keys = set(recording_shortcuts)
        for key, callback in recording_shortcuts.items():
            QShortcut(QKeySequence(key), self, callback, autoRepeat=False)
        for field in (self.frame_number, self.custom_interval):
            field.installEventFilter(self)
            field.lineEdit().installEventFilter(self)
        self.open_source(self.source)

    def eventFilter(self, watched, event):
        # Let the window handle these shortcuts even while editing a numeric field.
        if event.type() == QEvent.Type.ShortcutOverride:
            key = QKeySequence(event.keyCombination()).toString(QKeySequence.SequenceFormat.PortableText)
            if key in self.recording_shortcut_keys:
                event.ignore()
                return True
        return super().eventFilter(watched, event)

    def choose_source(self):
        self.pause()
        start = self.source if self.source.is_dir() else self.source.parent
        folder = QFileDialog.getExistingDirectory(self, "打开录像目录", str(start))
        if folder:
            self.open_source(Path(folder))

    def choose_output(self, *, batch=False):
        self.pause()
        root = self.batch_output_root if batch else self.output_root
        start = root if root.is_dir() else root.parent
        title = "选择批量输出目录" if batch else "选择抽帧目录"
        folder = QFileDialog.getExistingDirectory(self, title, str(start))
        if folder:
            path = Path(folder).resolve()
            if batch:
                self.batch_output_root = path
                self.batch_output_label.setText(str(path))
            else:
                self.output_root = path
                self.output_label.setText(str(path))

    def open_source(self, source):
        source = source.expanduser().resolve()
        try:
            folders = find_recordings(source)
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"无法打开录像目录 · {error}")
            if self.recording is None:
                self.clear_recording()
            return

        self.source = source
        selected_dir = source.parent if source.is_file() else source
        if selected_dir.is_relative_to(DEFAULT_VIDEOS):
            self.source_root = DEFAULT_VIDEOS
        elif selected_dir in folders:
            self.source_root = selected_dir.parent
        else:
            self.source_root = selected_dir

        self.clear_recording()
        self.recording_items.clear()
        with QSignalBlocker(self.tree):
            self.tree.clear()
            nodes = {(): self.tree.invisibleRootItem()}
            for folder in folders:
                parts = folder.relative_to(self.source_root).parts
                for depth, part in enumerate(parts, 1):
                    key = parts[:depth]
                    if key not in nodes:
                        nodes[key] = QTreeWidgetItem(nodes[key[:-1]], [part])
                item = nodes[parts]
                item.setData(0, Qt.ItemDataRole.UserRole, str(folder))
                item.setToolTip(0, str(folder))
                self.recording_items.append(item)
            self.tree.expandAll()
        self.library_count.setText(f"{len(folders)} 段录像")
        if not self.recording_items:
            self.statusBar().showMessage(f"未找到配对的 record.csv 和 record.raw · {source}")
            return
        self.tree.setCurrentItem(self.recording_items[0])

    def navigate_recording(self, delta, *, by_folder=False):
        items = self.recording_items
        current = self.tree.currentItem()
        if current not in items:
            if self.recording is None:
                return
            active_path = str(self.recording.folder)
            current = next(item for item in items if item.data(0, Qt.ItemDataRole.UserRole) == active_path)

        if by_folder:
            first_in_folder = {}
            for item in items:
                first_in_folder.setdefault(item.parent(), item)
            current = first_in_folder[current.parent()]
            items = list(first_in_folder.values())

        index = items.index(current) + delta
        if 0 <= index < len(items):
            item = items[index]
            self.tree.setCurrentItem(item)
            self.tree.scrollToItem(item)

    def clear_recording(self):
        self.pause()
        if self.recording is not None:
            self.recording.close()
        self.recording = None
        self.clip_results = None
        self.frame_index = None
        self.canvas.set_frame(None)
        self.clip_name.clear()
        self.clip_info.clear()
        self.clip_warning.hide()
        with QSignalBlocker(self.timeline), QSignalBlocker(self.frame_number):
            self.timeline.setRange(0, 0)
            self.frame_number.setRange(0, 0)
        self.update_controls()
        self.refresh_inference_controls()
        self.refresh_extraction_controls()
        self.refresh_detections()

    def select_recording(self, current, _previous):
        path = current.data(0, Qt.ItemDataRole.UserRole) if current is not None else None
        if not path:
            return
        self.clear_recording()
        try:
            self.recording = Recording(Path(path))
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"无法读取录像 · {error}")
            return

        recording = self.recording
        self.clip_results = self.inference_results.setdefault(recording.signature, [])
        with QSignalBlocker(self.timeline), QSignalBlocker(self.frame_number):
            self.timeline.setRange(0, len(recording) - 1)
            self.frame_number.setRange(1, len(recording))
        self.clip_name.setText(str(recording.folder.relative_to(self.source_root)))
        if recording.skipped_frames:
            self.clip_warning.setText(f"RAW 尾部缺失 · 跳过 {recording.skipped_frames} 帧")
            self.clip_warning.show()
        if self.show_frame(0):
            self.statusBar().showMessage(str(recording.folder))
            self.refresh_inference_controls()
            self.refresh_extraction_controls()
        else:
            self.clear_recording()

    def update_controls(self):
        recording = self.recording
        index = self.frame_index
        available = index is not None
        can_play = available and len(recording) > 1
        self.play_button.setEnabled(can_play)
        self.previous_button.setEnabled(available and index > 0)
        self.next_button.setEnabled(can_play and index < len(recording) - 1)
        self.timeline.setEnabled(can_play)
        self.frame_number.setEnabled(can_play)
        self.export_button.setEnabled(available)
        self.exposure_slider.setEnabled(available)
        if available:
            self.time_label.setText(f"{display_time(recording.times[index])} / {display_time(recording.times[-1])}")
        else:
            self.time_label.setText("00:00.000 / 00:00.000")

    def show_frame(self, index):
        if index == self.frame_index:
            return True
        try:
            image = self.recording.read_frame(index)
        except (OSError, ValueError) as error:
            self.pause()
            self.statusBar().showMessage(f"无法读取第 {index + 1} 帧 · {error}")
            if self.frame_index is not None:
                self.sync_frame_controls()
            return False

        self.frame_index = index
        self.canvas.set_frame(image)
        self.refresh_detections()
        self.sync_frame_controls()
        height, width = image.shape[:2]
        fps = self.recording.fps
        frame_rate = f" · {fps:.2f} fps" if fps else ""
        self.clip_info.setText(f"{len(self.recording):,} 帧 · {width} × {height}{frame_rate}")
        self.update_controls()
        return True

    def sync_frame_controls(self):
        with QSignalBlocker(self.timeline), QSignalBlocker(self.frame_number):
            self.timeline.setValue(self.frame_index)
            self.frame_number.setValue(self.frame_index + 1)

    def seek_frame(self, index):
        self.pause()
        if self.recording is not None and 0 <= index < len(self.recording):
            self.show_frame(index)

    def step(self, delta):
        if self.frame_index is not None:
            self.seek_frame(self.frame_index + delta)

    def pause(self):
        self.timer.stop()
        self.play_button.setText("播放 [空格]")

    def toggle_playback(self):
        if self.timer.isActive():
            self.pause()
            return
        if self.frame_index is None or len(self.recording) < 2:
            return
        if self.frame_index == len(self.recording) - 1 and not self.show_frame(0):
            return
        self.playback_position = self.recording.times[self.frame_index]
        self.playback_start = monotonic()
        self.play_button.setText("暂停 [空格]")
        self.timer.start()

    def change_speed(self):
        if self.timer.isActive():
            now = monotonic()
            self.playback_position += (now - self.playback_start) * self.playback_speed
            self.playback_start = now
        self.playback_speed = self.speed.currentData()

    def change_exposure(self, value):
        stops = value / 10
        self.exposure_value.setText(f"{stops:.1f} EV")
        self.canvas.set_exposure(stops)

    def advance_playback(self):
        elapsed = self.playback_position + (monotonic() - self.playback_start) * self.playback_speed
        index = bisect_right(self.recording.times, elapsed) - 1
        if self.show_frame(index) and index == len(self.recording) - 1:
            self.pause()

    def refresh_detections(self):
        index = self.frame_index
        if index is None:
            self.detection_status.clear()
            self.canvas.set_detections(())
            return
        if index >= len(self.clip_results):
            self.detection_status.setText("当前帧待识别")
            self.canvas.set_detections(())
            return
        detections = self.clip_results[index]
        self.detection_status.setText(f"当前帧识别到 {len(detections)} 个目标")
        self.canvas.set_detections(detections if self.show_overlay.isChecked() else ())

    def refresh_inference_controls(self):
        worker = self.inference_worker
        backend = f" · {self.detector.backend}" if self.detector is not None else ""
        if worker is not None:
            total, processed = worker.total, len(self.job_results)
            if self.stop_requested:
                status = "正在停止…"
            elif self.detector is None:
                status = "正在加载模型…"
            else:
                status = f"识别中{backend}"
            if self.job_results is not self.clip_results:
                status = f"{status} · {worker.folder.name}"
            button = "停止识别"
            enabled = not self.stop_requested
        else:
            total = len(self.recording) if self.recording is not None else 0
            processed = len(self.clip_results) if self.clip_results is not None else 0
            if total and processed == total:
                button, status = "重新识别整段", f"整段识别完成{backend}"
            elif processed:
                button, status = "继续识别", f"已识别 {processed:,} 帧{backend}"
            else:
                button, status = "识别整段录像", "尚未识别"
            enabled = self.frame_index is not None

        self.inference_button.setText(f"{button} [F]")
        self.inference_button.setEnabled(enabled and not self.close_after_jobs)
        self.inference_status.setText(status)
        self.inference_progress.setVisible(worker is not None or processed > 0)
        self.inference_progress.setRange(0, total)
        self.inference_progress.setValue(processed)

    def toggle_inference(self):
        if self.close_after_jobs:
            return
        if self.inference_worker is not None:
            self.stop_inference()
            return
        if self.frame_index is None:
            return
        total = len(self.recording)
        restart = len(self.clip_results) == total
        start = 0 if restart else len(self.clip_results)
        try:
            worker = InferenceWorker(self.recording, self.model_path, start, self.detector, self)
        except OSError as error:
            self.statusBar().showMessage(f"无法开始识别 · {error}")
            return
        if restart:
            self.clip_results.clear()
            self.refresh_detections()

        self.job_results = self.clip_results
        self.inference_error = False
        self.stop_requested = False
        worker.detector_ready.connect(self.on_detector_ready)
        worker.batch_ready.connect(self.on_inference_batch)
        worker.failed.connect(self.on_inference_error)
        worker.finished.connect(self.on_inference_finished)
        self.inference_worker = worker
        self.refresh_inference_controls()
        worker.start()

    def stop_inference(self):
        self.stop_requested = True
        self.inference_worker.requestInterruption()
        self.refresh_inference_controls()

    def on_detector_ready(self, detector):
        self.detector = detector
        self.refresh_inference_controls()

    def on_inference_batch(self, batch):
        first = len(self.job_results)
        self.job_results.extend(batch)
        self.refresh_inference_controls()
        if (self.job_results is self.clip_results and self.frame_index is not None
                and first <= self.frame_index < len(self.job_results)):
            self.refresh_detections()

    def on_inference_error(self, reason):
        self.inference_error = True
        self.statusBar().showMessage(f"识别失败 · {reason}")

    def on_inference_finished(self):
        worker = self.inference_worker
        processed = len(self.job_results)
        if not self.inference_error:
            status = "识别完成" if processed == worker.total else "已停止识别"
            self.statusBar().showMessage(f"{status} · {worker.folder.name} · {processed:,} / {worker.total:,} 帧")
        self.inference_worker = None
        self.job_results = None
        worker.deleteLater()
        self.refresh_inference_controls()
        self.finish_pending_close()

    def refresh_extraction_controls(self):
        running = self.extraction_worker is not None
        idle = not running and not self.close_after_jobs
        for widget in (self.extraction_interval, self.custom_interval, self.batch_output_button):
            widget.setEnabled(idle)
        self.extraction_button.setText("停止抽帧 [K]" if running else "开始批量抽帧 [K]")
        enabled = not self.extraction_stopping if running else self.frame_index is not None
        self.extraction_button.setEnabled(enabled and not self.close_after_jobs)

    def toggle_extraction(self):
        if self.close_after_jobs:
            return
        if self.extraction_worker is not None:
            self.stop_extraction()
            return
        if self.frame_index is None:
            return

        interval = self.extraction_interval.currentData()
        if interval is None:
            self.custom_interval.interpretText()
            interval = self.custom_interval.value()
        try:
            worker = ExtractionWorker(self.recording, interval, self.source_root,
                                      self.batch_output_root, self)
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"无法开始抽帧 · {error}")
            return

        self.extraction_worker = worker
        self.extraction_error = None
        self.extraction_stopping = False
        worker.progress.connect(self.extraction_progress.setValue)
        worker.failed.connect(self.on_extraction_error)
        worker.finished.connect(self.on_extraction_finished)
        self.extraction_status.setText(f"抽帧中 · {worker.folder.name}")
        self.extraction_status.show()
        self.extraction_progress.setRange(0, worker.total)
        self.extraction_progress.setValue(0)
        self.extraction_progress.show()
        self.refresh_extraction_controls()
        worker.start()

    def stop_extraction(self):
        worker = self.extraction_worker
        self.extraction_stopping = True
        worker.requestInterruption()
        self.extraction_status.setText(f"正在停止抽帧… · {worker.folder.name}")
        self.refresh_extraction_controls()

    def on_extraction_error(self, reason):
        self.extraction_error = reason

    def on_extraction_finished(self):
        worker = self.extraction_worker
        if self.extraction_error is not None:
            status = "抽帧失败"
        else:
            status = "抽帧完成" if worker.written == worker.total else "已停止抽帧"
        counts = f"已保存 {worker.written:,} 张"
        self.extraction_status.setText(f"{status} · {worker.folder.name}\n{counts}")
        self.extraction_progress.setValue(worker.written)
        detail = self.extraction_error or worker.output_root
        self.statusBar().showMessage(f"{status} · {counts} · {detail}")
        self.extraction_worker = None
        worker.deleteLater()
        self.refresh_extraction_controls()
        self.finish_pending_close()

    def export_current_frame(self):
        if self.frame_index is None:
            return
        self.pause()
        try:
            path, created = save_frame(self.recording, self.frame_index, self.canvas.frame,
                                       self.source_root, self.output_root)
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"抽帧失败 · {error}")
            return
        result = "已保存" if created else "已存在"
        self.statusBar().showMessage(f"{result} · {path}")

    def finish_pending_close(self):
        if self.close_after_jobs and self.inference_worker is None and self.extraction_worker is None:
            self.close()

    def closeEvent(self, event):
        if self.inference_worker is not None or self.extraction_worker is not None:
            self.close_after_jobs = True
            self.pause()
            if self.inference_worker is not None:
                self.stop_inference()
            if self.extraction_worker is not None:
                self.stop_extraction()
            event.ignore()
            return
        self.clear_recording()
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(prog="video-player", description="播放由 record.csv 和 record.raw 组成的录像。")
    parser.add_argument("--videos", type=Path, default=DEFAULT_VIDEOS, help="录像根目录、单段录像目录或录像文件")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="抽帧输出根目录")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="兼容 Shenzhen 0526 输出格式的 ONNX 模型")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = PlayerWindow(args.videos, args.output, args.model)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
