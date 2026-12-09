"""Index, decode, and extract individual frames from paired RAW/CSV recordings."""

import csv
from copy import copy
from dataclasses import dataclass
import os
from pathlib import Path
import stat
from statistics import median
import tempfile

import cv2
import numpy as np


METADATA_FIELDS = (
    "raw_offset_bytes",
    "raw_size_bytes",
    "width",
    "height",
    "opencv_cvt_color_code",
    "exposure_timestamp_ns",
)
COLOR_CODES = {
    cv2.COLOR_BayerBG2BGR, cv2.COLOR_BayerGB2BGR, cv2.COLOR_BayerRG2BGR,
    cv2.COLOR_BayerGR2BGR, cv2.COLOR_BayerBG2BGR_VNG, cv2.COLOR_BayerGB2BGR_VNG,
    cv2.COLOR_BayerRG2BGR_VNG, cv2.COLOR_BayerGR2BGR_VNG, cv2.COLOR_BayerBG2BGR_EA,
    cv2.COLOR_BayerGB2BGR_EA, cv2.COLOR_BayerRG2BGR_EA, cv2.COLOR_BayerGR2BGR_EA,
}


@dataclass(frozen=True, slots=True)
class FrameMetadata:
    offset: int
    size: int
    width: int
    height: int
    color_code: int
    timestamp_ns: int


def recording_folder(path: Path) -> Path:
    path = path.expanduser().resolve()
    return path.parent if path.is_file() and path.name in {"record.csv", "record.raw"} else path


def find_recordings(root: Path) -> list[Path]:
    root = recording_folder(root)
    if not root.is_dir():
        raise ValueError(f"录像目录不存在：{root}")
    records = (
        metadata.parent
        for metadata in root.rglob("record.csv")
        if metadata.is_file() and metadata.with_suffix(".raw").is_file()
    )
    return sorted(records)


class Recording:
    def __init__(self, folder: Path):
        self.folder = recording_folder(folder)
        self._raw = (self.folder / "record.raw").open("rb")
        try:
            raw_stat = os.fstat(self._raw.fileno())
            csv_stat = (self.folder / "record.csv").stat()
            self.frames, self.skipped_frames = self._read_metadata(raw_stat.st_size)
        except Exception:
            self._raw.close()
            raise
        self.signature = (self.folder, *(
            (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            for info in (raw_stat, csv_stat)
        ))

        first_timestamp = self.frames[0].timestamp_ns
        self.times = tuple((frame.timestamp_ns - first_timestamp) / 1e9 for frame in self.frames)
        intervals = [
            current.timestamp_ns - previous.timestamp_ns
            for previous, current in zip(self.frames, self.frames[1:])
        ]
        self.fps = 1e9 / median(intervals) if intervals else 0.0

    def _read_metadata(self, raw_size: int) -> tuple[tuple[FrameMetadata, ...], int]:
        frames = []
        skipped_frames = 0
        end = 0
        previous_timestamp = -1
        with (self.folder / "record.csv").open(encoding="utf-8-sig", newline="") as metadata:
            reader = csv.DictReader(metadata)
            fields = reader.fieldnames or []
            if set(METADATA_FIELDS).difference(fields):
                raise ValueError("record.csv 缺少必要的图像或时间戳字段")
            for index, row in enumerate(reader):
                try:
                    frame = FrameMetadata(*(int(row[field]) for field in METADATA_FIELDS))
                except (TypeError, ValueError) as error:
                    raise ValueError(f"第 {index} 帧的 CSV 元数据无效") from error
                if (
                    frame.width <= 0 or frame.height <= 0 or frame.size != frame.width * frame.height
                    or frame.offset < end or frame.color_code not in COLOR_CODES
                ):
                    raise ValueError(f"第 {index} 帧的 Bayer 图像元数据无效")
                if frame.timestamp_ns <= previous_timestamp:
                    raise ValueError(f"第 {index} 帧的曝光时间戳无效或未递增")

                end = frame.offset + frame.size
                previous_timestamp = frame.timestamp_ns
                if end <= raw_size:
                    frames.append(frame)
                else:
                    skipped_frames += 1

        if not frames:
            raise ValueError("录像没有完整的 RAW 帧")
        return tuple(frames), skipped_frames

    def __len__(self) -> int:
        return len(self.frames)

    def close(self) -> None:
        self._raw.close()

    def duplicate(self) -> "Recording":
        """Give a background reader its own handle to the same indexed recording."""
        reader = copy(self)
        reader._raw = os.fdopen(os.dup(self._raw.fileno()), "rb")
        return reader

    def read_frame(self, index: int) -> np.ndarray:
        frame = self.frames[index]
        data = os.pread(self._raw.fileno(), frame.size, frame.offset)
        if len(data) != frame.size:
            raise ValueError(f"第 {index} 帧的 RAW 数据不完整")
        bayer = np.frombuffer(data, dtype=np.uint8).reshape(frame.height, frame.width)
        try:
            return cv2.demosaicing(bayer, frame.color_code)
        except cv2.error as error:
            raise ValueError(f"第 {index} 帧的 Bayer 转换失败：{error}") from error


def save_frame(
    recording: Recording,
    index: int,
    frame: np.ndarray,
    source_root: Path,
    output_root: Path,
    *,
    overwrite: bool = False,
) -> tuple[Path, bool]:
    """Return the destination and whether a complete PNG was written."""
    relative = recording.folder.relative_to(source_root.expanduser().resolve())
    folder = output_root.expanduser().resolve() / (relative if relative.parts else recording.folder.name)
    path = folder / f"{recording.folder.name}_f{index:07d}.png"
    if not overwrite:
        try:
            existing = path.stat()
        except FileNotFoundError:
            pass
        else:
            if stat.S_ISREG(existing.st_mode) and existing.st_size > 0:
                return path, False
    folder.mkdir(parents=True, exist_ok=True)
    try:
        ok, encoded = cv2.imencode(".png", frame)
    except cv2.error as error:
        raise ValueError(f"第 {index} 帧的 PNG 编码失败：{error}") from error
    if not ok:
        raise ValueError(f"第 {index} 帧的 PNG 编码失败")

    # Publish the PNG only after the complete temporary file has been written.
    stream = tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(encoded.tobytes())
            os.fchmod(stream.fileno(), 0o644)
        if overwrite:
            temporary.replace(path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if not path.is_file() or path.stat().st_size == 0:
                    raise
                return path, False
    finally:
        temporary.unlink(missing_ok=True)
    return path, True
