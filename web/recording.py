"""Small, annotated multi-camera recordings for online debugging."""
import math
from pathlib import Path

import cv2
import numpy as np

from web.media import MP4Writer


class OnlineRecording:
    def __init__(self, directory, cameras, fps=5):
        self.destination = Path(directory) / 'artifacts' / 'tracking.mp4'
        self.temporary = Path(directory) / 'tracking-partial.mp4'
        self.columns = min(cameras, 2) if cameras <= 2 else math.ceil(math.sqrt(cameras))
        self.rows = math.ceil(cameras / self.columns)
        self.width = (1280 // self.columns) // 2 * 2
        self.height = min(360, (720 // self.rows) // 2 * 2)
        self.tiles = [None] * cameras
        self.updated = [None] * cameras
        self.fps = fps
        self.origin = None
        self.last = None
        self.writer = None

    def update(self, camera, frame, now):
        # Keep only small copies; source-resolution frames belong to tracking.
        h, w = frame.shape[:2]
        scale = min(self.width / w, self.height / h)
        tile = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        resized = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
        y, x = (self.height - resized.shape[0]) // 2, (self.width - resized.shape[1]) // 2
        tile[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        self.tiles[camera], self.updated[camera] = tile, now

    def write(self, now, force=False):
        if not any(tile is not None for tile in self.tiles):
            return
        if self.last is not None and (now <= self.last or (not force and now - self.last < 1 / self.fps)):
            return
        canvas = np.zeros((self.rows * self.height, self.columns * self.width, 3), dtype=np.uint8)
        for i, tile in enumerate(self.tiles):
            y, x = (i // self.columns) * self.height, (i % self.columns) * self.width
            if tile is not None:
                canvas[y:y + self.height, x:x + self.width] = tile
            status = 'waiting' if tile is None else f'age {max(0, now - self.updated[i]):.1f}s'
            cv2.putText(canvas, f'Camera {i + 1} | {status}', (x + 8, y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1, cv2.LINE_AA)
        if self.writer is None:
            self.origin = now
            self.writer = MP4Writer(self.temporary, self.fps, canvas.shape, crf=28)
        self.writer.write(canvas, now - self.origin)
        self.last = now

    def close(self, now):
        self.write(now, force=True)
        if self.writer is not None:
            self.writer.close()
            self.temporary.replace(self.destination)
