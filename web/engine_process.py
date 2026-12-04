"""Run vendor models in a separate process for the lifetime of a job."""
from contextlib import contextmanager
import os
from pathlib import Path
import pickle
import subprocess
import sys
from time import perf_counter


def installed_tracker_dir():
    return Path(os.environ.get('MTMC_TRACKERS_DIR', Path(__file__).resolve().parents[1] / 'external/trackers'))


def external_python(version):
    override = os.environ.get('MTMC_EXTERNAL_TRACKER_PYTHON')
    if override:
        return override
    root, _ = engine_paths(version)
    if root.parent == installed_tracker_dir():
        return sys.executable
    known_python = Path(r'E:\CrossMOT_repro\env\python.exe')
    return str(known_python) if known_python.is_file() else sys.executable


def engine_paths(version):
    if version == 'crossmot_original':
        name, prefix = 'CrossMOT_repro', 'MTMC_CROSSMOT'
        entry = Path('CrossMOT/src/lib/deep_sort/mvtracker.py')
        checkpoint = Path('CrossMOT/models/model_last/model_last.pth')
        legacy = Path(r'E:\CrossMOT_repro')
    else:
        name, prefix = 'GMT_repro', 'MTMC_GMT'
        entry = Path('GMT/configs/DIVO_test.yaml')
        checkpoint = Path('weights/GMT_DIVO.pth')
        legacy = Path(r'E:\GMT_repro_updated')
    bundled = installed_tracker_dir() / name
    weight_override = os.environ.get(f'{prefix}_WEIGHTS')
    legacy_ready = (legacy / entry).is_file() and (legacy / checkpoint).is_file()
    if legacy_ready and (not (bundled / entry).is_file()
                         or (not weight_override and not (bundled / checkpoint).is_file())):
        default = legacy
    else:
        default = bundled
    root = Path(os.environ.get(f'{prefix}_ROOT', default))
    return root, Path(weight_override) if weight_override else root / checkpoint


def receive(process):
    try:
        ok, value = pickle.load(process.stdout)
    except EOFError:
        raise RuntimeError('追踪模型进程意外退出。请检查 Python 环境和显卡。') from None
    if not ok:
        raise RuntimeError(value)
    return value


class EngineProcess:
    def __init__(self, process, minimum, *, shared_frames=False):
        self.process = process
        self.min_observations = minimum
        self.observation_gids = None
        self.diagnostics = None
        self.update_seconds = 0.
        self.shared_frames = shared_frames
        self.frame_buffer = None

    def frame_message(self, frames):
        if not self.shared_frames:
            return frames
        from multiprocessing.shared_memory import SharedMemory
        import numpy as np

        needed = sum(frame.nbytes for frame in frames if frame is not None)
        if not needed or any(frame is not None and frame.dtype != np.uint8 for frame in frames):
            return frames
        if self.frame_buffer is None or self.frame_buffer.size < needed:
            self.close_frames()
            try:
                self.frame_buffer = SharedMemory(create=True, size=needed)
            except OSError:
                self.shared_frames = False
                return frames
        offset = 0
        descriptors = []
        for frame in frames:
            if frame is None:
                descriptors.append(None)
                continue
            target = np.ndarray(frame.shape, dtype=np.uint8, buffer=self.frame_buffer.buf, offset=offset)
            np.copyto(target, frame)
            descriptors.append((offset, frame.shape))
            offset += frame.nbytes
        return self.frame_buffer.name, descriptors

    def close_frames(self):
        if self.frame_buffer is not None:
            self.frame_buffer.close()
            self.frame_buffer = None

    def update(self, frames):
        started = perf_counter()
        try:
            pickle.dump(self.frame_message(frames), self.process.stdin, protocol=5)
            self.process.stdin.flush()
        except OSError:
            raise RuntimeError('无法向追踪模型发送画面，模型进程已退出。') from None
        tracks, self.observation_gids, diagnostics = receive(self.process)
        self.update_seconds += perf_counter() - started
        if diagnostics is not None:
            self.diagnostics = {**diagnostics, 'engine_round_trip_seconds': self.update_seconds}
        return tracks


@contextmanager
def open_engine(version, views, *, shared_frames=None):
    if shared_frames is None:
        shared_frames = version == 'crossmot_original'
    shared_frames = os.name == 'nt' and shared_frames
    command = [external_python(version), '-B', '-m', 'web.tracking_engines', version, str(views)]
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    ) as process:
        engine = None
        try:
            engine = EngineProcess(process, receive(process), shared_frames=shared_frames)
            yield engine
        finally:
            try:
                process.stdin.close()
            except OSError:
                pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            finally:
                if engine is not None:
                    engine.close_frames()
