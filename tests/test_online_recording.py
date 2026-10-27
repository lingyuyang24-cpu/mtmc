import tempfile
import unittest
from pathlib import Path

import av
import numpy as np

from web.recording import OnlineRecording


class OnlineRecordingTests(unittest.TestCase):
    def test_stop_publishes_all_cameras_with_real_elapsed_time(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'artifacts').mkdir()
            recording = OnlineRecording(directory, 3)
            for camera in range(3):
                frame = np.zeros((180, 320, 3), dtype=np.uint8)
                frame[:, :, camera] = 200
                recording.update(camera, frame, 10.)
            recording.write(10.)
            recording.write(10.01)  # Rate limited.
            recording.write(11.)
            recording.close(12.)
            path = Path(directory) / 'artifacts' / 'tracking.mp4'
            self.assertTrue(path.is_file())
            self.assertFalse(recording.temporary.exists())
            with av.open(str(path)) as container:
                frames = list(container.decode(video=0))
                self.assertEqual(len(frames), 3)
                self.assertAlmostEqual(float(frames[-1].pts * frames[-1].time_base), 2., places=3)
                pixels = frames[0].to_ndarray(format='bgr24')
                self.assertLessEqual(pixels.shape[1], 1280)
                self.assertLessEqual(pixels.shape[0], 720)
                for camera, (y, x) in enumerate(((180, 320), (180, 960), (540, 320))):
                    self.assertGreater(pixels[y, x, camera], 150)

    def test_stop_before_first_frame_has_no_empty_download(self):
        with tempfile.TemporaryDirectory() as directory:
            recording = OnlineRecording(directory, 4)
            recording.close(1.)
            self.assertFalse(recording.destination.exists())
