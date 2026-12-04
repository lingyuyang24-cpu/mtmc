"""Keep offline preview GIDs and the page counter on the same observation set."""
from pathlib import Path
import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from web.external_offline import run_external_offline


class ExternalOfflineOutputTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'Shared frame transport is enabled on Windows')
    def test_shared_transport_preserves_missing_views_and_mixed_sizes(self):
        from multiprocessing.shared_memory import SharedMemory
        from web.engine_process import EngineProcess

        engine = EngineProcess(None, 0, shared_frames=True)
        try:
            a = np.arange(384, dtype=np.uint8).reshape(8, 16, 3)[::2]
            b = np.full((12, 7, 3), 42, dtype=np.uint8)
            name, descriptors = engine.frame_message([a, None, b])
            self.assertIsNone(descriptors[1])
            with_buffer = SharedMemory(name=name)
            try:
                arrays = [np.ndarray(shape, dtype=np.uint8, buffer=with_buffer.buf, offset=offset).copy()
                          for offset, shape in (descriptors[0], descriptors[2])]
                np.testing.assert_array_equal(arrays[0], a)
                np.testing.assert_array_equal(arrays[1], b)
            finally:
                with_buffer.close()
            bigger = np.zeros((64, 64, 3), dtype=np.uint8)
            self.assertNotEqual(name, engine.frame_message([bigger])[0])
        finally:
            engine.close_frames()

    def test_camera_pairing_preserves_source_timestamps(self):
        def reader(base):
            camera = Mock(timestamp=0.)
            frames = iter(range(3))
            def read():
                index = next(frames, None)
                if index is None:
                    return False, None
                camera.timestamp = index / 10
                return True, np.full((16, 16, 3), base + index, dtype=np.uint8)
            camera.read.side_effect = read
            return camera

        streams = []
        batches = []
        engine = Mock(min_observations=50, observation_gids=None, diagnostics=None)
        def track(frames):
            batches.append([int(frame[0, 0, 0]) if frame is not None else None for frame in frames])
            return [[], []]
        def record_output(_spec, _reporter, paths, *_args):
            streams.extend([json.loads(line)['timestamp'] for line in path.read_text().splitlines()] for path in paths)
        engine.update.side_effect = track
        reporter = Mock(state={'cameras': [{}, {}]})
        with tempfile.TemporaryDirectory() as root, patch(
            'web.external_offline.probe_video', return_value={'fps': 10, 'frames': 3}
        ), patch('web.external_offline.VideoReader', side_effect=[reader(10), reader(20)]), patch(
            'web.external_offline.publish_offline', side_effect=record_output
        ):
            run_external_offline({'directory': Path(root), 'sources': ['a', 'b'],
                                  'options': {'tracking_version': 'crossmot_original'}},
                                 engine, reporter)
        self.assertEqual(batches, [[10, 20], [11, 21], [12, 22]])
        self.assertEqual(streams, [[0., .1, .2], [0., .1, .2]])

    def test_gmt_uses_one_stable_number_across_cameras_and_export(self):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        cameras = [Mock(timestamp=0.0), Mock(timestamp=0.0)]
        for camera in cameras:
            camera.read.side_effect = [(True, image.copy()), (True, image.copy()), (False, None)]
        reporter = Mock(state={'cameras': [{}, {}]})
        first = {'global_id': 1210, 'bbox': [1, 2, 9, 15]}
        second = {'global_id': 4, 'bbox': [1, 2, 9, 15]}
        engine = Mock(min_observations=2, observation_gids=None, diagnostics=None)
        engine.update.side_effect = [[[first], [first]], [[first, second], [second]]]
        with tempfile.TemporaryDirectory() as root, patch(
            'web.external_offline.probe_video', return_value={'fps': 30, 'frames': 2}
        ), patch('web.external_offline.VideoReader', side_effect=cameras), patch(
            'web.external_offline.draw_global_track'
        ) as draw, patch('web.external_offline.publish_offline') as publish:
            run_external_offline({'directory': Path(root), 'sources': ['a', 'b'],
                                  'options': {'tracking_version': 'gmt'}}, engine, reporter)
        self.assertEqual([call.args[2] for call in draw.call_args_list], [1, 1, 1, 2, 2])
        self.assertEqual(publish.call_args.args[-1].numbers, {1210: 1, 4: 2})
        self.assertEqual(reporter.emit.call_args.kwargs['identity_count'], 2)

    def test_gmt_short_track_eligibility_counts_before_box_clipping(self):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        camera = Mock(timestamp=0.0)
        camera.read.side_effect = [(True, image.copy()), (True, image.copy()), (False, None)]
        reporter = Mock(state={'cameras': [{}]})
        candidate = {'global_id': 7, 'bbox': [1, 2, 9, 15]}
        engine = Mock(min_observations=2, observation_gids=[7])
        engine.update.side_effect = [[[candidate]], [[]]]
        with tempfile.TemporaryDirectory() as root, patch(
            'web.external_offline.probe_video', return_value={'fps': 30, 'frames': 2}
        ), patch('web.external_offline.VideoReader', return_value=camera), patch(
            'web.external_offline.draw_global_track'
        ), patch('web.external_offline.publish_offline') as publish:
            run_external_offline({'directory': Path(root), 'sources': ['HC2'], 'options': {}},
                                 engine, reporter)
        self.assertEqual(publish.call_args.args[5], {7: 2})
        self.assertEqual(reporter.emit.call_args.kwargs['identity_count'], 1)

    def test_group_confirmation_applies_to_both_previews_and_count(self):
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        cameras = [Mock(timestamp=0.0), Mock(timestamp=0.0)]
        for camera in cameras:
            camera.read.side_effect = [(True, frame.copy()), (False, None)]
        reporter = Mock(state={'cameras': [{}, {}]})
        candidate = {'global_id': 7, 'bbox': [1, 2, 9, 15]}
        engine = Mock(min_observations=2, observation_gids=None)
        engine.update.return_value = [[candidate], [candidate]]
        with tempfile.TemporaryDirectory() as root, patch(
            'web.external_offline.probe_video', return_value={'fps': 30, 'frames': 1}
        ), patch(
            'web.external_offline.VideoReader', side_effect=cameras
        ), patch(
            'web.external_offline.draw_global_track'
        ) as draw, patch('web.external_offline.publish_offline') as publish:
            run_external_offline({'directory': Path(root), 'sources': ['HC2', 'HC3'], 'options': {}},
                                 engine, reporter)
        self.assertEqual([call.args[2] for call in draw.call_args_list], [7, 7])
        self.assertEqual(reporter.emit.call_args.kwargs['identity_count'], 1)
        self.assertEqual(publish.call_args.args[5], {7: 2})

    def test_unconfirmed_candidates_are_neither_drawn_as_gids_nor_counted(self):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        camera = Mock(timestamp=0.0)
        camera.read.side_effect = [(True, image), (False, None)]
        reporter = Mock(state={'cameras': [{}]})
        engine = Mock(min_observations=50, observation_gids=None)
        engine.update.return_value = [[{'global_id': 9, 'bbox': [1, 2, 9, 15]}]]
        with tempfile.TemporaryDirectory() as root, patch(
            'web.external_offline.probe_video', return_value={'fps': 30, 'frames': 1}
        ), patch('web.external_offline.VideoReader', return_value=camera), patch(
            'web.external_offline.draw_global_track'
        ) as draw, patch('web.external_offline.publish_offline'):
            run_external_offline({'directory': Path(root), 'sources': ['HC2'], 'options': {}},
                                 engine, reporter)
        self.assertIsNone(draw.call_args.args[2])
        self.assertEqual(reporter.emit.call_args.kwargs['identity_count'], 0)
