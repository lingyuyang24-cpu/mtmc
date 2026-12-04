"""Cross-camera regressions for retrieval, conflicting identities and media clocks."""
import json
from pathlib import Path
import queue
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import av
import numpy as np

from deep_sort.detection import Detection
from deep_sort.nn_matching import NearestNeighborDistanceMetric
from deep_sort.tracker import Tracker
from global_identity import GlobalIDManager, GlobalIdentity, LocalTrackState
from offline_association import RepresentativeGallery, Tracklet, fuse_tracklets
from web.media import MP4Writer
from web.pipeline import run_offline, run_online
from web.schemas import TrackingOptions
from web.worker import Cancelled, Reporter


def direction(angle):
    theta = np.radians(angle)
    return np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)


def observation(local_id, angle, quality=.9):
    x = 60 * local_id
    return dict(local_id=local_id, feature=direction(angle), feature_quality=quality,
                feature_quality_reason='accepted', bbox=(x, 10, x + 30, 120))


class MatchingTests(unittest.TestCase):
    def test_batched_scores_follow_scalar_scores_after_updates_and_occupancy_changes(self):
        rng = np.random.default_rng(123)
        manager = GlobalIDManager(strong_threshold=.25)
        state = LocalTrackState(0, 1, 0, 40, 5)
        for gid in range(1, 44):
            identity = GlobalIdentity(gid, 80, 20, 0)
            for _ in range(1 + gid % 4):
                identity.update_prototypes(rng.normal(size=64), rng.uniform(.2, 1))
            manager.global_tracks[gid] = identity
        other = LocalTrackState(0, 2, 0, 40, 5)
        other.global_id = 12
        manager.local_tracks[0, 2] = other
        state.block_temporarily(4, 0, 1)
        query = rng.normal(size=64)
        for now in (0, 2):
            for metric in ('cosine', 'euclidean'):
                for mode in ('topk', 'centroid', 'hybrid', 'adaptive', 'bidirectional'):
                    with self.subTest(metric=metric, mode=mode, now=now):
                        manager.metric, manager.match_strategy = metric, mode
                        ranked = manager._candidates(state, query, now)
                        expected = [(gid, manager._identity_distance(query, person))
                                    for gid, person in manager.global_tracks.items()
                                    if now or gid not in (4, 12)]
                        expected.sort(key=lambda row: (row[1], row[0]))
                        self.assertEqual([gid for gid, _ in ranked], [gid for gid, _ in expected])
                        np.testing.assert_allclose([v for _, v in ranked], [v for _, v in expected], atol=2e-6)
            # Refresh an existing prototype, grow a different gallery, change a block boundary.
            person = manager.global_tracks[17]
            person.update_prototypes(person.prototype_features[0] + .01 * rng.normal(size=64), .8)
            manager.global_tracks[19].update_prototypes(rng.normal(size=64), .9)
            manager.global_tracks.pop(2, None)

    def test_unresolved_tie_waits_across_windows_then_follows_the_right_person(self):
        m = GlobalIDManager(delay_seconds=0, min_features=2, aggregate_frames=2,
                            strong_threshold=.25, margin=.02, same_camera_reconnect=False)
        for tick in range(5):
            owners = m.update_camera(0, [observation(1, -20), observation(2, 20)], tick)
        for tick in range(5, 105):
            self.assertIsNone(m.update_camera(1, [observation(9, 0)], tick)[9])
        self.assertEqual(len(m.global_tracks), 2)
        for tick in range(105, 109):
            gid = m.update_camera(1, [observation(9, 20)], tick)[9]
        self.assertEqual(gid, owners[2])

    def test_initial_evidence_respects_current_quality_and_ambiguous_candidates(self):
        manager = GlobalIDManager(delay_seconds=0, min_features=3, aggregate_frames=3,
                                  strong_threshold=.25, margin=.02, same_camera_reconnect=False)
        for tick in range(4):
            manager.update_camera(0, [observation(1, -20), observation(2, 20)], tick)
        track = observation(3, 0)
        track['initial_features'] = [(direction(0), .95)] * 2
        self.assertIsNone(manager.update_camera(1, [{**track, 'feature_quality':0}], 4)[3])
        self.assertFalse(manager.local_tracks[1,3].features)
        self.assertIsNone(manager.update_camera(1, [track], 5)[3])
        self.assertEqual(len(manager.local_tracks[1,3].features), 1)
        changing = observation(4, 10)
        changing['initial_features'] = [(direction(-10), .95)] * 2
        self.assertIsNone(manager.update_camera(1, [changing], 6)[4])
        self.assertEqual(len(manager.local_tracks[1,4].features), 1)
        mixed = observation(5, 10)
        mixed['initial_features'] = [(direction(-10), .95), (direction(10), .95)]
        self.assertIsNone(manager.update_camera(1, [mixed], 7)[5])
        self.assertEqual(len(manager.local_tracks[1,5].features), 2)
        self.assertEqual(len(manager.global_tracks), 2)

    def test_early_crops_do_not_accelerate_creation_of_an_unknown_identity(self):
        manager = GlobalIDManager(delay_seconds=0, min_features=3, aggregate_frames=3,
                                  strong_threshold=.25, same_camera_reconnect=False)
        first = observation(1, 0)
        first['initial_features'] = [(direction(0), .95)] * 2
        self.assertIsNone(manager.update_camera(0, [first], 0)[1])
        self.assertIsNone(manager.update_camera(0, [observation(1, 0)], 1)[1])
        self.assertIsNotNone(manager.update_camera(0, [observation(1, 0)], 2)[1])
        stranger = observation(2, 90)
        stranger['initial_features'] = [(direction(90), .95)] * 2
        self.assertIsNone(manager.update_camera(1, [stranger], 3)[2])
        self.assertEqual(len(manager.local_tracks[1,2].features), 1)
        self.assertEqual(len(manager.global_tracks), 1)

    def test_bidirectional_gallery_refreshes_when_raw_samples_change(self):
        manager = GlobalIDManager(match_strategy='bidirectional')
        state = LocalTrackState(0, 2, 0, 40, 2)
        identity = manager.global_tracks[1] = GlobalIdentity(1, 10, 3, 0)
        query = [direction(0), direction(70)]
        manager._add_global_feature(1, query[0], .95, force_anchor=True)
        before = manager._candidates(state, query[0], 0, query)[0][1]
        manager._add_global_feature(1, query[1], .85, force_anchor=True)
        after = manager._candidates(state, query[0], 0, query)[0][1]
        self.assertLess(after, before)
        self.assertAlmostEqual(after, RepresentativeGallery(query).distance(
            RepresentativeGallery(identity.features), 'bidirectional'))

    def test_same_frame_claims_use_appearance_before_crop_quality(self):
        for lookalike in (0, 32):
            m = GlobalIDManager(delay_seconds=0, min_features=2, aggregate_frames=2,
                                strong_threshold=.25, same_camera_reconnect=False)
            for tick in range(4):
                owner = m.update_camera(0, [observation(11, 0)], tick)[11]
            for tick in range(4, 10):
                gids = m.update_camera(1, [observation(1, lookalike, .99), observation(2, 0, .85)], tick)
            if lookalike == 0:
                self.assertEqual(gids, {1: None, 2: None})
            else:
                self.assertEqual(gids[2], owner)
                self.assertNotEqual(gids[1], owner)

    def test_small_lead_after_an_ambiguous_window_does_not_reserve_the_identity(self):
        m = GlobalIDManager(delay_seconds=0, min_features=2, aggregate_frames=2,
                            strong_threshold=.25, margin=.02, revalidate_reassign_margin=.06,
                            same_camera_reconnect=False)
        for tick in range(4):
            owners = m.update_camera(0, [observation(1, -20), observation(2, 20)], tick)
        for tick, angle in enumerate((0, 0, 3, 3), 4):
            self.assertIsNone(m.update_camera(1, [observation(1, angle)], tick)[1])
        self.assertIsNone(m.local_tracks[1, 1].candidate_id)
        for tick in (8, 9):
            assigned = m.update_camera(1, [observation(1, -20), observation(2, 20)], tick)
        self.assertEqual(assigned, owners)

    def test_initial_gallery_preserves_consistent_views_either_side_of_the_mean(self):
        m = GlobalIDManager(delay_seconds=0, min_features=6, aggregate_frames=3,
                            prototype_merge_threshold=.15, strong_threshold=.25,
                            same_camera_reconnect=False)
        for tick, angle in enumerate([-40] * 3 + [40] * 3):
            gid = m.update_camera(0, [observation(1, angle)], tick)[1]
        prototypes = m.global_tracks[gid].prototype_features
        for angle in (-40, 40):
            self.assertGreater(max(direction(angle) @ f for f in prototypes), .99)

    def test_timestamp_gap_expires_local_identity_before_iou_matching(self):
        m = Tracker(NearestNeighborDistanceMetric('cosine', .2, 20), n_init=2)
        for t, angle in [(0, 0), (.1, 0), (.2, 0), (10, 90), (10.1, 90)]:
            m.predict()
            m.update([Detection([10, 10, 40, 120], .9, direction(angle))], t, 2.)
            self.assertEqual(m.tracks[0].track_id, 1 if t < 10 else 2)
        self.assertEqual(set(m.metric.samples), {2})

    def test_offline_ambiguity_is_independent_of_camera_number_and_output_order(self):
        for reversed_views in (False, True):
            a, b = (1, 0) if reversed_views else (0, 1)
            for outputs in ((1, 2, 3), (3, 2, 1), (2, 3, 1)):
                for angle in (0, 18):
                    cases = [(a, 1, -20), (a, 2, 20), (b, 1, angle)]
                    tracks = [Tracklet((cam, lid), gid, 0, 15, [direction(deg)] * 10)
                              for (cam, lid, deg), gid in zip(cases, outputs)]
                    mapping, _ = fuse_tracklets(reversed(tracks), threshold=.3, margin=.05)
                    self.assertNotEqual(mapping[a, 1], mapping[a, 2])
                    if angle == 0:
                        self.assertNotIn(mapping[b, 1], (mapping[a, 1], mapping[a, 2]))
                    else:
                        self.assertEqual(mapping[b, 1], mapping[a, 2])

    def test_intermediate_view_cannot_break_a_tie_between_incompatible_galleries(self):
        tracks = [Tracklet((i, 1), i + 1, 0, 15, [direction(angle)] * 10)
                  for i, angle in enumerate((-30, 30, 0))]
        mapping, _ = fuse_tracklets(tracks, threshold=.2, margin=.05)
        self.assertEqual(len(set(mapping.values())), 3)


class PipelineTests(unittest.TestCase):
    def test_long_recording_keeps_last_gid_after_local_track_expires(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ('artifacts', 'previews'):
                (root / folder).mkdir()
            source = root / 'gap.mp4'
            frame = np.zeros((160, 180, 3), np.uint8)
            writer = MP4Writer(source, 5, frame.shape)
            for timestamp in (0, .2, .4, 3.):
                writer.write(frame, timestamp)
            writer.close()
            spec = dict(mode='offline', directory=tmp, sources=[str(source)], names=['A'],
                        options=TrackingOptions(offline_identity_mode='streaming').model_dump())
            manager = GlobalIDManager(delay_seconds=0, min_features=1, aggregate_frames=1, stale_timeout=1)
            with (patch('web.pipeline.build_global_id_manager', return_value=manager),
                  patch('web.pipeline.CameraTracker') as tracker):
                tracker.return_value.process.side_effect = [[observation(1, 0)]] * 3 + [[]]
                factory = Mock(side_effect=AssertionError('不应重新加载已传入的模型'))
                run_offline(spec, Mock(), Mock(), Reporter(spec, queue.Queue(), threading.Event()),
                            model_factory=factory)
            self.assertEqual(manager.local_tracks, {})
            mapping = json.loads((root / 'artifacts/id_mapping.json').read_text())
            self.assertEqual(mapping['tracks'][0]['global_id'], 1)

    def test_mixed_rates_keep_all_frames_and_the_slow_camera_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for i, (rate, count) in enumerate(((10, 10), (15, 6))):
                path = root / f'{i}.mp4'
                paths.append(str(path))
                pixels = np.full((96, 160, 3), 80, np.uint8)
                writer = MP4Writer(path, rate, pixels.shape)
                for n in range(count):
                    writer.write(pixels, n / rate)
                writer.close()
            for mode in ('streaming', 'posthoc'):
                job = root / mode
                for folder in ('artifacts', 'previews'):
                    (job / folder).mkdir(parents=True)
                options = TrackingOptions(offline_identity_mode=mode).model_dump()
                spec = dict(mode='offline', directory=str(job), sources=paths, names=['A', 'B'], options=options)
                reporter = Reporter(spec, queue.Queue(), threading.Event())
                detector = Mock()
                detector.detect_image_with_scores.return_value = ([], [])
                with patch('web.pipeline.CameraTracker') as tracker:
                    tracker.return_value.process.side_effect = lambda frame, timestamp: [observation(1, 0)]
                    run_offline(spec, None, None, reporter, model_factory=lambda: (detector, Mock(return_value=[])))
                artifacts = job / 'artifacts'
                data = json.loads((artifacts / 'id_mapping.json').read_text())
                self.assertEqual([c['frames'] for c in data['cameras']], [10, 6])
                expected = sorted({round(n / rate, 5) for rate, count in ((10, 10), (15, 6)) for n in range(count)})
                with av.open(str(artifacts / 'tracking.mp4')) as result:
                    stream = result.streams.video[0]
                    self.assertAlmostEqual(float(stream.duration * stream.time_base), 1., places=4)
                    times = [float(f.pts * f.time_base) for f in result.decode(stream)]
                np.testing.assert_allclose(times, expected, atol=2e-5)
                self.assertEqual(data['composite']['frames'], len(expected))
                if mode == 'streaming':
                    rows = [json.loads(line) for line in (artifacts / 'tracks.jsonl').read_text().splitlines()]
                    self.assertEqual(len(rows), 16)
                    self.assertEqual([r['timestamp'] for r in rows], sorted(r['timestamp'] for r in rows))

    def test_external_online_outage_does_not_throttle_healthy_camera_and_rejoins(self):
        batches = simulate_online_outage()
        self.assertGreaterEqual(sum(2 <= t < 8 and visible[0] for t, visible in batches), 145)
        self.assertGreaterEqual(sum(t >= 8 and all(visible) for t, visible in batches), 45)


def simulate_online_outage():
    """25 Hz cameras, camera 1 offline from 2 s to 8 s, zero-cost model."""
    class Clock:
        now = 0.

        def time(self):
            return 1000 + self.now

        def monotonic(self):
            return self.now

        def sleep(self, interval):
            self.now += interval

    clock = Clock()
    pixels = np.zeros((8, 8, 3), np.uint8)
    batches = []

    class Reader:
        def __init__(self, url, index, **kwargs):
            self.index, self.last_capture = index, None

        def read(self):
            n = int(clock.now * 25)
            if self.index == 1 and 2 <= clock.now < 8:
                return False, None, 0, 0
            self.last_capture = 1000 + n / 25
            return True, pixels, self.last_capture, n + 1

        def stats(self):
            return {'last_capture_time': self.last_capture}

        def start(self):
            pass

        def stop(self):
            pass

    def update(images):
        batches.append((clock.now, tuple(im is not None for im in images)))
        return [[], []]

    def check():
        if clock.now >= 10:
            raise Cancelled()

    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / 'artifacts').mkdir()
        spec = dict(directory=tmp, sources=['a', 'b'], options=TrackingOptions().model_dump())
        reporter = Mock(state={'cameras': [{'frames': 0}, {'frames': 0}]}, check=check)
        engine = Mock(update=update, diagnostics=None)
        with (patch('web.pipeline.time', clock), patch('web.pipeline.LatestFrameReader', Reader),
              patch('web.pipeline.LivePublisher'), patch('web.pipeline.configure_ffmpeg_low_latency'),
              patch('web.recording.OnlineRecording'), patch('tracking_contracts.events.EventWriter')):
            try:
                run_online(spec, None, None, reporter, engine=engine)
            except Cancelled:
                pass
    return batches
