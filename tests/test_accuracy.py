"""Regression scenarios for detection, local tracking and online global IDs."""

import contextlib
import io
import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from deep_sort.preprocessing import (
    delete_overlap_box, non_max_suppression, select_detection_indices)
from global_identity import GlobalIDManager, mean_feature
from demo_stream import (CameraTracker, parse_args, reid_feature_quality,
                         suppress_duplicate_tracks)


A = np.array([1.0, 0.0], dtype=np.float32)
B = np.array([0.0, 1.0], dtype=np.float32)
BOX = (20, 20, 60, 100)


def observation(local_id, feature=A, quality=0.9, bbox=BOX):
    return dict(local_id=local_id, feature=feature, feature_quality=quality, bbox=bbox)


class DetectionTests(unittest.TestCase):
    def test_duplicate_boxes_keep_high_score(self):
        boxes = np.array([[10, 10, 40, 80], [10, 10, 40, 80]])
        self.assertEqual(delete_overlap_box(boxes, 0.4, [0.6, 0.95]), [1])

    def test_partial_overlap_uses_iou_not_coverage(self):
        boxes = np.array([[0, 0, 100, 100], [50, 0, 100, 100]])
        self.assertEqual(set(non_max_suppression(boxes, 0.4, [0.9, 0.8])), {0, 1})

    def test_default_preserves_detector_output(self):
        boxes = [[0, 0, 100, 100], [20, 0, 100, 100]]
        self.assertEqual(select_detection_indices(boxes, [0.9, 0.8]), [0, 1])
        self.assertEqual(select_detection_indices(boxes, [0.9, 0.8], 'nms'), [0])

    def test_empty_detections(self):
        self.assertEqual(delete_overlap_box([], 0.4), [])


class GlobalIdentityTests(unittest.TestCase):
    def setUp(self):
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)
        self.manager = self.make_manager()

    @staticmethod
    def make_manager(**kwargs):
        settings = dict(delay_seconds=0, min_features=2, aggregate_frames=2,
                        confirm_windows=2, revalidate_windows=2,
                        track_feature_size=10, same_camera_reconnect=False,
                        pending_timeout=100, feature_update_interval=0)
        settings.update(kwargs)
        return GlobalIDManager(**settings)

    def feed(self, camera=0, local=1, feature=A, start=0, count=2, manager=None):
        manager = manager or self.manager
        return [manager.update_track(camera, local, feature, BOX, 0.9, start + i * 0.1)
                for i in range(count)]

    def test_initial_identity_requires_enough_features(self):
        self.assertEqual(self.feed(), [None, 1])

    def test_cross_camera_match_waits_for_independent_windows(self):
        self.feed()
        self.assertEqual(self.feed(camera=1, start=1, count=4), [None, None, None, 1])

    def test_pending_match_cannot_pollute_gallery(self):
        self.feed()
        before = np.asarray(self.manager.global_tracks[1].features).copy()
        self.feed(camera=1, feature=[0.95, 0.2], start=1, count=2)
        np.testing.assert_array_equal(before, self.manager.global_tracks[1].features)

    def test_different_person_gets_new_identity(self):
        self.feed()
        self.assertEqual(self.feed(camera=1, feature=B, start=1), [None, 2])

    def test_same_camera_occupancy_is_frame_based_even_at_low_fps(self):
        self.feed()
        # The established person is deliberately last in detector order. Seconds
        # have elapsed since its last frame, exceeding the old 0.3s timeout.
        tracks = [observation(2), observation(1, None, 0)]
        self.manager.update_camera(0, tracks, 10)
        result = self.manager.update_camera(0, tracks, 11)
        self.assertEqual(result[1], 1)
        self.assertEqual(result[2], 2)

    def test_simultaneous_pending_people_cannot_share_gid(self):
        self.feed()
        tracks = [observation(2), observation(1)]
        for now in (1, 1.1, 1.2, 1.3):
            result = self.manager.update_camera(1, tracks, now)
        self.assertEqual(len(set(result.values())), 2)
        self.assertNotIn(None, result.values())

    def test_revived_track_cannot_share_reassigned_gid(self):
        self.feed()
        # Track 1 disappears, track 2 inherits its identity, then track 1 revives.
        self.assertEqual(self.feed(local=2, start=1, count=4)[-1], 1)
        result = self.manager.update_camera(0, [observation(2), observation(1)], 3)
        self.assertEqual(sum(gid == 1 for gid in result.values()), 1)
        confirmed = [gid for gid in result.values() if gid is not None]
        self.assertEqual(len(confirmed), len(set(confirmed)))

    def test_continuous_owner_keeps_gid_when_stale_local_track_revives(self):
        self.feed()
        self.assertEqual(self.feed(local=2, start=1, count=4)[-1], 1)
        result = self.manager.update_camera(0, [observation(1), observation(2)], 20)
        self.assertEqual(result[2], 1)
        self.assertNotEqual(result[1], 1)

    def test_revalidation_freezes_gallery_but_retains_incumbent_without_alternative(self):
        self.feed()
        before = np.asarray(self.manager.global_tracks[1].features).copy()
        results = self.feed(feature=B, start=1, count=4)
        self.assertEqual(results, [1, 1, 1, 1])
        self.assertEqual(self.manager.local_tracks[(0, 1)].global_id, 1)
        np.testing.assert_array_equal(before, self.manager.global_tracks[1].features)

    def test_revalidation_reassigns_only_to_clear_strong_alternative(self):
        self.feed()
        self.feed(camera=1, local=1, feature=B)
        results = self.feed(feature=B, start=1, count=4)
        self.assertEqual(results[-1], 2)

    def test_one_bad_window_can_recover(self):
        self.feed()
        self.assertEqual(self.feed(feature=B, start=1)[-1], 1)
        self.assertEqual(self.feed(feature=A, start=2)[-1], 1)

    def test_position_reconnect_not_visible_before_confirmation(self):
        manager = self.make_manager(threshold=0.1, same_camera_reconnect=True,
                                    reconnect_confirm_frames=4)
        self.feed(manager=manager)
        feature = [0.75, math.sqrt(1 - 0.75 ** 2)]
        self.assertEqual(self.feed(local=2, feature=feature, start=1, manager=manager),
                         [None, None])
        self.assertIsNone(manager.local_tracks[(0, 2)].global_id)
        results = self.feed(local=2, feature=feature, start=1.2, count=4, manager=manager)
        self.assertEqual(results, [None, None, None, 1])

    def test_wrong_person_at_same_position_does_not_inherit_id(self):
        manager = self.make_manager(same_camera_reconnect=True, reconnect_confirm_frames=4)
        self.feed(manager=manager)
        results = self.feed(local=2, feature=B, start=1, count=14, manager=manager)
        self.assertNotIn(1, results)
        self.assertEqual(results[-1], 2)
        np.testing.assert_array_equal(manager.global_tracks[1].features, [A])

    def test_same_camera_pose_change_reconnects_with_spatial_continuity(self):
        manager = self.make_manager(
            same_camera_reconnect=True,
            same_camera_reconnect_timeout=1800,
            same_camera_reconnect_distance=1.0,
            same_camera_reconnect_reid_threshold=.5,
            reconnect_confirm_threshold=.5,
            reconnect_confirm_frames=4,
            reconnect_confirm_ratio=.75)
        self.feed(manager=manager)
        changed = np.array([.54, math.sqrt(1 - .54 ** 2)], dtype=np.float32)
        moved_box = (-40, 20, 0, 100)  # center movement is below one box diagonal
        results = [manager.update_track(0, 2, changed, moved_box, .9, 10 + i * .1)
                   for i in range(6)]
        self.assertEqual(results[-1], 1)
        self.assertEqual(len(manager.global_tracks), 1)

    def test_same_camera_continuity_beats_slightly_closer_duplicate_gallery(self):
        manager = self.make_manager(
            threshold=.1,
            candidate_threshold=.45,
            same_camera_reconnect=True,
            same_camera_reconnect_timeout=1800,
            same_camera_reconnect_distance=1.0,
            same_camera_reconnect_reid_threshold=.5,
            same_camera_reconnect_reid_margin=.05,
            reconnect_confirm_threshold=.5,
            reconnect_confirm_frames=4,
            reconnect_confirm_ratio=.75)
        self.feed(manager=manager)  # GID 1 owns this position in camera 0.
        query = np.array([.65, math.sqrt(1-.65**2)], dtype=np.float32)
        # A different gallery is only .03 closer to the query, but has no
        # same-camera positional history here.
        angle = math.acos(.65) + math.acos(.68)
        duplicate = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
        self.feed(camera=1, feature=duplicate, start=10, manager=manager)
        self.assertEqual(len(manager.global_tracks), 2)
        results = [manager.update_track(0, 2, query, BOX, .9, 20+i*.1)
                   for i in range(6)]
        self.assertEqual(results[-1], 1)

    def test_short_occlusion_uses_last_local_position_with_moderate_pose_change(self):
        manager = self.make_manager(
            threshold=.35,
            strong_threshold=.25,
            same_camera_reconnect=True,
            same_camera_short_reconnect_timeout=20,
            same_camera_short_reconnect_distance=.6,
            same_camera_short_reconnect_reid_threshold=.65,
            reconnect_confirm_frames=4,
            reconnect_confirm_ratio=.75,
        )
        self.feed(manager=manager)  # GID 1 in camera 0.
        old_box = (100, 20, 140, 100)
        manager.update_track(0, 1, None, old_box, 0, 10)

        # GID 2 is a moderately better appearance match, but has no camera-0
        # position history. This reproduces a person emerging from behind a
        # pillar with a changed crop and pose.
        # The spatial candidate may be retrieved with a wider ceiling, but the
        # final appearance remains inside the independent strict commit limit.
        query_angle = math.acos(.70)
        query = np.array([math.cos(query_angle), math.sin(query_angle)], dtype=np.float32)
        other_angle = query_angle + math.acos(.56)
        other = np.array([math.cos(other_angle), math.sin(other_angle)], dtype=np.float32)
        self.feed(camera=1, local=1, feature=other, start=2, manager=manager)

        moved_box = (120, 20, 160, 100)
        results = [manager.update_track(0, 2, query, moved_box, .9, 11 + i * .1)
                   for i in range(7)]
        self.assertEqual(results[-1], 1)
        self.assertEqual(manager.local_tracks[(0, 2)].global_id, 1)
        self.assertEqual(len(manager.global_tracks), 2)

    def test_loose_short_reconnect_candidate_cannot_bypass_strict_commit(self):
        manager = self.make_manager(
            threshold=.35,
            same_camera_reconnect=True,
            same_camera_short_reconnect_timeout=3,
            same_camera_short_reconnect_distance=.5,
            same_camera_short_reconnect_reid_threshold=.65,
            same_camera_conflict_continuity=0,
            reconnect_confirm_threshold=.38,
            reconnect_confirm_frames=4,
            reconnect_confirm_ratio=.75)
        self.feed(manager=manager)
        manager.update_track(0, 1, None, BOX, 0, 1)
        weak = np.array([.52, math.sqrt(1-.52**2)], dtype=np.float32)
        results = [manager.update_track(0, 2, weak, BOX, .9, 2.0+i*.1)
                   for i in range(14)]
        self.assertNotIn(1, results)
        self.assertIn(1, manager.local_tracks[(0, 2)].temporary_blocked_ids)

    def test_short_bridge_uses_track_entry_before_person_walks_away(self):
        manager = self.make_manager(
            threshold=.1,
            candidate_threshold=.45,
            same_camera_reconnect=True,
            same_camera_conflict_continuity=0,
            same_camera_short_reconnect_timeout=3,
            same_camera_short_reconnect_distance=.5,
            same_camera_short_reconnect_reid_threshold=.65,
            reconnect_confirm_threshold=.38,
            reconnect_confirm_frames=4,
            reconnect_confirm_ratio=.75)
        self.feed(manager=manager)

        # Another camera briefly creates a duplicate gallery that is a better
        # appearance match to the changed view than the original GID.
        query_angle = math.acos(.47)  # distance .53 from GID 1
        query = np.array([math.cos(query_angle), math.sin(query_angle)], dtype=np.float32)
        duplicate_angle = query_angle + math.acos(.54)  # distance .46 from query
        duplicate = np.array(
            [math.cos(duplicate_angle), math.sin(duplicate_angle)], dtype=np.float32)
        self.feed(camera=1, feature=duplicate, start=.2, manager=manager)
        self.assertEqual(len(manager.global_tracks), 2)

        near_entry = (40, 20, 80, 100)
        far_after_confirmation_delay = (160, 20, 200, 100)
        self.assertIsNone(manager.update_track(0, 2, query, near_entry, .9, .4))
        self.assertIsNone(manager.update_track(
            0, 2, query, far_after_confirmation_delay, .9, .5))
        state = manager.local_tracks[(0, 2)]
        self.assertEqual(state.candidate_id, 1)
        self.assertLess(state.candidate_entry_spatial, .5)

        results = [manager.update_track(
            0, 2, query, far_after_confirmation_delay, .9, .6+i*.1)
                   for i in range(4)]
        self.assertEqual(results[-1], 1)
        self.assertEqual(state.global_id, 1)
        for i in range(4):
            manager.update_track(
                0, 2, query, far_after_confirmation_delay, .9, 1.1+i*.1)
        self.assertEqual(state.global_id, 1)
        self.assertIsNone(state.reconnect_probation_source)

    def test_reconnect_gallery_is_quarantined_until_clean_probation(self):
        events = []
        manager = self.make_manager(
            same_camera_reconnect=True,
            same_camera_short_reconnect_timeout=3,
            same_camera_short_reconnect_distance=.5,
            same_camera_short_reconnect_reid_threshold=.45,
            reconnect_confirm_threshold=.38,
            reconnect_confirm_frames=4,
            reconnect_confirm_ratio=.75,
            reconnect_probation_windows=2,
            decision_log=events.append)
        self.feed(manager=manager)
        changed = np.array([.70, math.sqrt(1-.70**2)], dtype=np.float32)
        for i in range(6):
            manager.update_track(0, 2, changed, BOX, .9, 1+i*.1)
        state = manager.local_tracks[(0, 2)]
        self.assertEqual(state.global_id, 1)
        self.assertEqual(len(manager.global_tracks[1].features), 1)
        for i in range(4):
            manager.update_track(0, 2, changed, BOX, .9, 2+i*.1)
        self.assertIsNone(state.reconnect_probation_source)
        self.assertGreater(len(manager.global_tracks[1].features), 1)
        self.assertIn('reconnect_committed', [event['action'] for event in events])

    def test_bad_reconnect_rolls_back_before_gallery_pollution(self):
        events = []
        manager = self.make_manager(
            same_camera_reconnect=True,
            same_camera_short_reconnect_timeout=3,
            same_camera_short_reconnect_distance=.5,
            same_camera_short_reconnect_reid_threshold=.45,
            reconnect_confirm_threshold=.38,
            reconnect_confirm_frames=4,
            reconnect_confirm_ratio=.75,
            reconnect_probation_windows=2,
            decision_log=events.append)
        self.feed(manager=manager)
        changed = np.array([.65, math.sqrt(1-.65**2)], dtype=np.float32)
        for i in range(6):
            manager.update_track(0, 2, changed, BOX, .9, 1+i*.1)
        self.assertEqual(manager.local_tracks[(0, 2)].global_id, 1)
        before = np.asarray(manager.global_tracks[1].features).copy()
        for i in range(4):
            manager.update_track(0, 2, B, BOX, .9, 2+i*.1)
        state = manager.local_tracks[(0, 2)]
        self.assertIsNone(state.global_id)
        self.assertIn(1, state.temporary_blocked_ids)
        np.testing.assert_array_equal(before, manager.global_tracks[1].features)
        self.assertIn('reconnect_rolled_back', [event['action'] for event in events])

    def test_bad_initial_occlusion_crops_can_recover_in_rolling_window(self):
        manager = self.make_manager(
            same_camera_reconnect=True,
            same_camera_conflict_continuity=0,
            same_camera_short_reconnect_reid_threshold=.45,
            reconnect_confirm_threshold=.2,
            reconnect_confirm_frames=4,
            reconnect_confirm_ratio=.75)
        self.feed(manager=manager)
        changed = np.array([.70, math.sqrt(1-.70**2)], dtype=np.float32)
        early = self.feed(local=2, feature=changed, start=1, count=6, manager=manager)
        self.assertNotIn(1, early)
        recovered = self.feed(local=2, feature=A, start=2, count=4, manager=manager)
        self.assertEqual(recovered[-1], 1)
        self.assertEqual(len(manager.global_tracks), 1)

    def test_independent_aggregate_can_confirm_noisy_single_crops(self):
        manager = self.make_manager(
            same_camera_reconnect=True,
            same_camera_conflict_continuity=0,
            same_camera_short_reconnect_reid_threshold=.45,
            reconnect_confirm_threshold=.2,
            reconnect_confirm_frames=4,
            reconnect_confirm_ratio=.75)
        self.feed(manager=manager)
        changed = np.array([.75, math.sqrt(1-.75**2)], dtype=np.float32)
        results = self.feed(local=2, feature=changed, start=1, count=6, manager=manager)
        self.assertEqual(results[-1], 1)
        self.assertEqual(len(manager.global_tracks), 1)

    def test_rejected_predecessor_is_retried_after_cooldown(self):
        manager = self.make_manager(
            same_camera_reconnect=True,
            same_camera_conflict_continuity=0,
            reconnect_retry_seconds=1,
            same_camera_short_reconnect_reid_threshold=.45,
            reconnect_confirm_threshold=.2,
            reconnect_confirm_frames=2,
            reconnect_confirm_ratio=1)
        self.feed(manager=manager)
        changed = np.array([.70, math.sqrt(1-.70**2)], dtype=np.float32)
        self.feed(local=2, feature=changed, start=1, count=8, manager=manager)
        state = manager.local_tracks[(0, 2)]
        self.assertIn(1, state.temporary_blocked_ids)
        recovered = self.feed(local=2, feature=A, start=3, count=4, manager=manager)
        self.assertEqual(recovered[-1], 1)
        self.assertNotIn(1, state.temporary_blocked_ids)

    def test_short_media_track_can_be_established_by_clean_feature_count(self):
        manager = self.make_manager(
            same_camera_reconnect=True,
            same_camera_conflict_continuity=5,
            reconnect_confirm_frames=4,
            reconnect_confirm_ratio=.75)
        self.feed(count=8, manager=manager)  # 0.7 s, but eight clean ReID observations.
        results = self.feed(local=2, start=1, count=6, manager=manager)
        self.assertEqual(results[-1], 1)
        self.assertEqual(len(manager.global_tracks), 1)

    def test_better_position_candidate_displaces_detector_order_winner(self):
        events = []
        manager = self.make_manager(
            same_camera_reconnect=True,
            same_camera_conflict_continuity=0,
            same_camera_short_reconnect_reid_threshold=.65,
            reconnect_confirm_threshold=.38,
            reconnect_confirm_frames=4,
            reconnect_confirm_ratio=.75,
            decision_log=events.append)
        self.feed(manager=manager)
        weak = np.array([.70, math.sqrt(1-.70**2)], dtype=np.float32)
        self.feed(local=2, feature=weak, start=1, count=2, manager=manager)
        self.assertEqual(manager.local_tracks[(0, 2)].candidate_id, 1)
        for now in (1.2, 1.3):
            manager.update_camera(0, [observation(2, weak), observation(3, A)], now)
        self.assertIsNone(manager.local_tracks[(0, 2)].candidate_id)
        self.assertEqual(manager.local_tracks[(0, 3)].candidate_id, 1)
        for now in (1.4, 1.5, 1.6, 1.7):
            result = manager.update_camera(
                0, [observation(2, weak), observation(3, A)], now)
        self.assertEqual(result[3], 1)
        self.assertNotEqual(result[2], 1)
        self.assertIn('position_candidate_displaced',
                      [event['action'] for event in events])

    def test_stale_reconnect_probation_restores_previous_position(self):
        manager = self.make_manager(
            stale_timeout=1,
            same_camera_reconnect=True,
            same_camera_short_reconnect_timeout=3,
            same_camera_short_reconnect_distance=.5,
            same_camera_short_reconnect_reid_threshold=.45,
            reconnect_confirm_threshold=.38,
            reconnect_confirm_frames=4,
            reconnect_confirm_ratio=.75,
            reconnect_probation_windows=2)
        self.feed(manager=manager)
        previous = dict(manager.global_tracks[1].camera_states[0])
        changed = np.array([.70, math.sqrt(1-.70**2)], dtype=np.float32)
        moved = (25, 20, 65, 100)
        for i in range(6):
            manager.update_track(0, 2, changed, moved, .9, 1+i*.1)
        self.assertEqual(manager.local_tracks[(0, 2)].global_id, 1)
        self.assertNotEqual(manager.global_tracks[1].camera_states[0], previous)
        manager.cleanup(3)
        self.assertEqual(manager.global_tracks[1].camera_states[0], previous)

    def test_old_position_not_used_for_reconnect(self):
        manager = self.make_manager(same_camera_reconnect=True)
        self.feed(manager=manager)
        self.assertEqual(self.feed(local=2, feature=B, start=20, manager=manager), [None, 2])

    def test_ambiguous_match_waits_then_gets_unique_id(self):
        manager = self.make_manager(pending_timeout=1)
        # Two identical-looking people co-occur in the same camera.
        tracks = [observation(1), observation(2)]
        manager.update_camera(0, tracks, 0)
        manager.update_camera(0, tracks, 0.1)
        self.assertEqual(self.feed(camera=1, start=1, manager=manager), [None, None])
        self.assertEqual(self.feed(camera=1, start=3, manager=manager), [None, 3])

    def test_invalid_features_do_not_create_an_identity(self):
        for feature in ([0, 0], [float('nan'), 0], [float('inf'), 1]):
            self.assertEqual(self.feed(feature=feature, count=5), [None] * 5)
        self.assertEqual(self.manager.global_tracks, {})

    def test_prediction_only_frames_do_not_confirm_candidates(self):
        self.feed()
        self.feed(camera=1, start=1)
        for now in range(2, 10):
            self.assertIsNone(self.manager.update_track(1, 1, None, BOX, 0, now))
        self.assertIsNone(self.manager.local_tracks[(1, 1)].global_id)

    def test_perfect_cross_camera_match_at_one_fps_does_not_time_out(self):
        manager = GlobalIDManager(same_camera_reconnect=False)
        for now in range(20):
            original = manager.update_track(0, 1, A, BOX, 0.9, now)
            matched = manager.update_track(1, 1, A, BOX, 0.9, now)
        self.assertEqual(original, 1)
        self.assertEqual(matched, 1)

    def test_candidate_reservation_expires_even_without_valid_features(self):
        manager = self.make_manager(pending_timeout=1)
        self.feed(manager=manager)
        self.feed(camera=1, start=1, manager=manager)
        self.assertEqual(manager.local_tracks[(1, 1)].candidate_id, 1)
        manager.update_track(1, 1, None, BOX, 0, 3)
        self.assertIsNone(manager.local_tracks[(1, 1)].candidate_id)
        self.assertEqual(self.feed(camera=1, local=2, start=4, count=4, manager=manager)[-1], 1)

    def test_camera_queue_delay_does_not_reset_other_camera_evidence(self):
        manager = GlobalIDManager(same_camera_reconnect=False)
        for now in range(20):
            manager.update_camera(0, [observation(1)], now + 20)
            result = manager.update_camera(1, [observation(1)], now)
        self.assertEqual(result[1], 1)

    def test_expired_candidate_samples_do_not_seed_a_different_person(self):
        manager = self.make_manager(pending_timeout=1)
        self.feed(manager=manager)
        self.feed(camera=1, start=1, manager=manager)
        self.assertEqual(self.feed(camera=1, feature=B, start=5, manager=manager)[-1], 2)
        np.testing.assert_array_equal(manager.global_tracks[2].features, [B])

    def test_rejected_position_can_confirm_an_existing_alternative(self):
        manager = self.make_manager(threshold=.1, same_camera_reconnect=True, reconnect_confirm_frames=4)
        self.feed(manager=manager)
        self.feed(camera=1, feature=B, start=0, manager=manager)
        # Appearance is outside strict acceptance, but supports a GID 1 reconnect.
        self.feed(local=2, feature=[.75, math.sqrt(1-.75**2)], start=1, manager=manager)
        self.feed(local=2, feature=B, start=1.2, count=12, manager=manager)
        self.assertIsNone(manager.local_tracks[(0, 2)].global_id)
        self.assertEqual(self.feed(local=2, feature=B, start=3, count=4, manager=manager)[-1], 2)
        self.assertEqual(len(manager.global_tracks), 2)

    def test_euclidean_gallery_updates_use_euclidean_distance(self):
        manager = self.make_manager(metric='euclidean', feature_update_max_distance=0.3)
        self.feed(manager=manager)
        # cosine distance=.1, Euclidean distance=sqrt(.2)>.3
        self.assertFalse(manager._add_global_feature(1, [0.9, math.sqrt(0.19)], 0.9))
        self.assertEqual(len(manager.global_tracks[1].features), 1)

    def test_quality_weighted_aggregation(self):
        expected = np.array([9.0, 1.0]) / np.linalg.norm([9.0, 1.0])
        np.testing.assert_allclose(mean_feature([A, B], [0.9, 0.1]), expected, rtol=1e-6)

    def test_impossible_feature_count_fails_fast(self):
        with self.assertRaises(ValueError):
            self.make_manager(min_features=100, track_feature_size=10)


class CameraTrackerTests(unittest.TestCase):
    def setUp(self):
        with patch.object(sys, 'argv', ['demo_stream.py', '--streams', 'placeholder']):
            self.args = parse_args()
        self.args.global_feature_min_blur = 0
        self.args.global_feature_min_box_height = 48
        self.args.global_feature_min_confidence = .4
        self.args.global_feature_min_track_hits = 2
        self.args.tracker_n_init = 2
        self.frame = np.zeros((160, 160, 3), dtype=np.uint8)

    def test_occlusion_blocks_features_but_not_tracks(self):
        self.assertEqual(reid_feature_quality(self.frame, BOX, 0.9, self.args, 5, [BOX]), 0)
        self.assertGreater(reid_feature_quality(self.frame, BOX, 0.9, self.args, 5), 0)
        self.assertEqual(reid_feature_quality(
            self.frame, BOX, 0.9, self.args, 5, visibility_ratio=.5), 0)

    def test_box_height_floor_scales_down_with_video_resolution(self):
        self.args.global_feature_min_box_height = 96
        self.args.global_feature_min_box_height_ratio = .067
        low = np.zeros((720, 1280, 3), dtype=np.uint8)
        high = np.zeros((1440, 2560, 3), dtype=np.uint8)
        self.assertGreater(reid_feature_quality(
            low, (10, 10, 40, 60), .9, self.args, 5), 0)
        self.assertGreater(reid_feature_quality(
            high, (20, 20, 80, 120), .9, self.args, 5), 0)
        self.assertEqual(reid_feature_quality(
            low, (10, 10, 40, 49), .9, self.args, 5), 0)

    def test_tracker_age_is_normalized_by_observed_media_time(self):
        detector = SimpleNamespace(detect_image_with_scores=lambda image: ([[20, 20, 40, 80]], [0.9]))
        encoder = lambda frame, boxes, camera_id: np.array([A for _ in boxes])
        self.args.tracker_max_age_seconds = 2.0
        tracker = CameraTracker(0, detector, encoder, self.args)
        tracker.process(self.frame, 10.0)
        tracker.process(self.frame, 10.5)
        self.assertEqual(tracker.tracker.max_age, 4)

    def test_local_tracker_preserves_scores_and_handles_missed_frames(self):
        detector = SimpleNamespace(detect_image_with_scores=lambda image: ([[20, 20, 40, 80]], [0.9]))
        encoder = lambda frame, boxes, camera_id: np.array([A for _ in boxes])
        tracker = CameraTracker(0, detector, encoder, self.args)
        self.assertEqual(tracker.process(self.frame), [])
        tracks = tracker.process(self.frame)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]['feature_quality'], 0.9)
        detector.detect_image_with_scores = lambda image: ([], [])
        predicted = tracker.process(self.frame)
        self.assertEqual(predicted, [])

    def test_first_mature_crop_can_match_a_known_person_using_earlier_clean_crops(self):
        self.args.tracker_n_init = 3
        self.args.global_feature_min_track_hits = 4
        self.args.global_min_features = self.args.global_feature_aggregate_frames = 3
        detector = SimpleNamespace(detect_image_with_scores=lambda image: ([[20, 20, 40, 80]], [.95]))
        tracker = CameraTracker(1, detector, lambda frame, boxes, camera_id: [A] * len(boxes), self.args)
        manager = GlobalIDManager(delay_seconds=0, min_features=3, aggregate_frames=3,
                                  strong_threshold=.25, same_camera_reconnect=False)
        for tick in range(3):
            known = manager.update_camera(0, [observation(9)], tick)[9]
        for tick in range(5):
            rows = tracker.process(self.frame, 3 + tick)
            gids = manager.update_camera(1, rows, 3 + tick)
            if tick < 2:
                self.assertEqual(rows, [])
            elif tick == 2:
                self.assertIsNone(gids[1])
            else:
                self.assertEqual(gids[1], known)
                self.assertEqual(len(rows[0].get('initial_features', ())), 2 if tick == 3 else 0)

    def test_early_features_must_pass_crop_quality_and_match_the_mature_appearance(self):
        self.args.tracker_n_init = self.args.global_feature_min_track_hits = 3
        scores = iter([.95, .5, .95])
        vectors = iter([B, A, A])
        detector = SimpleNamespace(detect_image_with_scores=lambda image: ([[20, 20, 40, 80]], [next(scores)]))
        tracker = CameraTracker(0, detector, lambda *args, **kw: [next(vectors)], self.args)
        self.assertEqual(tracker.process(self.frame), [])
        self.assertEqual(tracker.process(self.frame), [])
        row, = tracker.process(self.frame)
        self.assertEqual(row['feature_quality_reason'], 'accepted')
        self.assertFalse(row.get('initial_features'))

    def test_missed_observation_discards_unpublished_early_crops(self):
        self.args.tracker_n_init = 2
        self.args.global_feature_min_track_hits = 4
        boxes = iter([[[20, 20, 40, 80]]] * 2 + [[]] + [[[20, 20, 40, 80]]] * 2)
        def detect(image):
            batch = next(boxes)
            return batch, [.95] * len(batch)
        tracker = CameraTracker(0, SimpleNamespace(detect_image_with_scores=detect),
                                lambda frame, batch, camera_id: [A] * len(batch), self.args)
        outputs = [tracker.process(self.frame) for _ in range(5)]
        self.assertFalse(outputs[2])
        self.assertEqual(outputs[1][0]['local_id'], outputs[4][0]['local_id'])
        self.assertEqual(len(outputs[4][0]['initial_features']), 1)

    def test_invalid_embeddings_use_motion_without_contaminating_appearance(self):
        detector = SimpleNamespace(detect_image_with_scores=lambda image: ([[20, 20, 40, 80]], [0.9]))
        for invalid in ([0, 0], [float('nan'), 1], [float('inf'), 0], None):
            with self.subTest(feature=invalid):
                current = [invalid]
                encoder = lambda frame, boxes, camera_id: current
                tracker = CameraTracker(0, detector, encoder, self.args)
                for _ in range(6):
                    tracks = tracker.process(self.frame)
                self.assertEqual([t['local_id'] for t in tracks], [1])
                self.assertEqual(tracks[0]['feature_quality'], 0)
                self.assertEqual(tracker.tracker.metric.samples[1], [])
                current[:] = [A]
                for _ in range(3):
                    tracks = tracker.process(self.frame)
                self.assertEqual([t['local_id'] for t in tracks], [1])
                self.assertGreater(tracks[0]['feature_quality'], 0)
                self.assertTrue(np.all(np.isfinite(tracker.tracker.metric.samples[1])))

    def test_nested_same_appearance_track_is_suppressed(self):
        tracks = [
            observation(1, bbox=(10, 10, 50, 100)),
            observation(2, bbox=(20, 20, 45, 90)),
        ]
        kept = suppress_duplicate_tracks(tracks, .85, .15)
        self.assertEqual([track['local_id'] for track in kept], [1])

    def test_nested_different_people_are_not_suppressed(self):
        tracks = [
            observation(1, feature=A, bbox=(10, 10, 50, 100)),
            observation(2, feature=B, bbox=(20, 20, 45, 90)),
        ]
        kept = suppress_duplicate_tracks(tracks, .85, .15)
        self.assertEqual([track['local_id'] for track in kept], [1, 2])


if __name__ == '__main__':
    unittest.main()
