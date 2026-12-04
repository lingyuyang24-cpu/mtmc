"""Online identity association, independent of video capture and neural models.

Only confirmed, appearance-consistent observations may update a global gallery.
Use update_camera() to reserve identities for all people in a camera frame.
"""

from collections import deque
import math

import numpy as np

from offline_association import RepresentativeGallery, feature_distance


def normalize_feature(feature):
    feature = np.asarray(feature, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(feature)
    if not feature.size or not np.isfinite(norm) or norm <= 1e-12:
        return None
    return feature / norm


def mean_feature(features, qualities=None):
    features = list(features)
    weights = [1.0] * len(features) if qualities is None else list(qualities)
    if len(weights) != len(features):
        raise ValueError('Features and quality weights must have the same length.')
    valid, valid_weights = [], []
    for feature, weight in zip(features, weights):
        feature = normalize_feature(feature)
        if feature is not None and np.isfinite(weight) and weight > 0:
            valid.append(feature)
            valid_weights.append(weight)
    if not valid:
        return None
    return normalize_feature(np.average(valid, axis=0, weights=valid_weights))


def cosine_distance(query, gallery):
    query = normalize_feature(query)
    gallery = [normalize_feature(feature) for feature in gallery]
    gallery = [feature for feature in gallery if feature is not None]
    if query is None or not gallery:
        return None
    return np.clip(1.0 - np.dot(np.asarray(gallery), query), 0.0, 2.0)


def euclidean_distance(query, gallery):
    # Both association and gallery updates use the selected metric on unit vectors.
    distances = cosine_distance(query, gallery)
    return None if distances is None else np.sqrt(2.0 * distances)


def bbox_center_distance_ratio(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    distance = math.hypot((ax1 + ax2 - bx1 - bx2) / 2,
                          (ay1 + ay2 - by1 - by2) / 2)
    return distance / max(1.0, math.hypot(ax2 - ax1, ay2 - ay1),
                          math.hypot(bx2 - bx1, by2 - by1))


def bbox_iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / max(1e-12, area_a + area_b - intersection)


class LocalTrackState:
    def __init__(self, camera_id, local_id, now, max_features, aggregate_frames):
        self.camera_id = int(camera_id)
        self.local_id = int(local_id)
        self.first_seen = self.last_seen = float(now)
        self.first_bbox = None
        self.last_bbox = None
        self.features = deque(maxlen=max_features)
        self.feature_qualities = deque(maxlen=max_features)
        self.pending_features = deque(maxlen=aggregate_frames)
        self.pending_qualities = deque(maxlen=aggregate_frames)
        self.global_id = None
        self.last_global_update = 0.0
        self.candidate_id = None
        self.candidate_source = None
        self.candidate_votes = 0
        self.candidate_features = deque(maxlen=max_features)
        self.candidate_qualities = deque(maxlen=max_features)
        self.candidate_matches = deque(maxlen=max_features)
        self.candidate_rank_ids = deque(maxlen=max_features)
        self.candidate_started = None
        self.candidate_progress = None
        self.candidate_score = None
        self.candidate_entry_gap = None
        self.candidate_entry_spatial = None
        self.assignment_started = None
        self.reconnect_features = []
        self.reconnect_qualities = []
        self.reconnect_matches = []
        self.reconnect_relaxed_matches = []
        self.mismatch_windows = 0
        self.suspect_features = []
        self.suspect_qualities = []
        self.mismatch_candidates = []
        self.reconnect_probation_source = None
        self.reconnect_probation_windows = 0
        self.reconnect_probation_features = []
        self.reconnect_probation_qualities = []
        self.reconnect_probation_reference = None
        self.reconnect_probation_entry_bridge = False
        self.reconnect_previous_camera_state = None
        self.reconnect_previous_last_seen = None
        self.blocked_ids = set()
        self.temporary_blocked_ids = {}
        self.last_candidates = []
        self.ambiguous_at = None
        self.ambiguous_leader = None

    def block_temporarily(self, global_id, now, seconds):
        if global_id is None:
            return
        self.temporary_blocked_ids[int(global_id)] = max(
            self.temporary_blocked_ids.get(int(global_id), float('-inf')),
            float(now) + max(0.0, float(seconds)))

    def identity_blocked(self, global_id, now):
        global_id = int(global_id)
        if global_id in self.blocked_ids:
            return True
        expires = self.temporary_blocked_ids.get(global_id)
        if expires is None:
            return False
        if float(now) < expires:
            return True
        del self.temporary_blocked_ids[global_id]
        return False

    def retry_cooldown_active(self, now):
        for global_id in list(self.temporary_blocked_ids):
            self.identity_blocked(global_id, now)
        return bool(self.temporary_blocked_ids)

    def add_observation(self, feature, bbox, quality, now):
        self.last_seen = float(now)
        if bbox is not None:
            normalized_bbox = tuple(float(v) for v in bbox)
            if self.first_bbox is None:
                self.first_bbox = normalized_bbox
            self.last_bbox = normalized_bbox
        return self.add_feature(feature, quality)

    def add_feature(self, feature, quality):
        if feature is None or not np.isfinite(quality) or quality <= 0:
            return None
        feature = normalize_feature(feature)
        if feature is None:
            return None
        self.features.append(feature)
        self.feature_qualities.append(float(quality))
        self.pending_features.append(feature)
        self.pending_qualities.append(float(quality))
        return feature

    def mean_quality(self):
        return float(np.mean(self.feature_qualities)) if self.feature_qualities else 0.0

    def clear_pending_features(self):
        self.pending_features.clear()
        self.pending_qualities.clear()

    def pop_aggregated_feature(self, min_features):
        if len(self.pending_features) < min_features:
            return None, 0.0
        feature = mean_feature(self.pending_features, self.pending_qualities)
        quality = float(np.mean(self.pending_qualities))
        self.clear_pending_features()
        return feature, quality

    def clear_candidate(self):
        self.candidate_id = self.candidate_source = self.candidate_started = None
        self.candidate_progress = None
        self.candidate_score = None
        self.candidate_entry_gap = None
        self.candidate_entry_spatial = None
        self.candidate_votes = 0
        self.candidate_features.clear()
        self.candidate_qualities.clear()
        self.candidate_matches.clear()
        self.candidate_rank_ids.clear()
        self.reconnect_features = []
        self.reconnect_qualities = []
        self.reconnect_matches = []
        self.reconnect_relaxed_matches = []


class GlobalIdentity:
    def __init__(self, global_id, gallery_size, anchor_size, now,
                 prototype_count=6, prototype_merge_threshold=.15):
        self.global_id = int(global_id)
        self.anchor_size = anchor_size
        self.anchor_features = []
        self.anchor_qualities = []
        self.recent_features = deque(maxlen=gallery_size - anchor_size)
        self.recent_qualities = deque(maxlen=gallery_size - anchor_size)
        self.max_prototypes = max(0, int(prototype_count))
        self.prototype_merge_threshold = float(prototype_merge_threshold)
        self.prototype_features = []
        self.prototype_masses = []
        self.prototype_qualities = []
        self.prototype_counts = []
        self.prototype_revision = 0
        self.candidate_gallery = None
        self.created_at = self.last_seen = float(now)
        self.camera_states = {}

    @property
    def features(self):
        return self.anchor_features + list(self.recent_features)

    @property
    def feature_qualities(self):
        return self.anchor_qualities + list(self.recent_qualities)

    @property
    def match_features(self):
        return self.prototype_features or self.features

    @property
    def match_qualities(self):
        return self.prototype_qualities or self.feature_qualities

    def update_prototypes(self, feature, quality):
        feature = normalize_feature(feature)
        if self.max_prototypes <= 0 or feature is None:
            return False
        quality = max(float(quality), 1e-6)
        if not self.prototype_features:
            self.prototype_features.append(feature.copy())
            self.prototype_masses.append(quality)
            self.prototype_qualities.append(quality)
            self.prototype_counts.append(1)
            self.prototype_revision += 1
            return True
        distances = cosine_distance(feature, self.prototype_features)
        nearest = int(np.argmin(distances))
        if float(distances[nearest]) <= self.prototype_merge_threshold:
            old_mass = self.prototype_masses[nearest]
            new_mass = old_mass + quality
            merged = (self.prototype_features[nearest] * old_mass + feature * quality) / new_mass
            merged = normalize_feature(merged)
            if merged is None:
                return False
            self.prototype_features[nearest] = merged
            count = self.prototype_counts[nearest]
            self.prototype_qualities[nearest] = (
                self.prototype_qualities[nearest] * count + quality) / (count + 1)
            self.prototype_counts[nearest] = count + 1
            self.prototype_masses[nearest] = new_mass
            self.prototype_revision += 1
            return True
        if len(self.prototype_features) < self.max_prototypes:
            self.prototype_features.append(feature.copy())
            self.prototype_masses.append(quality)
            self.prototype_qualities.append(quality)
            self.prototype_counts.append(1)
            self.prototype_revision += 1
            return True
        return False


class _PrototypeBlock:
    """Packed unit vectors for exact nearest-prototype and centroid scoring."""

    def __init__(self, counts, dimension):
        self.counts = counts
        self.starts = np.cumsum((0,) + counts[:-1])
        self.vectors = np.empty((sum(counts), dimension), dtype=np.float32)
        self.centers = np.empty((len(counts), dimension), dtype=np.float32)
        self.versions = [None] * len(counts)

    def score(self, people, query, metric, mode, strong_threshold):
        for i, person in enumerate(people):
            version = (person, person.prototype_revision)
            if self.versions[i] == version:
                continue
            features = np.asarray(person.prototype_features)
            start = self.starts[i]
            self.vectors[start:start + self.counts[i]] = features / np.linalg.norm(
                features, axis=1, keepdims=True)
            center = mean_feature(features, person.prototype_qualities)
            self.centers[i] = center if center is not None else np.nan
            self.versions[i] = version

        distances = np.clip(1.0 - self.vectors @ query, 0., 2.)
        nearest = np.minimum.reduceat(distances, self.starts)
        if metric == 'euclidean':
            nearest = np.sqrt(2. * nearest)
        if mode == 'topk':
            return nearest
        if metric == 'euclidean':
            centers = np.linalg.norm(self.centers - query, axis=1)
        else:
            centers = 1.0 - self.centers @ query
        if mode == 'centroid':
            return centers
        scores = np.maximum(nearest, centers)
        if mode in ('adaptive', 'bidirectional') and strong_threshold is not None:
            return np.where((nearest <= strong_threshold) & np.isfinite(centers), nearest, scores)
        return scores


class GlobalIDManager:
    def __init__(
        self, threshold=0.3, margin=0.02, delay_seconds=1.0, min_features=5,
        gallery_size=80, track_feature_size=40, anchor_size=20,
        anchor_min_confidence=0.65, aggregate_frames=5,
        feature_min_novelty=0.03, feature_update_max_distance=0.35,
        metric='cosine', topk=3, feature_update_interval=0.2,
        active_timeout=0.3, stale_timeout=1800.0, same_camera_reconnect=True,
        same_camera_reconnect_timeout=8.0, same_camera_reconnect_distance=0.5,
        same_camera_reconnect_min_iou=0.02, reconnect_confirm_frames=10,
        reconnect_confirm_ratio=0.8, reconnect_confirm_threshold=0.38,
        confirm_windows=3, revalidate_threshold=0.4, revalidate_windows=3,
        revalidate_reassign_threshold=.35, revalidate_reassign_margin=.06,
        revalidate_adapt_threshold=.45, reconnect_probation_windows=2,
        pending_timeout=10.0, match_strategy='topk', candidate_threshold=None,
        strong_threshold=None, borderline_confirm_frames=15,
        borderline_confirm_ratio=.8, borderline_confirm_threshold=None,
        prototype_count=6, prototype_merge_threshold=.15,
        same_camera_reconnect_reid_threshold=.4,
        same_camera_reconnect_reid_margin=.05,
        same_camera_short_reconnect_timeout=3.0,
        same_camera_short_reconnect_distance=.5,
        same_camera_short_reconnect_reid_threshold=.65,
        same_camera_conflict_continuity=5.0, reconnect_retry_seconds=2.0,
        decision_log=None
    ):
        if metric not in ('cosine', 'euclidean'):
            raise ValueError('Unknown ReID metric: {}'.format(metric))
        if not 1 <= anchor_size <= gallery_size:
            raise ValueError('anchor_size must be between 1 and gallery_size.')
        if min(min_features, aggregate_frames, confirm_windows, revalidate_windows,
               reconnect_confirm_frames, reconnect_probation_windows, topk) < 1:
            raise ValueError('Feature, confirmation and top-k counts must be positive.')
        if track_feature_size < max(min_features, aggregate_frames):
            raise ValueError('track_feature_size must cover min_features and aggregate_frames.')
        if min(threshold, revalidate_threshold, reconnect_confirm_threshold,
               revalidate_reassign_threshold, revalidate_reassign_margin,
               feature_update_max_distance, pending_timeout) <= 0:
            raise ValueError('Distance thresholds and pending_timeout must be positive.')
        if min(delay_seconds, margin, active_timeout, stale_timeout,
               same_camera_reconnect_timeout, feature_update_interval,
               feature_min_novelty, same_camera_reconnect_distance,
               same_camera_short_reconnect_timeout,
               same_camera_short_reconnect_distance,
               same_camera_conflict_continuity) < 0:
            raise ValueError('Timeouts, margins and distances must be nonnegative.')
        if not 0 < reconnect_confirm_ratio <= 1:
            raise ValueError('reconnect_confirm_ratio must be in (0, 1].')
        if not 0 <= same_camera_reconnect_min_iou <= 1:
            raise ValueError('same_camera_reconnect_min_iou must be in [0, 1].')
        if not 0 <= anchor_min_confidence <= 1:
            raise ValueError('anchor_min_confidence must be in [0, 1].')
        if feature_min_novelty > feature_update_max_distance:
            raise ValueError('Feature novelty threshold exceeds update distance.')
        if match_strategy not in ('topk', 'centroid', 'hybrid', 'adaptive', 'bidirectional'):
            raise ValueError('Unknown online gallery matching strategy.')
        if candidate_threshold is None:
            candidate_threshold = threshold
        if strong_threshold is not None and (
                not np.isfinite(strong_threshold) or strong_threshold <= 0
                or strong_threshold > candidate_threshold):
            raise ValueError('Strong threshold must be positive and <= candidate threshold.')
        if borderline_confirm_threshold is None:
            borderline_confirm_threshold = threshold
        if (not np.isfinite(candidate_threshold) or candidate_threshold <= 0
                or not 0 < borderline_confirm_threshold <= candidate_threshold):
            raise ValueError('Candidate and borderline thresholds are inconsistent.')
        if borderline_confirm_frames < 1 or not 0 < borderline_confirm_ratio <= 1:
            raise ValueError('Borderline confirmation settings are invalid.')
        if prototype_count < 0 or not 0 <= prototype_merge_threshold <= 2:
            raise ValueError('Prototype settings are invalid.')
        self.match_strategy = match_strategy
        self.candidate_threshold = candidate_threshold
        self.strong_threshold = strong_threshold
        self.borderline_confirm_frames = int(borderline_confirm_frames)
        self.borderline_confirm_ratio = float(borderline_confirm_ratio)
        self.borderline_confirm_threshold = float(borderline_confirm_threshold)
        self.prototype_count = int(prototype_count)
        self.prototype_merge_threshold = float(prototype_merge_threshold)
        self.same_camera_reconnect_reid_threshold = float(same_camera_reconnect_reid_threshold)
        self.same_camera_reconnect_reid_margin = float(same_camera_reconnect_reid_margin)
        self.same_camera_short_reconnect_timeout = float(same_camera_short_reconnect_timeout)
        self.same_camera_short_reconnect_distance = float(same_camera_short_reconnect_distance)
        self.same_camera_short_reconnect_reid_threshold = float(
            same_camera_short_reconnect_reid_threshold)
        if self.same_camera_short_reconnect_reid_threshold <= 0:
            raise ValueError('Short reconnect ReID threshold must be positive.')
        self.same_camera_conflict_continuity = float(same_camera_conflict_continuity)
        self.reconnect_retry_seconds = float(reconnect_retry_seconds)
        if self.reconnect_retry_seconds < 0:
            raise ValueError('Reconnect retry cooldown must be nonnegative.')
        self.decision_log = decision_log
        self.threshold = threshold
        self.margin = margin
        self.delay_seconds = delay_seconds
        self.min_features = min_features
        self.gallery_size = gallery_size
        self.track_feature_size = track_feature_size
        self.anchor_size = anchor_size
        self.anchor_min_confidence = anchor_min_confidence
        self.aggregate_frames = aggregate_frames
        self.feature_min_novelty = feature_min_novelty
        self.feature_update_max_distance = feature_update_max_distance
        self.metric = metric
        self.topk = topk
        self.feature_update_interval = feature_update_interval
        self.active_timeout = active_timeout
        self.stale_timeout = stale_timeout
        self.same_camera_reconnect = same_camera_reconnect
        self.same_camera_reconnect_timeout = same_camera_reconnect_timeout
        self.same_camera_reconnect_distance = same_camera_reconnect_distance
        self.same_camera_reconnect_min_iou = same_camera_reconnect_min_iou
        self.reconnect_confirm_frames = reconnect_confirm_frames
        self.reconnect_confirm_ratio = reconnect_confirm_ratio
        self.reconnect_confirm_threshold = reconnect_confirm_threshold
        self.confirm_windows = confirm_windows
        self.revalidate_threshold = revalidate_threshold
        self.revalidate_windows = revalidate_windows
        self.revalidate_reassign_threshold = float(revalidate_reassign_threshold)
        self.revalidate_reassign_margin = float(revalidate_reassign_margin)
        self.revalidate_adapt_threshold = float(revalidate_adapt_threshold)
        self.reconnect_probation_windows = int(reconnect_probation_windows)
        self.pending_timeout = pending_timeout
        self.local_tracks = {}
        self.global_tracks = {}
        self._prototype_blocks = {}
        self.next_global_id = 1
        self._frame_camera = None
        self._frame_local_ids = set()
        self._contested_gids = {}

    def _rank_newcomers(self, camera_id, tracks, now):
        """Compare simultaneous claims to an existing GID before anyone takes it."""
        windows = []
        if len(tracks) < 2 or self.strong_threshold is None or not self.global_tracks:
            return {}
        for track in tracks:
            state = self.local_tracks.get((camera_id, int(track['local_id'])))
            if state is None:
                if self.min_features > 1 or self.aggregate_frames > 1 or self.delay_seconds > 0:
                    continue
                state = LocalTrackState(camera_id, track['local_id'], now, self.track_feature_size, self.aggregate_frames)
            if (state.global_id is not None or state.candidate_source in ('position', 'position_short')
                    or track['feature'] is None or not np.isfinite(track['feature_quality']) or track['feature_quality'] <= 0
                    or now - state.first_seen < self.delay_seconds
                    or len(state.features) + 1 < self.min_features
                    or len(state.pending_features) + 1 < self.aggregate_frames):
                continue
            windows.append((state, track))
        if len(windows) < 2:
            return {}
        claims, priority = {}, {}
        for state, track in windows:
            features = [*state.pending_features, track['feature']][-self.aggregate_frames:]
            weights = [*state.pending_qualities, track['feature_quality']][-self.aggregate_frames:]
            query = mean_feature(features, weights)
            ranked = self._candidates(state, query, now, features, weights)
            if self._clear_leader(ranked) and ranked[0][1] < self.candidate_threshold:
                gid, score = ranked[0]
                claims.setdefault(gid, []).append((score, state.local_id))
                priority[state.local_id] = score
        for gid, contenders in claims.items():
            if len(contenders) > 1:
                contenders.sort()
                if contenders[1][0] - contenders[0][0] < self.margin:
                    # Even a weaker third claimant must wait for the two leaders.
                    for _, local_id in contenders:
                        self._contested_gids[local_id] = gid
        return priority

    def _seed_known_identity(self, camera_id, track, now):
        if not self.global_tracks or self.strong_threshold is None:
            return
        quality = track['feature_quality']
        if (track['feature'] is None or not np.isfinite(quality) or quality <= 0
                or quality < self.anchor_min_confidence):
            return
        key = (int(camera_id), int(track['local_id']))
        state = self.local_tracks.get(key)
        if state is None:
            state = LocalTrackState(*key, now, self.track_feature_size, self.aggregate_frames)
        elif state.features or state.global_id is not None or state.assignment_started is not None:
            return
        # The mature crop and each accepted earlier crop must independently
        # identify the same person in another camera.
        ranked = self._candidates(state, track['feature'], now)
        if not self._clear_leader(ranked) or ranked[0][1] > self.strong_threshold:
            return
        gid = ranked[0][0]
        if not any(cam != state.camera_id for cam in self.global_tracks[gid].camera_states):
            return
        for feature, weight in track['initial_features']:
            ranked = self._candidates(state, feature, now)
            if (self._clear_leader(ranked) and ranked[0][0] == gid
                    and ranked[0][1] <= self.strong_threshold):
                self.local_tracks[key] = state
                state.add_feature(feature, weight)

    def update_camera(self, camera_id, tracks, now):
        """Associate a complete camera frame with exclusive same-camera GIDs.

        Register every visible local ID before updating any of them. This avoids
        relying on wall-clock timeouts or detector iteration order for occupancy.
        Overlapping cameras may observe the same global identity simultaneously.
        """
        local_ids = {int(track['local_id']) for track in tracks}
        if len(local_ids) != len(tracks):
            raise ValueError('Duplicate local track IDs in a camera frame.')
        self._frame_camera = int(camera_id)
        self._frame_local_ids = local_ids
        result = {}
        try:
            for state in self.local_tracks.values():
                if state.camera_id == int(camera_id):
                    self._expire_candidate(state, now)
            # A previously lost local track can revive after its old GID was
            # reassigned. Resolve such existing conflicts before updating galleries.
            owners = {}
            for track in tracks:
                if track.get('initial_features'):
                    self._seed_known_identity(camera_id, track, now)
                state = self.local_tracks.get((int(camera_id), int(track['local_id'])))
                if state is not None and state.global_id is not None:
                    owners.setdefault(state.global_id, []).append((state, track))
            for gid, contenders in owners.items():
                if len(contenders) < 2:
                    continue
                def owner_priority(item):
                    state, track = item
                    # Prefer the continuously visible owner over a stale local
                    # track that has just revived after a long detector gap.
                    gap = max(0.0, now - state.last_seen)
                    revived = gap > self.same_camera_conflict_continuity
                    distance = self._identity_distance(track['feature'], self.global_tracks[gid])
                    if track['feature_quality'] <= 0 or distance is None:
                        distance = float('inf')
                    return (revived, distance, gap, -track['feature_quality'],
                            state.first_seen, state.local_id)
                contenders.sort(key=owner_priority)
                for state, _ in contenders[1:]:
                    self._reset_identity(state, gid, now)
                    self._log(state, 'same_camera_conflict', gid)
            appearance = self._rank_newcomers(int(camera_id), tracks, now)
            def priority(track):
                lid = int(track['local_id'])
                state = self.local_tracks.get((int(camera_id), lid))
                confirmed = state is not None and state.global_id is not None
                return (not confirmed, appearance.get(lid, float('inf')), -track['feature_quality'], lid)
            for track in sorted(tracks, key=priority):
                result[track['local_id']] = self.update_track(
                    camera_id, track['local_id'], track['feature'], track['bbox'],
                    track['feature_quality'], now)
        finally:
            self._frame_camera = None
            self._frame_local_ids = set()
            self._contested_gids.clear()
        return result

    def update_track(self, camera_id, local_id, feature, bbox, quality, now):
        key = (int(camera_id), int(local_id))
        state = self.local_tracks.get(key)
        if state is None:
            state = LocalTrackState(camera_id, local_id, now,
                                    self.track_feature_size, self.aggregate_frames)
            self.local_tracks[key] = state
        self._expire_candidate(state, now)
        accepted = state.add_observation(feature, bbox, quality, now)

        if state.global_id is not None:
            if accepted is not None:
                samples = list(state.pending_features)
                qualities = list(state.pending_qualities)
                aggregated, weight = state.pop_aggregated_feature(self.aggregate_frames)
                if aggregated is not None:
                    self._revalidate(state, aggregated, weight, now, samples, qualities)
            # Suspect frames cannot move the identity's last reliable position.
            if state.global_id is not None and not state.mismatch_windows:
                self._touch_global_position(state.global_id, state, now)
            # Keep an established identity visible while its gallery is frozen.
            # A moderate pose change must not make the GID flicker or disappear.
            return state.global_id

        if accepted is None or not self._ready_to_confirm(state, now):
            return None
        # A failed positional attempt often contains the worst post-occlusion
        # crops. Keep collecting evidence briefly instead of immediately minting
        # another GID while the correct predecessor is cooling down.
        retry_cooldown = state.retry_cooldown_active(now)
        if state.assignment_started is None:
            state.assignment_started = now
        # Same-camera continuity is stronger evidence than a generic gallery
        # candidate.  Evaluate it first so a previously fragmented duplicate
        # identity cannot hide the actual predecessor.
        if state.candidate_id is None:
            reconnect = self._short_same_camera_reconnect_id(state, now)
            reconnect_source = 'position_short'
            if reconnect is None:
                reconnect = self._same_camera_reconnect_id(state, now)
                reconnect_source = 'position'
            if reconnect is not None:
                reconnect_id, reconnect_score = reconnect
                state.candidate_id = reconnect_id
                state.candidate_source = reconnect_source
                state.candidate_score = reconnect_score
                state.candidate_started = now
                state.candidate_progress = now
                self._log(state, 'position_candidate', None,
                          candidate_id=reconnect_id,
                          reconnect_source=reconnect_source,
                          entry_gap=state.candidate_entry_gap,
                          entry_spatial=state.candidate_entry_spatial)
                return None
        if state.candidate_source in ('position', 'position_short'):
            self._confirm_position(state, accepted, quality, now)
            return state.global_id

        window = list(state.pending_features)
        window_weights = list(state.pending_qualities)
        aggregated, weight = state.pop_aggregated_feature(self.aggregate_frames)
        if aggregated is None:
            return None
        distances = self._candidates(state, aggregated, now, window, window_weights)
        best = distances[0] if distances else None
        if best and self._contested_gids.get(state.local_id) == best[0]:
            self._defer_ambiguous(state, distances, now)
            return None

        separated = self._clear_leader(distances)
        if retry_cooldown:
            retry_limit = (self.strong_threshold if self.strong_threshold is not None
                           else self.threshold)
            if best and best[1] <= retry_limit and separated:
                self._add_global_feature(best[0], aggregated, weight)
                self._bind(state, best[0], now, 'retry_alternative_strong')
            else:
                self._log(state, 'retry_cooldown', None,
                          candidates=distances[:3],
                          retry_after=max(state.temporary_blocked_ids.values()))
            return state.global_id

        # With an explicit strong threshold, a clear high-confidence match can
        # bind immediately. Wider or ambiguous candidates remain private until
        # enough later views support the same identity.
        if (self.strong_threshold is not None and best and best[1] < self.candidate_threshold
                and not separated):
            # An arbitrary rank-1 must neither receive votes nor reserve a GID
            # against another person in the same camera. Recheck the next window.
            self._defer_ambiguous(state, distances, now)
            return None
        if state.ambiguous_at is not None:
            # A marginal rank reversal right after a tie must not take a GID
            # from a clearer track in the next frame. Keep this claim private.
            clear_gap = len(distances) > 1 and distances[1][1] - best[1] >= self.revalidate_reassign_margin
            if (now - state.ambiguous_at <= self.pending_timeout and best
                    and best[1] < self.candidate_threshold and not clear_gap
                    and state.ambiguous_leader != best[0]):
                state.ambiguous_leader = best[0]
                self._log(state, 'ambiguous_pending', None, candidates=distances[:3])
                return None
            state.ambiguous_at = state.ambiguous_leader = None
        started_now = False
        if state.candidate_id is None and best and best[1] < self.candidate_threshold:
            if (self.strong_threshold is not None and best[1] <= self.strong_threshold
                    and separated):
                self._add_global_feature(best[0], aggregated, weight)
                state.last_candidates = distances
                self._bind(state, best[0], now, 'reid_strong')
                return state.global_id
            state.candidate_id = best[0]
            state.candidate_source = 'reid'
            state.candidate_started = state.candidate_progress = now
            started_now = self.strong_threshold is not None

        if state.candidate_id is not None and state.candidate_source == 'reid':
            candidate = state.candidate_id
            if started_now:
                self._log(state, 'borderline_pending', None, candidates=distances,
                          confirm_samples=0)
                return None
            state.candidate_votes += 1
            state.candidate_features.extend(window)
            state.candidate_qualities.extend(window_weights)
            # Count frame-level rank-1 support instead of trusting one averaged
            # crop. This is the stable part of the original temporal gate.
            for sample in window:
                ranked = self._candidates(state, sample, now)
                rank_id = ranked[0][0] if self._clear_leader(ranked) else None
                state.candidate_rank_ids.append(rank_id)
                state.candidate_matches.append(rank_id == candidate)
            # Active valid evidence keeps a pending decision alive even when a
            # changing viewpoint temporarily changes the rank-1 candidate.
            state.candidate_progress = now

            required = (self.confirm_windows if self.strong_threshold is None
                        else self.borderline_confirm_frames)
            observed = (state.candidate_votes if self.strong_threshold is None
                        else len(state.candidate_matches))
            if observed >= required:
                evidence = mean_feature(state.candidate_features, state.candidate_qualities)
                final = self._candidates(state, evidence, now,
                                         state.candidate_features, state.candidate_qualities)
                final_candidate = final[0][0] if final else candidate
                support = (sum(gid == final_candidate for gid in state.candidate_rank_ids)
                           / len(state.candidate_rank_ids)
                           if state.candidate_rank_ids else 0.0)
                final_limit = (self.threshold if self.strong_threshold is None
                               else self.borderline_confirm_threshold)
                separated = self._clear_leader(final)
                strong_alternative = (self.strong_threshold is not None and final
                    and final[0][0] != candidate and final[0][1] <= self.strong_threshold
                    and separated)
                ratio_ok = (True if self.strong_threshold is None
                            else support >= self.borderline_confirm_ratio)
                if strong_alternative:
                    replacement = final[0][0]
                    self._admit_candidate_features(replacement, state, evidence)
                    self._bind(state, replacement, now, 'borderline_reassigned_strong')
                elif separated and ratio_ok and final[0][1] <= final_limit:
                    self._admit_candidate_features(final_candidate, state, evidence)
                    action = ('borderline_confirmed' if final_candidate == candidate
                              else 'borderline_reassigned')
                    self._bind(state, final_candidate, now, action)
                elif (self.strong_threshold is not None and final and not separated
                      and final[0][1] < self.candidate_threshold):
                    self._defer_ambiguous(state, final, now)
                else:
                    max_observed = state.candidate_matches.maxlen
                    if (self.strong_threshold is not None and final
                            and final[0][1] <= self.candidate_threshold
                            and observed < max_observed):
                        # Let close candidates separate over a longer window;
                        # short-lived ambiguity must not create another gallery.
                        state.candidate_id = final[0][0]
                        state.candidate_progress = now
                        self._log(state, 'borderline_extended', None,
                                  candidates=final, support_ratio=support,
                                  confirm_samples=observed)
                        return None
                    details = dict(candidates=final, support_ratio=support,
                                   confirm_samples=observed)
                    self._log(state, 'borderline_rejected', None, **details)
                    state.clear_candidate()
                    self._bind(state, self._new_global_id(state, now), now,
                               'new_after_borderline')
            elif (self.strong_threshold is None and
                    now - state.assignment_started >= self.pending_timeout):
                self._bind(state, self._new_global_id(state, now), now, 'new_after_timeout')
            else:
                self._log(state, 'borderline_pending', None, candidates=distances,
                          confirm_samples=observed)
            return state.global_id

        state.clear_candidate()
        self._bind(state, self._new_global_id(state, now), now, 'new')
        return state.global_id

    def _clear_leader(self, ranked):
        return bool(ranked) and (len(ranked) == 1 or ranked[1][1] - ranked[0][1] >= self.margin)

    def _defer_ambiguous(self, state, ranked, now):
        state.clear_candidate()
        state.ambiguous_at, state.ambiguous_leader = now, None
        self._log(state, 'ambiguous_pending', None, candidates=ranked[:3])

    def _admit_candidate_features(self, global_id, state, evidence):
        if self.match_strategy == 'bidirectional':
            for feature, quality in zip(state.candidate_features, state.candidate_qualities):
                self._add_global_feature(global_id, feature, quality)
        else:
            self._add_global_feature(global_id, evidence,
                                     float(np.mean(state.candidate_qualities)))

    def _ready_to_confirm(self, state, now):
        return now - state.first_seen >= self.delay_seconds and len(state.features) >= self.min_features

    def _expire_candidate(self, state, now):
        if (state.candidate_id is not None and state.candidate_progress is not None
                and now - state.candidate_progress > self.pending_timeout):
            state.clear_candidate()
            state.clear_pending_features()
            state.features.clear()
            state.feature_qualities.clear()
            state.first_seen = now
            state.first_bbox = state.last_bbox
            # Discard stale evidence without extending the assignment deadline.
            # Otherwise repeated short gaps can keep an ambiguous person pending forever.

    def _candidates(self, state, feature, now, features=None, qualities=None):
        occupied = self._occupied_ids(state, now)
        people = list(self.global_tracks.values())
        distances = []
        query = normalize_feature(feature) if feature is not None else None
        if self.match_strategy == 'bidirectional' and features is not None and len(features) >= 2:
            gallery = RepresentativeGallery(features, qualities, limit=12, metric=self.metric)
            for identity in people:
                if identity.global_id in occupied or state.identity_blocked(identity.global_id, now):
                    continue
                if identity.candidate_gallery is None or identity.candidate_gallery.metric != self.metric:
                    identity.candidate_gallery = RepresentativeGallery(identity.features, limit=12, metric=self.metric)
                distance = gallery.distance(identity.candidate_gallery, 'bidirectional')
                if np.isfinite(distance):
                    distances.append((identity.global_id, distance))
        elif query is not None:
            # Keep refills local when one identity acquires a new prototype.
            for start in range(0, len(people), 32):
                block = people[start:start + 32]
                counts = tuple(len(p.prototype_features) for p in block)
                if all(counts):
                    index = self._prototype_blocks.get(start)
                    if index is None or index.counts != counts or index.vectors.shape[1] != query.size:
                        index = self._prototype_blocks[start] = _PrototypeBlock(counts, query.size)
                    scores = index.score(block, query, self.metric, self.match_strategy, self.strong_threshold)
                else:
                    scores = (self._identity_distance(feature, p) for p in block)
                for identity, score in zip(block, scores):
                    gid = identity.global_id
                    if (gid not in occupied and not state.identity_blocked(gid, now)
                            and score is not None and np.isfinite(score)):
                        distances.append((gid, float(score)))
        state.last_candidates = sorted(distances, key=lambda item: (item[1], item[0]))
        return state.last_candidates

    def _revalidate(self, state, feature, quality, now, samples=None, qualities=None):
        distance = self._identity_distance(feature, self.global_tracks[state.global_id])
        if self.match_strategy == 'bidirectional' and samples:
            # A confirmed person may show only ONE known view now. Requiring
            # this short window to cover every historical view would cause
            # false rejection on turns. Query-to-gallery support is sufficient
            # for retention; initial cross-camera binding remains bidirectional.
            distances = feature_distance(samples, self.global_tracks[state.global_id].features, self.metric)
            distance = float(np.average(distances.min(axis=1), weights=qualities))
        reference_distance = None
        reference_ok = False
        if (state.reconnect_probation_entry_bridge
                and state.reconnect_probation_reference is not None):
            values = self._distance_values(
                feature, [state.reconnect_probation_reference])
            if values is not None and len(values):
                reference_distance = float(values[0])
                reference_ok = reference_distance <= self.revalidate_threshold
        if (distance is None or distance > self.revalidate_threshold) and not reference_ok:
            state.mismatch_windows += 1
            self._log(state, 'gallery_frozen', state.global_id, distance=distance,
                      mismatch_windows=state.mismatch_windows)
            state.suspect_features.append(feature)
            state.suspect_qualities.append(quality)
            ranked_window = [(gid, value) for gid, value in
                             self._candidates(state, feature, now)
                             if gid != state.global_id]
            alternative = ranked_window[0] if ranked_window else None
            separated = (alternative is not None and
                (len(ranked_window) == 1 or
                 ranked_window[1][1] - alternative[1] >= self.margin))
            state.mismatch_candidates.append(
                (alternative[0], alternative[1], distance - alternative[1])
                if separated and distance is not None else None)
            if state.mismatch_windows >= self.revalidate_windows:
                current_id = state.global_id
                suspect = mean_feature(state.suspect_features, state.suspect_qualities)
                ranked = [(gid, value) for gid, value in self._candidates(state, suspect, now)
                          if gid != current_id]
                alternative = ranked[0] if ranked else None
                stable = [item for item in state.mismatch_candidates if item is not None]
                stable_id = stable[0][0] if stable else None
                stable_alternative = (
                    len(stable) == self.revalidate_windows and
                    all(item[0] == stable_id for item in stable) and
                    max(item[1] for item in stable) <= self.revalidate_reassign_threshold and
                    min(item[2] for item in stable) >= self.revalidate_reassign_margin)
                aggregate_agrees = (alternative is not None and
                    alternative[0] == stable_id and
                    alternative[1] <= self.revalidate_reassign_threshold and
                    (len(ranked) == 1 or
                     ranked[1][1] - alternative[1] >= self.margin))
                should_reassign = stable_alternative and aggregate_agrees
                if should_reassign:
                    self._restore_reconnect_snapshot(state, current_id)
                    state.blocked_ids.add(current_id)
                    state.global_id = alternative[0]
                    state.last_global_update = now
                    self._add_global_feature(alternative[0], suspect,
                                             float(np.mean(state.suspect_qualities)))
                    self._touch_global_position(alternative[0], state, now)
                    self._log(state, 'revalidate_reassigned', alternative[0],
                              previous_global_id=current_id, distance=distance,
                              alternative_distance=alternative[1])
                elif state.reconnect_probation_source is not None:
                    self._rollback_reconnect(state, current_id, now, distance, ranked)
                else:
                    # Continuous LID evidence is stronger than a moderate pose
                    # distance. Keep the visible identity stable and learn the
                    # new view only inside a conservative adaptation ceiling.
                    if distance is not None and distance <= self.revalidate_adapt_threshold:
                        self._add_global_feature(current_id, suspect,
                            float(np.mean(state.suspect_qualities)), allow_novel=True)
                    self._log(state, 'revalidate_retained', current_id,
                              distance=distance, candidates=ranked[:3])
                state.mismatch_windows = 0
                state.suspect_features = []
                state.suspect_qualities = []
                state.mismatch_candidates = []
            return
        state.mismatch_windows = 0
        state.suspect_features = []
        state.suspect_qualities = []
        state.mismatch_candidates = []
        if state.reconnect_probation_source is not None:
            if self.match_strategy == 'bidirectional' and samples:
                state.reconnect_probation_features.extend(samples)
                state.reconnect_probation_qualities.extend(qualities)
            else:
                state.reconnect_probation_features.append(feature)
                state.reconnect_probation_qualities.append(quality)
            state.reconnect_probation_windows += 1
            if state.reconnect_probation_windows < self.reconnect_probation_windows:
                return
            committed = 0
            for sample, weight in zip(state.reconnect_probation_features,
                                      state.reconnect_probation_qualities):
                committed += bool(self._add_global_feature(
                    state.global_id, sample, weight, allow_novel=True))
            source = state.reconnect_probation_source
            used_entry_reference = state.reconnect_probation_entry_bridge
            self._clear_reconnect_probation(state)
            state.last_global_update = now
            self._log(state, 'reconnect_committed', state.global_id,
                      reconnect_source=source, committed_features=committed,
                      used_entry_reference=used_entry_reference,
                      reference_distance=reference_distance)
            return
        if now - state.last_global_update >= self.feature_update_interval:
            if self.match_strategy == 'bidirectional' and samples:
                for sample, weight in zip(samples, qualities):
                    self._add_global_feature(state.global_id, sample, weight,
                                             allow_novel=True)
            else:
                self._add_global_feature(state.global_id, feature, quality,
                                         allow_novel=True)
            state.last_global_update = now

    def _reset_identity(self, state, blocked_id, now):
        self._restore_reconnect_snapshot(state, blocked_id)
        state.blocked_ids.add(blocked_id)
        state.global_id = None
        state.features.clear()
        state.feature_qualities.clear()
        # Recollect raw observations for reassignment; do not mix identities.
        state.clear_pending_features()
        state.clear_candidate()
        state.assignment_started = None
        state.first_seen = now
        state.first_bbox = state.last_bbox
        state.mismatch_windows = 0
        state.suspect_features = []
        state.suspect_qualities = []
        state.mismatch_candidates = []
        self._clear_reconnect_probation(state)

    def _clear_reconnect_probation(self, state):
        state.reconnect_probation_source = None
        state.reconnect_probation_windows = 0
        state.reconnect_probation_features = []
        state.reconnect_probation_qualities = []
        state.reconnect_probation_reference = None
        state.reconnect_probation_entry_bridge = False
        state.reconnect_previous_camera_state = None
        state.reconnect_previous_last_seen = None

    def _restore_reconnect_snapshot(self, state, global_id):
        if state.reconnect_probation_source is None:
            return
        identity = self.global_tracks.get(global_id)
        if identity is not None:
            previous = state.reconnect_previous_camera_state
            if previous is None:
                identity.camera_states.pop(state.camera_id, None)
            else:
                identity.camera_states[state.camera_id] = dict(previous)
            if state.reconnect_previous_last_seen is not None:
                identity.last_seen = state.reconnect_previous_last_seen
        self._clear_reconnect_probation(state)

    def _rollback_reconnect(self, state, current_id, now, distance, ranked):
        source = state.reconnect_probation_source
        self._restore_reconnect_snapshot(state, current_id)
        state.block_temporarily(current_id, now, self.reconnect_retry_seconds)
        state.global_id = None
        state.assignment_started = now
        state.clear_candidate()
        state.clear_pending_features()
        state.features.clear()
        state.feature_qualities.clear()
        state.first_seen = now
        state.first_bbox = state.last_bbox
        self._log(state, 'reconnect_rolled_back', None,
                  previous_global_id=current_id, reconnect_source=source,
                  distance=distance, candidates=ranked[:3],
                  retry_after=now + self.reconnect_retry_seconds)

    def _confirm_position(self, state, feature, quality, now):
        candidate = state.candidate_id
        short_reconnect = state.candidate_source == 'position_short'
        identity = self.global_tracks.get(candidate)
        if identity is None or self._global_active_in_same_camera(candidate, state, now):
            self._reject_position(state, now)
            return
        distance = self._identity_distance(feature, identity)
        # Require separation from other eligible identities, too.
        alternatives = [distance for gid, distance in self._candidates(state, feature, now)
                        if gid != candidate]
        # Spatial continuity may break a near tie against a duplicate gallery.
        # A substantially better appearance alternative still rejects it.
        # Candidate retrieval may be deliberately wider, but committing a GID
        # always uses the independent strict confirmation threshold.
        threshold = self.reconnect_confirm_threshold
        # The first box of a new local track captures the actual occlusion exit.
        # By the time enough ReID samples are collected the person may already
        # have walked several body widths, so using only the current box throws
        # away the strongest same-camera continuity evidence. A very short,
        # spatially close bridge may also explain why another camera has already
        # created a duplicate gallery that looks slightly better.
        strong_entry_bridge = (
            short_reconnect
            and state.candidate_entry_gap is not None
            and state.candidate_entry_spatial is not None
            and state.candidate_entry_gap <= min(
                .75, self.same_camera_short_reconnect_timeout)
            and state.candidate_entry_spatial <=
                self.same_camera_short_reconnect_distance)
        # Longer or spatially weaker reconnects still cannot override a clearly
        # better appearance identity.
        alternative_ok = (strong_entry_bridge or not alternatives or
                          min(alternatives) + self.same_camera_reconnect_reid_margin
                          >= distance)
        strict_match = distance is not None and distance <= threshold and alternative_ok
        candidate_limit = (self.same_camera_short_reconnect_reid_threshold
                           if short_reconnect else
                           self.same_camera_reconnect_reid_threshold)
        relaxed_limit = min(candidate_limit, threshold + .05)
        relaxed_match = (distance is not None and distance <= relaxed_limit
                         and alternative_ok)
        if relaxed_match:
            state.candidate_progress = now
        state.reconnect_features.append(feature)
        state.reconnect_qualities.append(quality)
        state.reconnect_matches.append(strict_match)
        state.reconnect_relaxed_matches.append(relaxed_match)
        if len(state.reconnect_matches) < self.reconnect_confirm_frames:
            return
        # Use a rolling window so partial crops immediately after an occlusion
        # cannot permanently decide the whole new track. A relaxed spatially
        # supported decision still needs both near-unanimous relaxed evidence
        # and at least half of the window inside the strict threshold.
        recent = state.reconnect_matches[-self.reconnect_confirm_frames:]
        recent_relaxed = state.reconnect_relaxed_matches[-self.reconnect_confirm_frames:]
        support = sum(recent) / len(recent)
        relaxed_support = sum(recent_relaxed) / len(recent_relaxed)
        relaxed_ok = (relaxed_support >= max(.9, self.reconnect_confirm_ratio)
                      and support >= .5)
        recent_features = state.reconnect_features[-self.reconnect_confirm_frames:]
        recent_qualities = state.reconnect_qualities[-self.reconnect_confirm_frames:]
        aggregate = mean_feature(recent_features, recent_qualities)
        aggregate_distance = self._identity_distance(aggregate, identity)
        aggregate_alternatives = [value for gid, value in
                                  self._candidates(state, aggregate, now)
                                  if gid != candidate]
        aggregate_separated = (aggregate_distance is not None and (
            strong_entry_bridge or not aggregate_alternatives or
            min(aggregate_alternatives) + self.same_camera_reconnect_reid_margin
            >= aggregate_distance))
        # Candidate selection and this window use disjoint observations. Let a
        # stable aggregate confirm a spatial predecessor even when every single
        # post-occlusion crop is noisy; probation still protects the gallery.
        aggregate_limit = min(
            candidate_limit,
            threshold + (.18 if strong_entry_bridge else .08))
        aggregate_ok = (aggregate_distance is not None
                        and aggregate_distance <= aggregate_limit
                        and aggregate_separated)
        if (support < self.reconnect_confirm_ratio and not relaxed_ok
                and not aggregate_ok):
            if len(state.reconnect_matches) < self.reconnect_confirm_frames * 3:
                self._log(state, 'position_pending', None,
                          candidate_id=candidate, distance=distance,
                          aggregate_distance=aggregate_distance,
                          support_ratio=support,
                          relaxed_support_ratio=relaxed_support,
                          confirm_samples=len(state.reconnect_matches))
                return
            self._reject_position(
                state, now, distance=distance, support_ratio=support,
                aggregate_distance=aggregate_distance,
                relaxed_support_ratio=relaxed_support,
                confirm_samples=len(state.reconnect_matches))
            return
        # Keep accepted reconnect evidence quarantined. Only clean windows after
        # binding may commit it; a failed probation can therefore roll back
        # without having polluted the global gallery.
        self._bind(state, candidate, now,
                   'position_short_confirmed' if short_reconnect else 'position_confirmed')

    def _reject_position(self, state, now, **details):
        rejected = state.candidate_id
        state.block_temporarily(rejected, now, self.reconnect_retry_seconds)
        state.clear_candidate()
        state.clear_pending_features()
        state.features.clear()
        state.feature_qualities.clear()
        state.first_seen = now
        state.first_bbox = state.last_bbox
        state.assignment_started = now
        # Resume appearance confirmation: a different existing GID may be correct.
        self._log(state, 'position_rejected', rejected,
                  retry_after=now + self.reconnect_retry_seconds, **details)

    def _same_camera_reconnect_id(self, state, now):
        if not self.same_camera_reconnect or state.first_bbox is None:
            return None
        candidates = []
        occupied = self._occupied_ids(state, now, include_candidates=False)
        query = mean_feature(state.features, state.feature_qualities)
        for gid, identity in self.global_tracks.items():
            if gid in occupied or state.identity_blocked(gid, now):
                continue
            previous = identity.camera_states.get(state.camera_id)
            if previous is None:
                continue
            age = state.first_seen - previous['time']
            if not 0 <= age <= self.same_camera_reconnect_timeout:
                continue
            distance = bbox_center_distance_ratio(state.first_bbox, previous['bbox'])
            overlap = bbox_iou(state.first_bbox, previous['bbox'])
            if (distance <= self.same_camera_reconnect_distance or
                    (overlap > 0 and overlap >= self.same_camera_reconnect_min_iou)):
                appearance = self._identity_distance(query, identity)
                if appearance is not None and appearance <= self.same_camera_reconnect_reid_threshold:
                    candidates.append((appearance, distance - .5*overlap + .01*age,
                                       gid, age, distance))
        candidates.sort()
        if not candidates or (len(candidates) > 1 and
                candidates[1][0]-candidates[0][0] < self.same_camera_reconnect_reid_margin):
            return None
        appearance, spatial_score, gid, age, distance = candidates[0]
        score = (appearance, spatial_score)
        if not self._reserve_position_candidate(state, gid, score, now):
            return None
        state.candidate_entry_gap = age
        state.candidate_entry_spatial = distance
        return gid, score

    def _short_same_camera_reconnect_id(self, state, now):
        """Use the last local-track position for a brief detector occlusion.

        Global camera positions intentionally freeze when appearance becomes
        suspicious.  The continuously owned local track still provides useful
        last-position evidence for a short occlusion, without relaxing long-term
        reconnect rules.
        """
        if (not self.same_camera_reconnect or state.first_bbox is None
                or self.same_camera_short_reconnect_timeout <= 0):
            return None
        query = mean_feature(state.features, state.feature_qualities)
        candidates = {}
        occupied = self._occupied_ids(state, now, include_candidates=False)
        for previous in self.local_tracks.values():
            gid = previous.global_id
            if (previous is state or previous.camera_id != state.camera_id
                    or gid is None or state.identity_blocked(gid, now)
                    or previous.last_bbox is None
                    or gid in occupied):
                continue
            age = state.first_seen - previous.last_seen
            if not 0 <= age <= self.same_camera_short_reconnect_timeout:
                continue
            # Raw local-track position is trusted only after the predecessor
            # has been continuously observed long enough to be established.
            # This prevents a brief, nearby false track from overriding the
            # better appearance match of another identity.
            established_duration = previous.last_seen - previous.first_seen
            established_samples = max(
                self.reconnect_confirm_frames * 2, self.min_features * 3)
            established_by_features = (
                len(previous.features) >= established_samples and
                previous.mean_quality() >= self.anchor_min_confidence)
            if (established_duration < self.same_camera_conflict_continuity
                    and not established_by_features):
                continue
            spatial = bbox_center_distance_ratio(state.first_bbox, previous.last_bbox)
            overlap = bbox_iou(state.first_bbox, previous.last_bbox)
            if not (spatial <= self.same_camera_short_reconnect_distance
                    or (overlap > 0 and overlap >= self.same_camera_reconnect_min_iou)):
                continue
            appearance = self._identity_distance(query, self.global_tracks[gid])
            if (appearance is None
                    or appearance > self.same_camera_short_reconnect_reid_threshold):
                continue
            score = (appearance, spatial - .5 * overlap + .01 * age,
                     gid, age, spatial)
            if gid not in candidates or score < candidates[gid]:
                candidates[gid] = score
        ranked = sorted(candidates.values())
        if not ranked or (len(ranked) > 1 and
                ranked[1][0] - ranked[0][0] < self.same_camera_reconnect_reid_margin):
            return None
        appearance, spatial_score, gid, age, spatial = ranked[0]
        score = (appearance, spatial_score)
        if not self._reserve_position_candidate(state, gid, score, now):
            return None
        state.candidate_entry_gap = age
        state.candidate_entry_spatial = spatial
        return gid, score

    def _reserve_position_candidate(self, state, global_id, score, now):
        """Resolve competing positional proposals without detector-order bias."""
        for other in self.local_tracks.values():
            if (other is state or other.camera_id != state.camera_id
                    or other.candidate_id != global_id
                    or other.local_id not in self._frame_local_ids):
                continue
            previous_score = other.candidate_score
            if previous_score is None:
                return False
            appearance_better = (
                score[0] + self.same_camera_reconnect_reid_margin < previous_score[0])
            near_appearance = (
                abs(score[0] - previous_score[0]) <= self.same_camera_reconnect_reid_margin)
            spatial_better = score[1] + .10 < previous_score[1]
            if not (appearance_better or (near_appearance and spatial_better)):
                return False
            displaced = other.candidate_id
            other.clear_candidate()
            self._log(other, 'position_candidate_displaced', displaced,
                      replacement_local_id=state.local_id,
                      previous_score=previous_score, replacement_score=score)
        return True

    def _occupied_ids(self, state, now, include_candidates=True):
        occupied = set()
        for other in self.local_tracks.values():
            if other is state or other.camera_id != state.camera_id:
                continue
            if self._frame_camera == state.camera_id:
                visible = other.local_id in self._frame_local_ids
            else:
                visible = abs(now - other.last_seen) <= self.active_timeout
            if visible:
                occupied.add(other.global_id)
                if include_candidates:
                    self._expire_candidate(other, now)
                    occupied.add(other.candidate_id)
        return occupied

    def _global_active_in_same_camera(self, global_id, state, now):
        return global_id in self._occupied_ids(state, now)

    def _distance_values(self, query, gallery):
        fn = euclidean_distance if self.metric == 'euclidean' else cosine_distance
        return fn(query, gallery)

    def _identity_distance(self, query, identity, query_features=None, qualities=None):
        if (self.match_strategy == 'bidirectional' and query_features is not None
                and len(query_features) >= 2 and identity.features):
            query_gallery = RepresentativeGallery(
                list(query_features), list(qualities) if qualities is not None else None,
                                                   limit=12, metric=self.metric)
            identity_gallery = RepresentativeGallery(identity.features,
                                                      identity.feature_qualities,
                                                      limit=12, metric=self.metric)
            return query_gallery.distance(identity_gallery, 'bidirectional')
        mode = 'adaptive' if self.match_strategy == 'bidirectional' else self.match_strategy
        return self._distance(query, identity.match_features, identity.match_qualities,
                              topk=1 if identity.prototype_features else None,
                              match_mode=mode)

    def _distance(self, query, gallery, qualities=None, topk=None, match_mode=None):
        distances = self._distance_values(query, gallery)
        if distances is None or not len(distances):
            return None
        mode = self.match_strategy if match_mode is None else match_mode
        if mode == 'bidirectional':
            mode = 'adaptive'
        effective_topk = self.topk if topk is None else max(1, int(topk))
        topk_distance = float(np.mean(np.sort(distances)[:effective_topk]))
        if mode == 'topk':
            return topk_distance
        centroid = mean_feature(gallery, qualities)
        if centroid is None:
            return None
        if self.metric == 'euclidean':
            centroid_distance = float(np.linalg.norm(normalize_feature(query) - centroid))
        else:
            centroid_distance = float(1.0 - np.dot(normalize_feature(query), centroid))
        if mode == 'centroid':
            return centroid_distance
        if mode == 'adaptive' and self.strong_threshold is not None and topk_distance <= self.strong_threshold:
            return topk_distance
        return max(topk_distance, centroid_distance)

    def _new_global_id(self, state, now):
        gid = self.next_global_id
        self.next_global_id += 1
        self.global_tracks[gid] = GlobalIdentity(
            gid, self.gallery_size, self.anchor_size, now,
            self.prototype_count, self.prototype_merge_threshold)
        feature = mean_feature(state.features, state.feature_qualities)
        if feature is not None:
            if self.match_strategy == 'bidirectional':
                for sample, quality in zip(state.features, state.feature_qualities):
                    self._add_global_feature(gid, sample, quality, force_anchor=True)
            else:
                self._add_global_feature(gid, feature, state.mean_quality(), force_anchor=True)
                # A track can turn before its first GID is confirmed. Preserve
                # consistent views of that person without admitting isolated crops.
                if self.prototype_count > 1 and len(state.features) >= 2 * self.aggregate_frames:
                    samples, weights = list(state.features), list(state.feature_qualities)
                    for end in range(self.aggregate_frames, len(samples) + 1, self.aggregate_frames):
                        window = slice(end - self.aggregate_frames, end)
                        view = mean_feature(samples[window], weights[window])
                        if view is not None:
                            distances = cosine_distance(view, self.global_tracks[gid].prototype_features)
                            if float(np.min(distances)) > self.prototype_merge_threshold:
                                self._add_global_feature(gid, view, float(np.mean(weights[window])))
        return gid

    def _bind(self, state, global_id, now, action):
        details = dict(candidates=state.last_candidates[:3], confirm_windows=state.candidate_votes,
                       candidate_id=state.candidate_id)
        reconnect_source = state.candidate_source if action in (
            'position_confirmed', 'position_short_confirmed') else None
        if reconnect_source is not None:
            identity = self.global_tracks[global_id]
            previous = identity.camera_states.get(state.camera_id)
            state.reconnect_probation_source = reconnect_source
            state.reconnect_probation_windows = 0
            state.reconnect_probation_features = []
            state.reconnect_probation_qualities = []
            state.reconnect_probation_reference = mean_feature(
                state.reconnect_features, state.reconnect_qualities)
            state.reconnect_probation_entry_bridge = (
                reconnect_source == 'position_short'
                and state.candidate_entry_gap is not None
                and state.candidate_entry_spatial is not None
                and state.candidate_entry_gap <= min(
                    .75, self.same_camera_short_reconnect_timeout)
                and state.candidate_entry_spatial <=
                    self.same_camera_short_reconnect_distance)
            state.reconnect_previous_camera_state = (
                None if previous is None else dict(previous))
            state.reconnect_previous_last_seen = identity.last_seen
        else:
            self._clear_reconnect_probation(state)
        state.global_id = global_id
        state.last_global_update = now
        state.ambiguous_at = state.ambiguous_leader = None
        state.clear_candidate()
        state.clear_pending_features()
        state.assignment_started = None
        self._touch_global_position(global_id, state, now)
        self._log(state, action, global_id, **details)

    def _add_global_feature(self, global_id, feature, quality, force_anchor=False,
                            allow_novel=False):
        if feature is None:
            return False
        feature = normalize_feature(feature)
        if feature is None:
            return False
        identity = self.global_tracks[global_id]
        prototype_updated = False
        if identity.features:
            update_distance = self._identity_distance(feature, identity)
            distances = self._distance_values(feature, identity.features)
            nearest = float(np.min(distances))
            if (not force_anchor and not allow_novel and
                    (update_distance is None or update_distance > self.feature_update_max_distance)):
                return False
            identity.update_prototypes(feature, quality)
            prototype_updated = True
            if nearest < self.feature_min_novelty:
                return True
        if (force_anchor or quality >= self.anchor_min_confidence) and len(identity.anchor_features) < identity.anchor_size:
            identity.anchor_features.append(feature.copy())
            identity.anchor_qualities.append(float(quality))
        else:
            identity.recent_features.append(feature.copy())
            identity.recent_qualities.append(float(quality))
        if not prototype_updated:
            identity.update_prototypes(feature, quality)
        identity.candidate_gallery = None
        return True

    def _touch_global_position(self, global_id, state, now):
        if state.last_bbox is None:
            return
        identity = self.global_tracks[global_id]
        identity.last_seen = max(identity.last_seen, now)
        previous = identity.camera_states.get(state.camera_id)
        if previous is None or now >= previous['time']:
            identity.camera_states[state.camera_id] = {'bbox': state.last_bbox, 'time': now}

    def cleanup(self, now):
        for key, state in list(self.local_tracks.items()):
            if now - state.last_seen > self.stale_timeout:
                if state.global_id is not None:
                    self._restore_reconnect_snapshot(state, state.global_id)
                del self.local_tracks[key]

    def _log(self, state, action, global_id, **details):
        if self.decision_log is not None:
            self.decision_log(dict(camera_id=state.camera_id, local_id=state.local_id,
                timestamp=state.last_seen, action=action, global_id=global_id,
                strategy=self.match_strategy, threshold=self.threshold,
                candidate_threshold=self.candidate_threshold, margin=self.margin, **details))
        if action not in ('reid_pending', 'ambiguous_pending', 'borderline_pending', 'borderline_extended',
                          'position_pending', 'retry_cooldown'):
            print('[GlobalReID] camera={} local={} action={} assigned_gid={}'.format(
                state.camera_id, state.local_id, action, global_id))
