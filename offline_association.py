"""Deterministic offline ReID association, with no neural-model dependencies.

Track keys are (camera_id, local_id). Inclusive frame spans use each camera's
own timeline; overlapping spans in different cameras are intentionally allowed.
"""

from dataclasses import dataclass, field
import heapq

import numpy as np


def as_numpy(features):
    """Accept NumPy arrays and detached CPU/GPU torch tensors without importing torch."""
    if hasattr(features, 'detach'):
        features = features.detach().cpu().numpy()
    return np.asarray(features, dtype=np.float64)


def feature_distance(a, b, metric='cosine'):
    """Cosine or ordinary Euclidean distance on L2-normalized embeddings.

    Invalid or zero embeddings have infinite distance under either metric.
    """
    a, b = as_numpy(a), as_numpy(b)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError('Features must be matrices with matching dimensions.')
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    valid_a = np.isfinite(a).all(1) & np.isfinite(a_norm[:, 0]) & (a_norm[:, 0] > 1e-12)
    valid_b = np.isfinite(b).all(1) & np.isfinite(b_norm[:, 0]) & (b_norm[:, 0] > 1e-12)
    a = np.where(valid_a[:, None], a, 0) / np.where(valid_a[:, None], a_norm, 1)
    b = np.where(valid_b[:, None], b, 0) / np.where(valid_b[:, None], b_norm, 1)
    if metric == 'cosine':
        distances = np.clip(1.0 - a @ b.T, 0.0, 2.0)
    elif metric == 'euclidean':
        distances = np.sqrt(np.maximum(
            np.square(a).sum(1)[:, None] + np.square(b).sum(1)[None, :] - 2 * a @ b.T,
            0.0,
        ))
    else:
        raise ValueError('Unknown distance metric: {}'.format(metric))
    distances[~(valid_a[:, None] & valid_b[None, :])] = np.inf
    return distances


@dataclass
class Tracklet:
    key: tuple
    output_id: int
    start: int
    end: int
    features: object
    qualities: object = None


class RepresentativeGallery:
    """Bounded appearance representatives with confidence-weighted support.

Farthest-point selection keeps diverse appearances. Discarded representatives'
weights transfer to their nearest retained representative, including on merge.
"""

    def __init__(self, features, qualities=None, limit=32, metric='cosine'):
        if limit < 1:
            raise ValueError('Gallery size must be positive.')
        if metric not in ('cosine', 'euclidean'):
            raise ValueError('Unknown distance metric: {}'.format(metric))
        features = as_numpy(features)
        if features.size == 0:
            features = np.empty((0, 0)) if features.ndim != 2 else features
        if features.ndim != 2:
            raise ValueError('Features must have shape [N, feature_dim].')
        weights = np.ones(len(features)) if qualities is None else as_numpy(qualities)
        if weights.shape != (len(features),):
            raise ValueError('One quality weight is required per feature.')
        valid = np.isfinite(features).all(axis=1) & np.isfinite(weights) & (weights > 0)
        norms = np.linalg.norm(features, axis=1)
        valid &= np.isfinite(norms) & (norms > 1e-12)
        self.features = features[valid].copy()
        self.weights = weights[valid].copy()
        self.sample_count = len(self.features)
        self.limit, self.metric = limit, metric
        self._bound()

    def _bound(self):
        self._unit_features = None
        self._weighted_mean = None
        if len(self.features) <= self.limit:
            return
        selected = [int(np.argmax(self.weights))]
        nearest = feature_distance(self.features, self.features[selected], self.metric)[:, 0]
        while len(selected) < self.limit:
            priority = nearest * self.weights
            priority[selected] = -1
            idx = int(np.argmax(priority))
            if priority[idx] <= 1e-12:
                break
            selected.append(idx)
            nearest = np.minimum(
                nearest, feature_distance(self.features, self.features[[idx]], self.metric)[:, 0]
            )
        distances = feature_distance(self.features, self.features[selected], self.metric)
        assignments = distances.argmin(axis=1)
        self.weights = np.bincount(assignments, weights=self.weights, minlength=len(selected))
        self.features = self.features[selected].copy()

    def distance(self, other, strategy='pairwise'):
        if self.metric != other.metric:
            raise ValueError('Cannot compare galleries with different metrics.')
        if strategy not in ('pairwise', 'bidirectional'):
            raise ValueError('Unknown gallery matching strategy: {}'.format(strategy))
        if not len(self.features) or not len(other.features):
            return float('inf')
        for gallery in (self, other):
            if gallery._unit_features is None:
                gallery._unit_features = gallery.features / np.linalg.norm(
                    gallery.features, axis=1, keepdims=True)
                gallery._weighted_mean = np.average(
                    gallery._unit_features, axis=0, weights=gallery.weights)
        if strategy == 'pairwise' and self.metric == 'cosine':
            # The weighted mean of all pairwise dot products factorizes exactly.
            return float(np.clip(1 - self._weighted_mean @ other._weighted_mean, 0, 2))
        distances = np.clip(1 - self._unit_features @ other._unit_features.T, 0, 2)
        if self.metric == 'euclidean':
            distances = np.sqrt(2 * distances)
        if strategy == 'bidirectional':
            # Every retained view needs support in the other tracklet. An
            # isolated lucky sample pair cannot dominate both directions.
            return float(.5 * (np.average(distances.min(axis=1), weights=self.weights)
                               + np.average(distances.min(axis=0), weights=other.weights)))
        weights = np.outer(self.weights / self.weights.sum(), other.weights / other.weights.sum())
        return float(np.sum(distances * weights))

    def merge(self, other):
        if self.metric != other.metric:
            raise ValueError('Cannot merge galleries with different metrics.')
        if not len(other.features):
            return
        if not len(self.features):
            self.features, self.weights = other.features.copy(), other.weights.copy()
        else:
            self.features = np.concatenate((self.features, other.features))
            self.weights = np.concatenate((self.weights, other.weights))
        self.sample_count += other.sample_count
        self._bound()


@dataclass
class FusionGroup:
    gallery: RepresentativeGallery
    eligible: bool
    members: list = field(default_factory=list)

    def conflicts(self, tracklet):
        return any(
            member.key[0] == tracklet.key[0] and max(member.start, tracklet.start) <= min(member.end, tracklet.end)
            for member in self.members
        )

    def overlaps(self, other):
        return any(self.conflicts(member) for member in other.members)


def fuse_tracklets(tracklets, threshold=0.2, margin=0.05, min_frames=10,
                   gallery_size=32, metric='cosine', match_strategy='pairwise', decision_log=None):
    """Return tuple-key -> global ID and groups, retaining every input tracklet.

Merge the strongest compatible gallery pair first. For each endpoint, reject
close rivals that could not coexist in the proposed identity. Short/invalid
tracks keep their own ID. A merged group uses its smallest numeric output ID.
"""
    if not np.isfinite(threshold) or threshold < 0 or not np.isfinite(margin) or margin < 0:
        raise ValueError('ReID threshold and margin must be finite and nonnegative.')
    if min_frames < 1 or gallery_size < 1:
        raise ValueError('Minimum frames and gallery size must be positive.')
    if metric not in ('cosine', 'euclidean'):
        raise ValueError('Unknown distance metric: {}'.format(metric))
    if match_strategy not in ('pairwise', 'bidirectional'):
        raise ValueError('Unknown gallery matching strategy: {}'.format(match_strategy))
    tracks = sorted(tracklets, key=lambda item: item.key)
    active, samples, output_ids = {}, {}, set()
    for i, tracklet in enumerate(tracks):
        if tracklet.key in samples or tracklet.output_id in output_ids:
            raise ValueError('Tracklet keys and numeric output IDs must be unique.')
        if tracklet.end < tracklet.start:
            raise ValueError('Tracklet end precedes its start.')
        output_ids.add(tracklet.output_id)
        gallery = RepresentativeGallery(tracklet.features, tracklet.qualities, gallery_size, metric)
        active[i] = FusionGroup(gallery, gallery.sample_count >= min_frames, [tracklet])
        samples[tracklet.key] = gallery.sample_count

    # Only pairs close enough to merge or to veto a rival need to be retained.
    neighbors = {i: {} for i in active}
    edges = []

    def compare(a, b):
        left, right = active[a], active[b]
        if left.overlaps(right):
            return
        distance = left.gallery.distance(right.gallery, match_strategy)
        if distance < threshold + margin:
            neighbors[a][b] = neighbors[b][a] = distance
            if distance < threshold:
                heapq.heappush(edges, (distance, min(a, b), max(a, b)))

    def ambiguous(a, b, distance):
        if margin == 0:
            return False
        combined = None
        for source, target in ((a, b), (b, a)):
            for rival, score in neighbors[source].items():
                if rival == target or score >= distance + margin:
                    continue
                if active[rival].overlaps(active[target]):
                    return True
                if neighbors[target].get(rival, float('inf')) < threshold:
                    continue
                # Two viewpoints can both support an intermediate pose. Only
                # treat them as rivals if the merged gallery cannot explain both.
                if combined is None:
                    left = active[a].gallery
                    combined = RepresentativeGallery(left.features, left.weights, gallery_size, metric)
                    combined.merge(active[b].gallery)
                if combined.distance(active[rival].gallery, match_strategy) >= threshold:
                    return True
        return False

    eligible = [i for i in active if active[i].eligible]
    for pos, i in enumerate(eligible):
        for j in eligible[:pos]:
            compare(j, i)
    evidence = {}
    if decision_log is not None:
        for i, row in neighbors.items():
            evidence[tracks[i].key] = [
                {'global_id': tracks[j].output_id, 'distance': score}
                for j, score in heapq.nsmallest(3, row.items(), key=lambda item: item[1])]
    next_group = len(tracks)
    while edges:
        before = len(active)
        deferred = []
        while edges:
            distance, a, b = heapq.heappop(edges)
            if a not in active or b not in active:
                continue
            if ambiguous(a, b, distance):
                deferred.append((distance, a, b))
                continue
            left, right = active.pop(a), active.pop(b)
            for old in (a, b):
                for other in neighbors.pop(old):
                    if other in active:
                        neighbors[other].pop(old)
            left.gallery.merge(right.gallery)
            left.members.extend(right.members)
            neighbors[next_group] = {}
            active[next_group] = left
            for other in active:
                if other != next_group and active[other].eligible:
                    compare(other, next_group)
            next_group += 1
        if len(active) == before:
            break
        # A rival may itself have joined a different, incompatible group.
        edges = [edge for edge in deferred if edge[1] in active and edge[2] in active]
        heapq.heapify(edges)

    mapping, groups = {}, {}
    for group in active.values():
        gid = min(t.output_id for t in group.members)
        groups[gid] = group
        for t in group.members:
            mapping[t.key] = gid
    if decision_log is not None:
        for t in tracks:
            gid = mapping[t.key]
            decision_log({'camera_id': t.key[0], 'local_id': t.key[1], 'global_id': gid,
                          'action': 'match' if t.output_id != gid else 'new',
                          'strategy': match_strategy, 'threshold': threshold, 'margin': margin,
                          'samples': samples[t.key], 'candidates': evidence[t.key]})
    return mapping, groups
