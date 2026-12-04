"""Decode multi-view video, run one tracker and render ordinary Web artifacts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

from demo_stream import draw_global_track
from web.identity_status import PublishedIdentityNumbers
from web.jobs import write_json
from web.media import MP4Writer, VideoReader
from web.pipeline import (
    COMPOSITE_TILE_SIZES, create_composite_video, fit_output_frame,
    output_dimensions, probe_video,
)


def read_external_frame(reader):
    ok, frame = reader.read()
    return (reader.timestamp, frame) if ok else None


def run_external_offline(spec, engine, reporter, *, prefetch=None):
    directory = Path(spec['directory'])
    sources = spec['sources']
    metadata = [probe_video(path) for path in sources]
    counts = [0] * len(sources)
    total = sum(camera['frames'] for camera in metadata)
    tolerance = .5 / max(camera['fps'] for camera in metadata) + 1e-6
    record_paths = [directory / f'external-{view}.jsonl' for view in range(len(sources))]
    observations = Counter()
    visible_identities = set()
    confirmed = set()
    version = spec['options'].get('tracking_version')
    if prefetch is None:
        prefetch = version == 'crossmot_original'
    published = PublishedIdentityNumbers() if version == 'gmt' else None
    decode_seconds = preview_seconds = 0.
    profile = spec['options'].get('offline_output_size', '1080p')
    reporter.emit(force=True, total_frames=total or None, offline_workers=1,
                  message='正在对齐各路画面并运行多摄像头追踪。')
    try:
        with ExitStack() as stack:
            readers, logs = [], []
            for source, path in zip(sources, record_paths):
                reader = VideoReader(source)
                stack.callback(reader.release)
                readers.append(reader)
                logs.append(stack.enter_context(path.open('w', encoding='utf-8')))

            decoder = stack.enter_context(ThreadPoolExecutor(max_workers=1)) if prefetch else None
            upcoming = [decoder.submit(read_external_frame, reader) for reader in readers] if decoder else []
            pending = [None] * len(readers)
            ended = [False] * len(readers)
            while True:
                reporter.check()
                start_decode = perf_counter()
                for view, reader in enumerate(readers):
                    if pending[view] is not None or ended[view]:
                        continue
                    item = upcoming[view].result() if decoder is not None else read_external_frame(reader)
                    pending[view] = item
                    if item is None:
                        ended[view] = True
                decode_seconds += perf_counter() - start_decode
                if all(ended):
                    break
                earliest = min(item[0] for item in pending if item is not None)
                batch = [item if item is not None and item[0] <= earliest + tolerance else None
                         for item in pending]
                for view, item in enumerate(batch):
                    if item is not None:
                        pending[view] = None
                        if decoder is not None:
                            upcoming[view] = decoder.submit(read_external_frame, readers[view])
                frames = [None if item is None else item[1] for item in batch]
                tracks = engine.update(frames)
                drawable_counts = Counter(track['global_id'] for group in tracks for track in group)
                raw_gids = getattr(engine, 'observation_gids', None)
                # GMT decides short-track eligibility on observations before
                # postprocessing. Geometry clipping only controls drawable rows.
                batch_counts = drawable_counts if raw_gids is None else Counter(raw_gids)
                observations.update(batch_counts)
                visible_identities.update(drawable_counts)
                ready = {identity for identity in batch_counts if identity not in confirmed and
                         identity in visible_identities and observations[identity] >= engine.min_observations}
                confirmed.update(ready)
                if published is not None:
                    published.confirm(ready)
                start_preview = perf_counter()
                for view, item in enumerate(batch):
                    if item is None:
                        continue
                    timestamp, frame = item
                    frame_number = counts[view]
                    logs[view].write(json.dumps({'frame': frame_number, 'timestamp': timestamp,
                                                 'tracks': tracks[view]}) + '\n')
                    preview_due = reporter.preview_due(view)
                    if preview_due:
                        for track in tracks[view]:
                            identity = track['global_id']
                            gid = published.get(identity) if published is not None else (
                                identity if identity in confirmed else None)
                            draw_global_track(frame, tuple(map(round, track['bbox'])), gid, show_pending=True)
                    counts[view] += 1
                    reporter.state['cameras'][view]['status'] = 'running'
                    reporter.preview(view, frame, counts[view], len(tracks[view]), skip_image=not preview_due)
                preview_seconds += perf_counter() - start_preview
                if version in ('gmt', 'crossmot_original') and engine.diagnostics is not None:
                    reporter.state['tracking_diagnostics'] = {**engine.diagnostics,
                        'video_decode_seconds': decode_seconds, 'web_preview_and_log_seconds': preview_seconds,
                        'published_ids': len(confirmed)}
                reporter.emit(processed_frames=sum(counts), identity_count=len(confirmed),
                              progress=min(69., 69 * sum(counts) / total) if total else None)

        for view, (count, camera) in enumerate(zip(counts, metadata)):
            if not count or (camera['frames'] and camera['frames'] != count):
                raise ValueError(f'摄像头 {view + 1} 的视频帧数不完整，无法输出结果。')

        visible_counts = {identity: observations[identity] for identity in visible_identities}
        publish_offline(spec, reporter, record_paths, metadata, counts, visible_counts,
                        engine.min_observations, profile, published)
    finally:
        for path in record_paths:
            path.unlink(missing_ok=True)


def publish_offline(spec, reporter, paths, metadata, counts, observations, minimum, profile, published=None):
    directory = Path(spec['directory'])
    artifacts = directory / 'artifacts'
    video_paths = [directory / f'external-render-{view}.mp4' for view in range(len(paths))]
    composite_path = directory / 'external-composite.mp4'
    tracks_path = directory / 'external-tracks.tmp'
    registry = {}
    identities = {gid for gid, count in observations.items() if count >= minimum}
    if published is not None:
        published.confirm(identities - published.numbers.keys())
    rendered = 0
    total = sum(counts)
    reporter.emit(force=True, processed_frames=total, identity_count=len(identities),
                  progress=70, message='正在输出标注视频和轨迹。')
    try:
        with tracks_path.open('w', encoding='utf-8') as log:
            for view, (path, video) in enumerate(zip(paths, video_paths)):
                reporter.check()
                reader = VideoReader(spec['sources'][view])
                writer = None
                completed = False
                reporter.state['cameras'][view]['status'] = 'rendering'
                try:
                    with path.open(encoding='utf-8') as records:
                        for line in records:
                            reporter.check()
                            record = json.loads(line)
                            frame_index, timestamp = record['frame'], record['timestamp']
                            ok, frame = reader.read()
                            if not ok or frame_index != reader.count - 1:
                                raise RuntimeError('二次解码的帧与追踪结果不一致。')
                            visible = 0
                            for track in record['tracks']:
                                model_gid = track['global_id']
                                if model_gid not in identities:
                                    continue
                                gid = published.get(model_gid) if published is not None else model_gid
                                key = (view, track['local_id'])
                                entry = registry.setdefault(key, {
                                    'camera_id': view, 'local_id': track['local_id'], 'global_id': gid,
                                    'start_frame': frame_index, 'reid_samples': 0,
                                })
                                entry['end_frame'] = frame_index
                                draw_global_track(frame, tuple(map(round, track['bbox'])), gid)
                                fields = ({**track, 'global_id': gid, 'model_global_id': model_gid}
                                          if published is not None else track)
                                if published is not None:
                                    entry['model_global_id'] = model_gid
                                log.write(json.dumps({'camera_id': view, 'frame': frame_index,
                                                      'timestamp': timestamp, **fields}) + '\n')
                                visible += 1
                            image = fit_output_frame(frame, profile)
                            if writer is None:
                                writer = MP4Writer(video, metadata[view]['fps'], image.shape)
                            writer.write(image, timestamp)
                            rendered += 1
                            reporter.preview(view, image, frame_index + 1, visible, status='rendering',
                                             force=frame_index + 1 == counts[view])
                            reporter.emit(progress=70 + 28 * rendered / total)
                    if reader.count != counts[view] or reader.read()[0]:
                        raise RuntimeError('二次解码的帧数与追踪结果不一致。')
                    completed = True
                finally:
                    reader.release()
                    if writer is not None:
                        writer.close(verify=completed, end_time=reader.end_time if completed else None)
                reporter.state['cameras'][view]['status'] = 'completed'

        composite_rate = max(camera['fps'] for camera in metadata)
        composite_frames = create_composite_video(video_paths, composite_path, reporter.check, profile, composite_rate)
        if not max(counts) <= composite_frames <= sum(counts):
            raise RuntimeError('合成视频帧数与各路结果不一致。')
        tile_width, tile_height = COMPOSITE_TILE_SIZES[profile]
        cameras = []
        for view, (name, camera) in enumerate(zip(spec['names'], metadata)):
            width, height = output_dimensions(camera, profile)
            cameras.append({'camera_id': view, 'source': name, **camera, 'frames': counts[view],
                            'output_width': width, 'output_height': height})
        reporter.check()
        for view, path in enumerate(video_paths):
            path.replace(artifacts / f'camera-{view + 1}.mp4')
        composite_path.replace(artifacts / 'tracking.mp4')
        tracks_path.replace(artifacts / 'tracks.jsonl')
        write_json(artifacts / 'id_mapping.json', {
            'frame_index_base': 0, 'bbox_coordinate_space': 'source', 'output_profile': profile,
            'tracking_version': spec['options']['tracking_version'], 'cameras': cameras,
            'tracks': list(registry.values()),
            'composite': {'name': 'tracking.mp4', 'fps': composite_rate, 'timing_mode': 'media_time', 'tile_width': tile_width,
                          'tile_height': tile_height, 'frames': composite_frames},
        })
        if minimum and observations and not identities:
            reporter.state['result_note'] = (
                f'视频已输出。候选身份均未达到 GMT 的 {minimum} 次检测门槛，正式轨迹为空。')
    finally:
        for path in [*video_paths, composite_path, tracks_path]:
            path.unlink(missing_ok=True)
