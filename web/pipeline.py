"""复用项目检测、Deep SORT 与身份融合逻辑的 Web 推理流程。"""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import threading
import time

import cv2
import numpy as np

from demo import prepare_detections
from demo_stream import (
    CameraTracker,
    LatestFrameReader,
    compose_grid,
    configure_ffmpeg_low_latency,
    draw_global_track,
    parse_args,
    reid_feature_quality,
)
from deep_sort import nn_matching
from deep_sort.tracker import Tracker
from global_identity import GlobalIDManager
from offline_association import Tracklet, fuse_tracklets
from web.media import VideoReader, MP4Writer, LivePublisher, aligned_frames


OUTPUT_LIMITS = {
    '720p': (1280, 720),
    '1080p': (1920, 1080),
    '1440p': (2560, 1440),
    'source': None,
}

COMPOSITE_TILE_SIZES = {
    '720p': (640, 360),
    '1080p': (960, 540),
    '1440p': (1280, 720),
    # Per-camera files retain source pixels. Keep a multi-camera grid bounded
    # because source-sized tiles can turn a four-camera overview into 8K.
    'source': (1280, 720),
}


def fit_output_frame(frame, profile):
    """Limit only the published video size; tracking keeps source pixels."""
    limit = OUTPUT_LIMITS[profile]
    if limit is None:
        return frame
    max_width, max_height = limit
    height, width = frame.shape[:2]
    scale = min(1., max_width / width, max_height / height)
    if scale >= 1:
        return frame
    return cv2.resize(
        frame,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA)


def output_dimensions(metadata, profile):
    """Return the encoded dimensions, including MP4Writer's even padding."""
    width, height = metadata['width'], metadata['height']
    limit = OUTPUT_LIMITS[profile]
    if limit is not None:
        scale = min(1., limit[0] / width, limit[1] / height)
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
    return width + width % 2, height + height % 2


def build_stream_args(sources, options):
    """Translate validated Web options to the same CLI arguments as demo_stream."""
    values = [
        ('--detector-score', options['confidence']),
        ('--detector-imgsz', options['detector_imgsz']),
        ('--encoder-batch-size', options['batch_size']),
        ('--deep-sort-max-cosine-distance', options['deep_sort_max_cosine_distance']),
        ('--tracker-max-age', options['tracker_max_age']),
        ('--tracker-max-age-seconds', options['tracker_max_age_seconds']),
        ('--post-nms', 'nms'),
        ('--nms-max-overlap', options['nms_max_overlap']),
        ('--tracker-new-track-min-confidence', options['tracker_new_track_min_confidence']),
        ('--track-duplicate-containment', options['track_duplicate_containment']),
        ('--track-duplicate-max-cosine-distance', options['track_duplicate_max_cosine_distance']),
        ('--global-reid-threshold', options['reid_threshold']),
        ('--global-reid-strong-threshold', options['global_reid_strong_threshold']),
        ('--global-reid-margin', options['global_reid_margin']),
        ('--global-gallery-match', options['global_gallery_match']),
        ('--global-candidate-threshold', options['global_candidate_threshold']),
        ('--global-borderline-confirm-frames', options['global_borderline_confirm_frames']),
        ('--global-borderline-confirm-ratio', options['global_borderline_confirm_ratio']),
        ('--global-borderline-confirm-threshold', options['global_borderline_confirm_threshold']),
        ('--global-prototype-count', options['global_prototype_count']),
        ('--global-prototype-merge-threshold', options['global_prototype_merge_threshold']),
        ('--global-feature-min-confidence', options['global_feature_min_confidence']),
        ('--global-feature-min-box-height', options['global_feature_min_box_height']),
        ('--global-feature-min-box-height-ratio', options['global_feature_min_box_height_ratio']),
        ('--global-feature-max-occlusion', options['global_feature_max_occlusion']),
        ('--global-feature-min-visibility', options['global_feature_min_visibility']),
        ('--global-feature-update-max-distance', options['global_feature_update_max_distance']),
        ('--global-revalidate-reassign-threshold', options['global_revalidate_reassign_threshold']),
        ('--global-revalidate-reassign-margin', options['global_revalidate_reassign_margin']),
        ('--global-revalidate-adapt-threshold', options['global_revalidate_adapt_threshold']),
        ('--same-camera-reconnect', str(options['same_camera_reconnect']).lower()),
        ('--same-camera-reconnect-timeout', options['same_camera_reconnect_timeout']),
        ('--same-camera-reconnect-distance', options['same_camera_reconnect_distance']),
        ('--same-camera-reconnect-reid-threshold', options['same_camera_reconnect_reid_threshold']),
        ('--same-camera-reconnect-reid-margin', options['same_camera_reconnect_reid_margin']),
        ('--same-camera-short-reconnect-timeout', options['same_camera_short_reconnect_timeout']),
        ('--same-camera-short-reconnect-distance', options['same_camera_short_reconnect_distance']),
        ('--same-camera-short-reconnect-reid-threshold', options['same_camera_short_reconnect_reid_threshold']),
        ('--same-camera-reconnect-confirm-frames', options['same_camera_reconnect_confirm_frames']),
        ('--same-camera-reconnect-confirm-ratio', options['same_camera_reconnect_confirm_ratio']),
        ('--same-camera-reconnect-confirm-threshold', options['same_camera_reconnect_confirm_threshold']),
        ('--same-camera-reconnect-probation-windows', options['same_camera_reconnect_probation_windows']),
        ('--same-camera-reconnect-retry-seconds', options['same_camera_reconnect_retry_seconds']),
        ('--same-camera-conflict-continuity', options['same_camera_conflict_continuity']),
        ('--show-local-id', 'false'),
    ]
    # Keep the canonical Web profile identical to start_accuracy.ps1.  The
    # offline runner consumes these values directly; the online runner has its
    # own bounded live queue because it must be able to drop stale frames.
    argv = [
        '--streams', *sources,
        '--stream-mode', 'queue',
        '--stream-queue-size', '2',
        '--display', 'false',
    ]
    for name, value in values:
        argv.extend((name, str(value)))
    return parse_args(argv)


def build_global_id_manager(args, decision_log=None):
    """Keep the Web identity manager aligned with demo_stream's full configuration."""
    return GlobalIDManager(
        threshold=args.global_reid_threshold,
        margin=args.global_reid_margin,
        delay_seconds=args.global_delay,
        min_features=args.global_min_features,
        gallery_size=args.global_gallery_size,
        track_feature_size=args.global_track_feature_size,
        anchor_size=args.global_anchor_size,
        anchor_min_confidence=args.global_anchor_min_confidence,
        aggregate_frames=args.global_feature_aggregate_frames,
        feature_min_novelty=args.global_feature_min_novelty,
        feature_update_max_distance=args.global_feature_update_max_distance,
        metric=args.global_distance,
        topk=args.global_topk,
        feature_update_interval=args.global_feature_update_interval,
        active_timeout=args.global_active_timeout,
        stale_timeout=args.global_stale_timeout,
        same_camera_reconnect=args.same_camera_reconnect,
        same_camera_reconnect_timeout=args.same_camera_reconnect_timeout,
        same_camera_reconnect_distance=args.same_camera_reconnect_distance,
        same_camera_reconnect_min_iou=args.same_camera_reconnect_min_iou,
        reconnect_confirm_frames=args.same_camera_reconnect_confirm_frames,
        reconnect_confirm_ratio=args.same_camera_reconnect_confirm_ratio,
        reconnect_confirm_threshold=args.same_camera_reconnect_confirm_threshold,
        confirm_windows=args.global_confirm_windows,
        revalidate_threshold=args.global_revalidate_threshold,
        revalidate_windows=args.global_revalidate_windows,
        revalidate_reassign_threshold=args.global_revalidate_reassign_threshold,
        revalidate_reassign_margin=args.global_revalidate_reassign_margin,
        revalidate_adapt_threshold=args.global_revalidate_adapt_threshold,
        reconnect_probation_windows=args.same_camera_reconnect_probation_windows,
        reconnect_retry_seconds=args.same_camera_reconnect_retry_seconds,
        pending_timeout=args.global_pending_timeout,
        match_strategy=args.global_gallery_match,
        candidate_threshold=args.global_candidate_threshold,
        strong_threshold=args.global_reid_strong_threshold,
        borderline_confirm_frames=args.global_borderline_confirm_frames,
        borderline_confirm_ratio=args.global_borderline_confirm_ratio,
        borderline_confirm_threshold=args.global_borderline_confirm_threshold,
        prototype_count=args.global_prototype_count,
        prototype_merge_threshold=args.global_prototype_merge_threshold,
        same_camera_reconnect_reid_threshold=args.same_camera_reconnect_reid_threshold,
        same_camera_reconnect_reid_margin=args.same_camera_reconnect_reid_margin,
        same_camera_short_reconnect_timeout=args.same_camera_short_reconnect_timeout,
        same_camera_short_reconnect_distance=args.same_camera_short_reconnect_distance,
        same_camera_short_reconnect_reid_threshold=args.same_camera_short_reconnect_reid_threshold,
        same_camera_conflict_continuity=args.same_camera_conflict_continuity,
        decision_log=decision_log,
    )


def probe_video(path):
    cap = None
    try:
        cap = VideoReader(path)
        ok, frame = cap.read()
        if not ok:
            raise ValueError('视频无法解码或不含有效画面。')
        fps = float(cap.rate)
        return {'fps': fps if np.isfinite(fps) and 0 < fps <= 240 else 25.,
                'frames': max(0, int(cap.stream.frames)),
                'duration': float(cap.stream.duration * cap.stream.time_base)
                            if cap.stream.duration is not None else None,
                'width': frame.shape[1], 'height': frame.shape[0]}
    except Exception as exc:
        raise ValueError('视频无法解码或不含有效画面。') from exc
    finally:
        if cap is not None:
            cap.release()


def create_composite_video(sources, destination, check, output_profile='1080p', fps=None):
    """Emit the latest view from every camera at each distinct presentation time."""
    readers = []
    latest = [None] * len(sources)
    writer, written = None, 0
    try:
        for path in sources:
            readers.append(VideoReader(path))
        rate = fps or max(float(reader.rate) for reader in readers)
        for timestamp, batch in aligned_frames(reader.frames() for reader in readers):
            check()
            for camera_id, _, frame, _ in batch:
                latest[camera_id] = frame
            tile_width, tile_height = COMPOSITE_TILE_SIZES[output_profile]
            canvas = compose_grid(
                latest, tile_width=tile_width, tile_height=tile_height)
            if writer is None:
                writer = MP4Writer(destination, rate, canvas.shape)
            writer.write(canvas, timestamp)
            written += 1
    finally:
        for reader in readers:
            reader.release()
        if writer is not None:
            writer.close(verify=written > 0, end_time=max(r.end_time for r in readers))
    if written == 0:
        raise RuntimeError('无法生成多摄像头合成视频。')
    return written


def _offline_workers(options, source_count):
    requested = options.get('offline_workers', 2)
    if isinstance(requested, bool) or not isinstance(requested, int) or not 1 <= requested <= 4:
        raise ValueError('离线并行路数必须为 1–4 的整数。')
    return min(requested, source_count)


def run_offline_streaming(spec, detector, encoder, reporter, *, model_factory=None):
    """Run the terminal accuracy pipeline and publish per-camera Web artifacts.

    This uses ``LatestFrameReader(queue=2)`` like the terminal pipeline. Local
    files carry a common-origin media clock, so reconnect timeouts do not change
    when inference hardware gets faster or slower.
    """
    sources, options = spec['sources'], spec['options']
    directory = Path(spec['directory'])
    if not sources:
        raise ValueError('请至少提供一个离线视频。')
    reporter.check()
    if detector is not None and encoder is not None:
        # An explicitly supplied pair belongs to the caller's thread.
        model_factory = None
    workers = _offline_workers(options, len(sources)) if model_factory else 1
    if model_factory is None and (detector is None or encoder is None):
        raise ValueError('离线直接 GID 模式需要可用的检测与 ReID 模型。')

    metadata = []
    for camera_id, source in enumerate(sources):
        try:
            metadata.append(probe_video(source))
        except ValueError as exc:
            raise ValueError(f'摄像头 {camera_id + 1}：{exc}') from None
    total = sum(item['frames'] for item in metadata)
    args = build_stream_args(sources, options)
    trackers = [None] * len(sources)
    local_models, init_lock = threading.local(), threading.Lock()

    def infer(view, frame, timestamp):
        if trackers[view] is None:
            if not hasattr(local_models, 'pair'):
                with init_lock:
                    reporter.check()
                    local_models.pair = model_factory() if model_factory else (detector, encoder)
            trackers[view] = CameraTracker(view, *local_models.pair, args)
        reporter.check()
        return trackers[view].process(frame, timestamp)
    artifacts = directory / 'artifacts'
    temp_decisions = directory / 'global-decisions-final.tmp'
    decision_handle = temp_decisions.open('w', encoding='utf-8')

    def record_decision(event):
        decision_handle.write(json.dumps(event, ensure_ascii=False) + '\n')

    global_ids = build_global_id_manager(args, record_decision)
    readers, mp4_writers = [], [None] * len(sources)
    inference_lanes = [ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'mtmc-infer-{i}')
                       for i in range(workers)] if workers > 1 else []
    # One dedicated lane per camera keeps each PyAV writer thread-owned while
    # allowing the cameras in a batch to encode concurrently.
    encode_lanes = [ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'mtmc-encode-{i}')
                    for i in range(min(4, len(sources) + 1))]
    writer_lanes = [encode_lanes[i % len(encode_lanes)] for i in range(len(sources))]
    composite_lane = encode_lanes[len(sources) % len(encode_lanes)]
    counts = [0] * len(sources)
    end_times = [0.] * len(sources)
    processed, complete, failed = 0, False, False
    registry = {}
    temp_mp4s = [directory / f'camera-{i}-partial.mp4' for i in range(len(sources))]
    temp_composite = directory / 'tracking-partial.mp4'
    composite_writer, composite_count = None, 0
    last_rendered = [None] * len(sources)
    temp_log = directory / 'tracks-final.tmp'
    output_profile = options.get('offline_output_size', '1080p')
    composite_tile_width, composite_tile_height = COMPOSITE_TILE_SIZES[output_profile]
    composite_rate = max(item['fps'] for item in metadata)

    reporter.emit(
        force=True, total_frames=total or None, offline_workers=workers,
        message=f'正在以最多 {workers} 路并行推理，按媒体时间匹配跨镜身份。')
    try:
        clock_origin = time.time()

        def frames(view, reader):
            first_time = None
            while True:
                ok, frame, timestamp, seq = reader.read(wait=True)
                if not ok:
                    return
                if first_time is None:
                    first_time = timestamp
                pts = timestamp - first_time
                future = (inference_lanes[view % workers].submit(infer, view, frame, clock_origin + pts)
                          if inference_lanes else None)
                yield pts, frame, seq, future

        readers = [LatestFrameReader(
            source, camera_id, loop_file=False,
            stream_mode=args.stream_mode, queue_size=args.stream_queue_size,
            capture_backend=args.capture_backend,
            buffer_size=args.capture_buffer_size,
            stream_timeout_ms=args.stream_timeout_ms,
            clock_origin=clock_origin)
            for camera_id, source in enumerate(sources)]
        for reader in readers:
            reader.start()
        for camera in reporter.state['cameras']:
            camera['status'] = 'running'
        with temp_log.open('w', encoding='utf-8') as log:
            streams = (frames(view, reader) for view, reader in enumerate(readers))
            pending_encodes = []
            for media_time, batch in aligned_frames(streams):
                reporter.check()
                rendered = []
                for camera_id, pts, frame, seq, future in batch:
                    frame_time = clock_origin + pts
                    tracks = future.result() if future is not None else infer(camera_id, frame, frame_time)
                    assignments = global_ids.update_camera(camera_id, tracks, frame_time)
                    for track in tracks:
                        local_id = int(track['local_id'])
                        global_id = assignments[local_id]
                        key = (camera_id, local_id)
                        state = registry.setdefault(key, {
                            'start': seq, 'end': seq,
                            'samples': 0, 'global_ids': set()})
                        state['end'] = seq
                        state['global_id'] = global_id
                        if track['feature_quality'] > 0:
                            state['samples'] += 1
                        if global_id is not None:
                            state['global_ids'].add(int(global_id))
                        log.write(json.dumps({
                            'camera_id': camera_id, 'frame': seq,
                            'timestamp': frame_time, 'local_id': local_id,
                            'global_id': global_id, 'bbox': track['bbox'],
                            'feature_quality': track['feature_quality'],
                            'feature_quality_reason': track['feature_quality_reason']}) + '\n')
                        draw_global_track(
                            frame, track['bbox'], global_id, local_id=local_id,
                            show_local_id=False, show_pending=args.show_pending,
                            text_scale_factor=args.gid_text_scale)
                    rendered.append((camera_id, frame, len(tracks), pts))
                    last_rendered[camera_id] = frame
                    counts[camera_id] += 1
                    processed += 1

                global_ids.cleanup(clock_origin + media_time)
                # Encode the previous batch while inferring this one. Limit the
                # backlog to a single batch and propagate failures before enqueueing more.
                for future in pending_encodes:
                    future.result()
                pending_encodes = []
                for camera_id, frame, track_count, pts in rendered:
                    output_frame = fit_output_frame(frame, output_profile)
                    if mp4_writers[camera_id] is None:
                        mp4_writers[camera_id] = writer_lanes[camera_id].submit(
                            MP4Writer, temp_mp4s[camera_id], metadata[camera_id]['fps'],
                            output_frame.shape).result()
                    end_times[camera_id] = metadata[camera_id].get('duration') or pts + 1 / metadata[camera_id]['fps']
                    pending_encodes.append(writer_lanes[camera_id].submit(
                        mp4_writers[camera_id].write, output_frame, pts))
                    reporter.preview(camera_id, output_frame, counts[camera_id], track_count)
                canvas = compose_grid(
                    last_rendered, tile_width=composite_tile_width, tile_height=composite_tile_height)
                if composite_writer is None:
                    composite_writer = composite_lane.submit(
                        MP4Writer, temp_composite, composite_rate, canvas.shape).result()
                pending_encodes.append(composite_lane.submit(composite_writer.write, canvas, media_time))
                composite_count += 1
                reporter.emit(
                    processed_frames=processed,
                    identity_count=len(global_ids.global_tracks),
                    progress=min(99., 99 * processed / total) if total else None,
                    message='正在追踪并生成压缩 MP4；无需结束后二次转码。')
            for future in pending_encodes:
                future.result()
            for camera_id, (declared, actual) in enumerate(
                    zip((item['frames'] for item in metadata), counts)):
                if actual == 0:
                    raise ValueError(f'摄像头 {camera_id + 1} 没有可读取的帧。')
                if declared and actual != declared:
                    raise ValueError(
                        f'摄像头 {camera_id + 1} 声明 {declared} 帧，实际只解码 {actual} 帧，'
                        '拒绝发布可能截断的视频。')
            complete = True
    except BaseException:
        failed = True
        raise
    finally:
        decision_handle.close()
        for reader in readers:
            reader.stop()
        for lane in inference_lanes:
            lane.shutdown(wait=True, cancel_futures=True)
        closes = []
        for lane, writer, end_time in zip(writer_lanes, mp4_writers, end_times):
            if writer is not None:
                closes.append(lane.submit(writer.close, verify=complete, end_time=end_time if complete else None))
        if composite_writer is not None:
            closes.append(composite_lane.submit(composite_writer.close, verify=complete,
                                                end_time=max(end_times) if complete else None))
        close_error = None
        for future in closes:
            try:
                future.result()
            except BaseException as exc:
                if not failed and close_error is None:
                    close_error = exc
        for lane in encode_lanes:
            lane.shutdown(wait=True, cancel_futures=True)
        if close_error is not None:
            raise close_error

    for camera_id in range(len(sources)):
        reporter.check()
        temp_mp4s[camera_id].replace(artifacts / f'camera-{camera_id + 1}.mp4')
        reporter.state['cameras'][camera_id]['status'] = 'completed'
    temp_composite.replace(artifacts / 'tracking.mp4')
    temp_log.replace(artifacts / 'tracks.jsonl')
    temp_decisions.replace(artifacts / 'global_decisions.jsonl')

    mapping_data = {
        'frame_index_base': 1,
        'distance_metric': args.global_distance,
        'identity_mode': 'terminal_compatible',
        'timing_mode': 'media_time',
        'stream_mode': args.stream_mode,
        'stream_queue_size': args.stream_queue_size,
        'output_profile': output_profile,
        'bbox_coordinate_space': 'source',
        'composite': {'name': 'tracking.mp4', 'fps': composite_rate, 'timing_mode': 'media_time',
                      'tile_width': composite_tile_width,
                      'tile_height': composite_tile_height,
                      'frames': composite_count},
        'cameras': [{
            'camera_id': i, 'source': name, **metadata[i], 'frames': counts[i],
            'output_width': output_dimensions(metadata[i], output_profile)[0],
            'output_height': output_dimensions(metadata[i], output_profile)[1],
        } for i, name in enumerate(spec['names'])],
        'tracks': []}
    for key, state in sorted(registry.items()):
        local_state = global_ids.local_tracks.get(key)
        final_gid = local_state.global_id if local_state is not None else state['global_id']
        mapping_data['tracks'].append({
            'camera_id': key[0], 'local_id': key[1], 'global_id': final_gid,
            'start_frame': state['start'], 'end_frame': state['end'],
            'reid_samples': state['samples'],
            'observed_global_ids': sorted(state['global_ids'])})
    (artifacts / 'id_mapping.json').write_text(
        json.dumps(mapping_data, ensure_ascii=False, indent=2), encoding='utf-8')
    reporter.emit(
        force=True, processed_frames=processed,
        identity_count=len(global_ids.global_tracks), progress=100,
        message='终端兼容 GID 追踪完成，结果已输出。')


def run_offline_posthoc(spec, detector, encoder, reporter, *, model_factory=None):
    """有界视频并行：每路顺序读帧，独立模型/跟踪器；统一融合后并行渲染。

    model_factory 在各工作线程中创建独立模型，线程处理后续文件时复用。
    直接传 detector/encoder 仅供单路兼容调用，绝不跨线程共享实例。
    """
    from concurrent.futures import FIRST_COMPLETED, wait
    from web.worker import Cancelled

    sources, options = spec['sources'], spec['options']
    quality_args = build_stream_args(sources, options)
    directory = Path(spec['directory'])
    workers = _offline_workers(options, len(sources))
    if not workers:
        raise ValueError('请至少提供一个离线视频。')
    reporter.check()
    if workers > 1 and model_factory is None:
        raise ValueError('并行离线处理需要 model_factory 为每个工作线程创建独立模型。')

    abort = threading.Event()
    progress_lock, model_init_lock = threading.Lock(), threading.Lock()
    local = threading.local()

    def check():
        reporter.check()
        if abort.is_set():
            raise Cancelled()

    def parallel(function):
        # 只保持 workers 个在途任务，不按输入数量创建线程或堆积待处理帧。
        results = [None] * len(sources)
        next_id = 0
        pending = {}
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='mtmc-offline')
        try:
            while next_id < len(sources) or pending:
                check()
                while next_id < len(sources) and len(pending) < workers:
                    pending[pool.submit(function, next_id)] = next_id
                    next_id += 1
                done, _ = wait(pending, timeout=.1, return_when=FIRST_COMPLETED)
                # 先检查这一批全部完成项，再启动后续文件；错误不被兄弟线程的取消掩盖。
                for future in done:
                    results[pending[future]] = future.result()
                for future in done:
                    del pending[future]
            return results
        except BaseException:
            abort.set()
            for future in pending:
                future.cancel()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def update_camera(camera_id, **values):
        with progress_lock:
            reporter.state['cameras'][camera_id].update(values)
            reporter.emit()

    def models():
        if not hasattr(local, 'models'):
            # TransReID 初始化会修改模块导入路径；仅初始化串行，实际推理不加共享锁。
            with model_init_lock:
                check()
                local.models = model_factory() if model_factory else (detector, encoder)
                check()
        return local.models

    metadata = []
    for i, source in enumerate(sources):
        check()
        try:
            metadata.append(probe_video(source))
        except ValueError as exc:
            raise ValueError(f'摄像头 {i + 1}：{exc}') from None
    total = sum(item['frames'] for item in metadata)
    reporter.emit(force=True, total_frames=total or None, offline_workers=workers,
                  message=f'离线最多 {workers} 路并行追踪，超出路数排队；全局 ID 将在统一融合后生成。')
    processed = 0

    def track_camera(camera_id):
        nonlocal processed
        check()
        update_camera(camera_id, status='loading')
        lane_detector, lane_encoder = models()
        update_camera(camera_id, status='running')
        tracker = Tracker(
            nn_matching.NearestNeighborDistanceMetric(
                'cosine', options['deep_sort_max_cosine_distance'], 100),
            max_age=options['tracker_max_age'], n_init=3,
            new_track_min_confidence=options['tracker_new_track_min_confidence'])
        if options['tracker_max_age_seconds'] > 0 and metadata[camera_id]['fps'] > 0:
            tracker.set_max_age(max(1, int(round(
                options['tracker_max_age_seconds'] * metadata[camera_id]['fps']))))
        registry, rng = {}, random.Random(camera_id)
        frame_index, next_track_id = 0, 0
        cap = VideoReader(sources[camera_id])
        try:
            with (directory / f'camera-{camera_id}.jsonl').open('w', encoding='utf-8') as records:
                while True:
                    check()
                    ok, frame = cap.read()
                    if not ok:
                        break
                    detections = prepare_detections(
                        lane_detector, lane_encoder, frame, camera_id,
                        post_nms='nms', max_overlap=options['nms_max_overlap'])
                    check()
                    tracker.predict()
                    tracker.update(detections, cap.timestamp, options['tracker_max_age_seconds'])
                    observations = []
                    for track in tracker.tracks:
                        if track.time_since_update > 1:
                            continue
                        key = (camera_id, int(track.track_id))
                        state = registry.setdefault(key, {'start': frame_index, 'end': frame_index,
                                                          'id': None, 'features': [], 'qualities': [], 'seen': 0})
                        state['end'] = frame_index
                        if not track.is_confirmed():
                            continue
                        if state['id'] is None:
                            next_track_id += 1
                            state['id'] = next_track_id
                        if track.time_since_update == 0 and track.last_feature is not None:
                            other_boxes = [other.last_detection_bbox for other in tracker.tracks
                                           if other is not track and other.time_since_update == 0]
                            quality = reid_feature_quality(
                                frame, track.last_detection_bbox, track.last_confidence,
                                quality_args, track.hits, other_boxes,
                                getattr(track, 'last_visibility_ratio', 1.0))
                            if quality > 0:
                                state['seen'] += 1
                                feature = np.asarray(track.last_feature).copy()
                                if len(state['features']) < 64:
                                    state['features'].append(feature)
                                    state['qualities'].append(quality)
                                else:
                                    index = rng.randrange(state['seen'])
                                    if index < 64:
                                        state['features'][index] = feature
                                        state['qualities'][index] = quality
                        bbox = [int(v) for v in track.to_tlbr()]
                        observations.append({'local_id': key[1], 'bbox': bbox})
                        cv2.rectangle(frame, tuple(bbox[:2]), tuple(bbox[2:]), (115, 210, 220), 2)
                        cv2.putText(frame, f'LID:{key[1]}', (max(0, bbox[0]), max(20, bbox[1])),
                                    cv2.FONT_HERSHEY_SIMPLEX, .7, (115, 210, 220), 2)
                    records.write(json.dumps({'frame': frame_index, 'timestamp': cap.timestamp,
                                              'tracks': observations}) + '\n')
                    frame_index += 1
                    with progress_lock:
                        processed += 1
                        reporter.preview(camera_id, frame, frame_index, len(observations))
                        reporter.emit(processed_frames=processed,
                                      progress=min(70., 70 * processed / total) if total else None)
        finally:
            cap.release()
        if frame_index == 0:
            raise ValueError(f'摄像头 {camera_id + 1} 没有可读取的帧。')
        declared = metadata[camera_id]['frames']
        if declared and frame_index != declared:
            raise ValueError(f'摄像头 {camera_id + 1} 声明 {declared} 帧，'
                             f'实际只解码 {frame_index} 帧，拒绝发布可能截断的视频。')
        update_camera(camera_id, status='fusing')
        return frame_index, registry

    tracked = parallel(track_camera)
    check()
    counts, registry, next_track_id = [], {}, 0
    # 按输入视频顺序和路内确认顺序编号，不能按线程完成顺序分配全局 ID。
    for count, camera_registry in tracked:
        counts.append(count)
        for key, state in sorted(camera_registry.items(), key=lambda item: item[1]['id'] or float('inf')):
            if state['id'] is not None:
                next_track_id += 1
                state['id'] = next_track_id
            registry[key] = state
    total = sum(counts)
    reporter.emit(force=True, message='所有视频追踪完成，正在统一融合跨摄像头身份…',
                  progress=72, total_frames=total)
    tracklets = [Tracklet(key, state['id'], state['start'], state['end'],
                         np.asarray(state['features']) if state['features'] else np.empty((0, 0)), state['qualities'])
                 for key, state in registry.items() if state['id'] is not None]
    mapping, groups = fuse_tracklets(
        tracklets, threshold=options['reid_threshold'],
        margin=options['global_reid_margin'], min_frames=options['min_reid_frames'],
        gallery_size=options['offline_gallery_size'],
        match_strategy=options['offline_gallery_match'])
    check()
    output_profile = options.get('offline_output_size', '1080p')
    composite_tile_width, composite_tile_height = COMPOSITE_TILE_SIZES[output_profile]
    mapping_data = {'identity_mode': 'posthoc', 'frame_index_base': 0, 'distance_metric': 'cosine',
                    'output_profile': output_profile,
                    'bbox_coordinate_space': 'source',
                    'composite': {'name': 'tracking.mp4', 'fps': max(item['fps'] for item in metadata),
                                  'timing_mode': 'media_time',
                                  'tile_width': composite_tile_width,
                                  'tile_height': composite_tile_height},
                    'cameras': [{
                        'camera_id': i, 'source': name, **metadata[i], 'frames': counts[i],
                        'output_width': output_dimensions(metadata[i], output_profile)[0],
                        'output_height': output_dimensions(metadata[i], output_profile)[1],
                    } for i, name in enumerate(spec['names'])],
                    'tracks': [{'camera_id': key[0], 'local_id': key[1], 'global_id': mapping[key],
                                'tracking_id': state['id'], 'start_frame': state['start'],
                                'end_frame': state['end'], 'reid_samples': state['seen'],
                                'retained_samples': len(state['features'])}
                               for key, state in registry.items() if key in mapping]}
    artifacts = directory / 'artifacts'
    reporter.emit(force=True, identity_count=len(groups),
                  message=f'身份融合完成，正在以最多 {workers} 路并行输出压缩 MP4…', progress=75)
    rendered = 0

    def render_camera(camera_id):
        nonlocal rendered
        check()
        update_camera(camera_id, status='rendering')
        cap, mp4 = VideoReader(sources[camera_id]), None
        temp_mp4 = directory / f'camera-{camera_id}-partial.mp4'
        temp_log = directory / f'camera-{camera_id}-tracks.tmp'
        complete, written = False, 0
        try:
            with (directory / f'camera-{camera_id}.jsonl').open(encoding='utf-8') as records, temp_log.open('w', encoding='utf-8') as log:
                for line in records:
                    check()
                    record = json.loads(line)
                    if record['frame'] != written:
                        raise RuntimeError('帧记录不连续，拒绝发布不完整结果。')
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError(f'摄像头 {camera_id + 1} 二次读取提前结束，结果未完整生成。')
                    for track in record['tracks']:
                        key = (camera_id, track['local_id'])
                        gid = mapping[key]
                        draw_global_track(frame, track['bbox'], gid)
                        log.write(json.dumps({'camera_id': camera_id, 'frame': record['frame'],
                                              'timestamp': record['timestamp'], **track,
                                              'tracking_id': registry[key]['id'], 'global_id': gid}) + '\n')
                    output_frame = fit_output_frame(frame, output_profile)
                    if mp4 is None:
                        mp4 = MP4Writer(temp_mp4, metadata[camera_id]['fps'], output_frame.shape)
                    mp4.write(output_frame, record['timestamp'])
                    written += 1
                    with progress_lock:
                        rendered += 1
                        reporter.preview(camera_id, output_frame, written, len(record['tracks']),
                                         status='rendering', force=written == counts[camera_id])
                        reporter.emit(progress=75 + 24 * rendered / max(1, total))
                if written != counts[camera_id] or cap.read()[0]:
                    raise RuntimeError('两遍解码帧数不一致，拒绝发布不完整结果。')
                complete = True
        finally:
            cap.release()
            if mp4 is not None:
                mp4.close(verify=complete, end_time=cap.end_time if complete else None)
        check()
        temp_mp4.replace(artifacts / f'camera-{camera_id + 1}.mp4')
        update_camera(camera_id, status='completed')
        return temp_log

    camera_logs = parallel(render_camera)
    composite_frames = create_composite_video(
        [artifacts / f'camera-{camera_id + 1}.mp4' for camera_id in range(len(sources))],
        directory / 'tracking-partial.mp4', check, output_profile, mapping_data['composite']['fps'])
    if not max(counts) <= composite_frames <= sum(counts):
        raise RuntimeError(
            f'合成视频帧数不完整：{composite_frames}/{max(counts)}。')
    (directory / 'tracking-partial.mp4').replace(artifacts / 'tracking.mp4')
    mapping_data['composite']['frames'] = composite_frames
    (artifacts / 'id_mapping.json').write_text(json.dumps(mapping_data, ensure_ascii=False, indent=2), encoding='utf-8')
    # 各路独立写日志，再按摄像头/帧顺序流式拼接；不并发写同一个文件。
    with (directory / 'tracks-final.tmp').open('w', encoding='utf-8') as log:
        for path in camera_logs:
            with path.open(encoding='utf-8') as camera_log:
                for line in camera_log:
                    check()
                    log.write(line)
            path.unlink(missing_ok=True)
    check()
    (directory / 'tracks-final.tmp').replace(artifacts / 'tracks.jsonl')
    for camera_id in range(len(sources)):
        (directory / f'camera-{camera_id}.jsonl').unlink(missing_ok=True)


def run_offline(spec, detector, encoder, reporter, *, model_factory=None):
    try:
        if spec['options'].get('offline_identity_mode', 'posthoc') == 'posthoc':
            return run_offline_posthoc(
                spec, detector, encoder, reporter, model_factory=model_factory)
        return run_offline_streaming(
            spec, detector, encoder, reporter, model_factory=model_factory)
    except BaseException:
        # Failed/cancelled jobs must not retain large unpublished video spools.
        directory = Path(spec['directory'])
        for pattern in ('camera-*-partial.mp4', 'tracking-partial.mp4',
                        'camera-*.jsonl', '*.tmp'):
            for path in directory.glob(pattern):
                path.unlink(missing_ok=True)
        raise


class OnlineIdentityConfirmation:
    """Confirm a GMT identity after detections in three of five updates."""

    def __init__(self):
        self.recent = deque(maxlen=5)
        self.confirmed = set()

    def update(self, results):
        identities = {track['global_id'] for tracks in results for track in tracks}
        self.recent.append(identities - self.confirmed)
        occurrences = Counter(identity for batch in self.recent for identity in batch)
        self.confirmed.update(identity for identity, count in occurrences.items() if count >= 3)
        return self.confirmed


def run_online(spec, detector, encoder, reporter, *, engine=None):
    from web.recording import OnlineRecording
    from web.identity_status import PublishedIdentityNumbers
    from tracking_contracts.events import EventWriter, frame_event
    sources, options = spec['sources'], spec['options']
    args = build_stream_args(sources, options)
    # Match demo_stream.py: Web jobs must configure OpenCV/FFmpeg before any
    # capture is opened.  In particular, RTSP defaults to TCP so cameras that
    # do not deliver usable UDP packets do not sit at decoded_frames == 0.
    configure_ffmpeg_low_latency(args)
    trackers = [CameraTracker(i, detector, encoder, args) for i in range(len(sources))] if engine is None else None
    global_ids = build_global_id_manager(args) if engine is None else None
    confirmation = OnlineIdentityConfirmation() if options.get('tracking_version') == 'gmt' else None
    published = PublishedIdentityNumbers() if confirmation is not None else None
    pending = {}
    active_views = set(range(len(sources)))
    seen_identities = set()
    publishers = [LivePublisher(i, spec.get('live_queue')) for i in range(len(sources))]
    clock_origin = time.time()
    stream_mode = 'queue' if engine is None else 'latest'
    readers = [LatestFrameReader(source, i, stream_timeout_ms=3000, buffer_size=0, stream_mode=stream_mode,
                                queue_size=30, queue_max_bytes=64*1024*1024,
                                queue_overflow='drop_oldest', frame_observer=publishers[i].submit,
                                clock_origin=clock_origin)
               for i, source in enumerate(sources)]
    last_seq, last_seen = [-1] * len(sources), [time.monotonic()] * len(sources)
    log_path = Path(spec['directory']) / 'artifacts' / 'tracks.jsonl'
    frames = 0
    event_writer = EventWriter(Path(spec['directory'])/'events', Path(spec['directory']).name)
    last_health = 0.
    recording = OnlineRecording(spec['directory'], len(sources))
    def read_camera(camera_id, reader):
        ok, frame, timestamp, seq = reader.read()
        camera = reporter.state['cameras'][camera_id]
        capture_stats = reader.stats()
        camera.update(capture_stats)
        camera.update(preview_dropped=publishers[camera_id].dropped,
                      published_frames=publishers[camera_id].published)
        if not ok or seq == last_seq[camera_id]:
            capture_idle = (time.time() - capture_stats['last_capture_time']
                            if capture_stats.get('last_capture_time') else time.monotonic() - last_seen[camera_id])
            if capture_idle > 5:
                camera['status'] = 'reconnecting'
            return None
        last_seq[camera_id], last_seen[camera_id] = seq, time.monotonic()
        return frame, timestamp, seq, capture_stats

    def process_frames():
        for view, reader in enumerate(readers):
            reporter.check()
            if view not in pending:
                item = read_camera(view, reader)
                if item is not None:
                    pending[view] = item
                    active_views.add(view)
        if not pending:
            return
        first = min(pending, key=lambda view: pending[view][1])
        missing = active_views.difference(pending)
        if engine is not None and missing:
            if time.monotonic() - last_seen[first] < .12:
                return
            active_views.difference_update(missing)
        # Independent trackers consume the oldest available timestamp first.
        # Joint models receive synchronized views in their 50 ms capture window.
        cutoff = pending[first][1] + (.05 if engine is not None else 1e-6)
        ready = {view: pending.pop(view) for view in sorted(pending, key=lambda i: (pending[i][1], i))
                 if pending[view][1] <= cutoff}
        if engine is None:
            for view, item in ready.items():
                frame, timestamp, *_ = item
                tracks = trackers[view].process(frame, timestamp)
                assignments = global_ids.update_camera(view, tracks, timestamp)
                yield view, item, tracks, assignments
            return
        synchronized = [ready[view][0] if view in ready else None for view in range(len(readers))]
        results = engine.update(synchronized)
        confirmed = confirmation.update(results) if confirmation is not None else None
        if published is not None:
            published.confirm(confirmed - published.numbers.keys())
        for view, item in ready.items():
            tracks = results[view]
            assignments = {
                track['local_id']: (published.get(track['global_id']) if published is not None else track['global_id'])
                for track in tracks
            }
            seen_identities.update(gid for gid in assignments.values() if gid is not None)
            yield view, item, tracks, assignments
        if engine.diagnostics is not None:
            reporter.state['tracking_diagnostics'] = {**engine.diagnostics, 'published_ids': len(seen_identities)}

    try:
        for publisher in publishers:
            publisher.start()
        for reader in readers:
            reader.start()
        with log_path.open('w', encoding='utf-8') as log:
            while True:
                reporter.check()
                changed = False
                for camera_id, item, tracks, assignments in process_frames():
                    frame, timestamp, seq, capture_stats = item
                    camera = reporter.state['cameras'][camera_id]
                    # 原画发布队列也引用此帧；标注必须使用副本，避免跨线程读写像素。
                    frame = frame.copy()
                    camera['source_width'], camera['source_height'] = frame.shape[1], frame.shape[0]
                    event_writer.submit(frame_event(camera_id, seq, timestamp, frame.shape[1],
                                                    frame.shape[0], tracks, assignments, capture_stats))
                    for track in tracks:
                        gid = assignments[track['local_id']]
                        row = {'camera_id': camera_id, 'frame': seq, 'timestamp': timestamp,
                               'local_id': track['local_id'], 'global_id': gid,
                               'bbox': track['bbox'], 'feature_quality': track['feature_quality'],
                               'feature_quality_reason': track.get('feature_quality_reason', 'unknown')}
                        if published is not None:
                            row['model_global_id'] = track['global_id']
                        log.write(json.dumps(row) + '\n')
                        draw_global_track(frame, tuple(map(round, track['bbox'])), gid, local_id=track['local_id'],
                                          show_pending=True)
                    frames += 1
                    changed = True
                    camera['inference_age_ms'] = max(0, round((time.time()-timestamp)*1000))
                    reporter.preview(camera_id, frame, camera['frames'] + 1, len(tracks))
                    recording.update(camera_id, frame, time.monotonic())
                now = time.monotonic()
                recording.write(now)
                if now-last_health >= 1:
                    event_writer.submit({'type': 'health', 'timestamp': time.time(),
                                         'cameras': [{'camera_id': i,
                                                      'decoded_frames': r.stats().get('decoded_frames', 0),
                                                      'last_capture_time': r.stats().get('last_capture_time'),
                                                      'inference_skipped': r.stats().get('inference_skipped', 0)}
                                                     for i, r in enumerate(readers)]})
                    last_health = now
                reporter.state['event_log'] = {'dropped': event_writer.dropped, 'error': event_writer.error}
                if all((time.time()-reader.stats()['last_capture_time']
                        if reader.stats().get('last_capture_time') else now-last_seen[i]) > 30
                       for i, reader in enumerate(readers)):
                    raise RuntimeError('所有视频流连续 30 秒没有新画面，请检查地址、账号、网络与流编码。')
                if global_ids is not None:
                    global_ids.cleanup(time.time())
                identity_count = len(global_ids.global_tracks) if global_ids is not None else len(seen_identities)
                reporter.emit(processed_frames=frames, identity_count=identity_count,
                              message='连续原画与模型标注独立显示；原画流畅不代表每帧均完成推理。')
                if changed:
                    log.flush()
                else:
                    time.sleep(.015)
    finally:
        # Finish the MP4 before waiting for capture threads during cancellation.
        try:
            recording.close(time.monotonic())
        finally:
            for reader in readers:
                reader.stop()
            for publisher in publishers:
                publisher.stop()
            event_writer.close()
