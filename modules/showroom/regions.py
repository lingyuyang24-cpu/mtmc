"""Task-scoped pixel regions and dwell statistics for offline trajectories."""

from datetime import datetime, timezone
import json
import math

from modules.showroom.geometry import inside
from modules.showroom.trajectories import _write_temporary, video_trajectory_path


def region_analysis_path(repo, sid, run):
    trajectory = video_trajectory_path(repo, sid, run)
    return trajectory.with_name(f"{run}-video-regions.json")


def region_config_path(repo, sid, run):
    trajectory = video_trajectory_path(repo, sid, run)
    return trajectory.with_name(f"{run}-video-regions-config.json")


def save_region_config(repo, sid, run, request):
    """Persist regions selected before tracking so analysis can run automatically."""
    document = {
        "schema_version": 1,
        "type": "offline_video_region_config",
        "store_id": sid,
        "job_id": run,
        "min_visit_seconds": float(request.region_min_visit_seconds),
        "max_gap_seconds": float(request.region_max_gap_seconds),
        "regions": [item.model_dump(mode="json") for item in request.regions],
    }
    path = region_config_path(repo, sid, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        temporary = _write_temporary(path, document)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return document


def load_region_config(repo, sid, run):
    path = region_config_path(repo, sid, run)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        raise ValueError("处理前保存的区域配置无法读取。") from None


def _round(value):
    return round(float(value), 6)


def _camera_origins(document, cameras):
    """Recover the shared media origin from timestamp, frame and source FPS."""
    candidates = {camera_id: [] for camera_id in cameras}
    for track in document.get("trajectories", []):
        for segment in track.get("segments", []):
            camera_id = segment.get("camera_id")
            camera = cameras.get(camera_id)
            if not camera:
                continue
            fps = float(camera.get("fps") or 0)
            for point in segment.get("points", [])[:3]:
                timestamp = float(point["time"])
                frame = int(point["frame"])
                origin = timestamp - ((frame - 1) / fps if fps > 0 else 0)
                if math.isfinite(origin):
                    candidates[camera_id].append(origin)
    result = {}
    for camera_id, values in candidates.items():
        result[camera_id] = min(values) if values else 0.0
    return result


def _finish_visit(current, visits):
    if current is None:
        return
    current["dwell_seconds"] = _round(current.pop("dwell"))
    current["unknown_seconds"] = _round(current.pop("unknown"))
    visits.append(current)


def _segment_visits(points, polygon, fps, max_gap, origin):
    """Return conservative observed dwell intervals for one local-track segment."""
    visits = []
    current = None
    previous = None
    previous_inside = False
    # Offline processing normally emits every decoded frame. A larger interval
    # means observations were missing; retain a short gap as unknown time.
    regular_interval = max(0.2, 3.0 / fps) if fps > 0 else 0.2

    for point in sorted(points, key=lambda value: (value["time"], value["frame"])):
        timestamp = float(point["time"])
        frame = int(point["frame"])
        present = inside((float(point["x"]), float(point["y"])), polygon)

        if present:
            if current is None:
                current = {
                    "start_frame": frame,
                    "end_frame": frame,
                    "start_time": _round(timestamp),
                    "end_time": _round(timestamp),
                    "start_video_time": _round(max(0.0, timestamp - origin)),
                    "end_video_time": _round(max(0.0, timestamp - origin)),
                    "dwell": 0.0,
                    "unknown": 0.0,
                    "point_count": 1,
                }
            elif previous_inside and previous is not None:
                delta = timestamp - float(previous["time"])
                if delta <= 0 or delta > max_gap:
                    _finish_visit(current, visits)
                    current = {
                        "start_frame": frame,
                        "end_frame": frame,
                        "start_time": _round(timestamp),
                        "end_time": _round(timestamp),
                        "start_video_time": _round(max(0.0, timestamp - origin)),
                        "end_video_time": _round(max(0.0, timestamp - origin)),
                        "dwell": 0.0,
                        "unknown": 0.0,
                        "point_count": 1,
                    }
                else:
                    if delta <= regular_interval:
                        current["dwell"] += delta
                    else:
                        current["unknown"] += delta
                    current["end_frame"] = frame
                    current["end_time"] = _round(timestamp)
                    current["end_video_time"] = _round(max(0.0, timestamp - origin))
                    current["point_count"] += 1
            else:
                # The previous observation was explicitly outside the region.
                current = {
                    "start_frame": frame,
                    "end_frame": frame,
                    "start_time": _round(timestamp),
                    "end_time": _round(timestamp),
                    "start_video_time": _round(max(0.0, timestamp - origin)),
                    "end_video_time": _round(max(0.0, timestamp - origin)),
                    "dwell": 0.0,
                    "unknown": 0.0,
                    "point_count": 1,
                }
        elif current is not None:
            _finish_visit(current, visits)
            current = None

        previous = point
        previous_inside = present

    _finish_visit(current, visits)
    return visits


def analyze_regions(repo, sid, run, request):
    """Analyze normalized camera polygons against an existing video trajectory."""
    source_path = video_trajectory_path(repo, sid, run)
    if not source_path.is_file():
        raise ValueError("请先为该任务生成视频轨迹 JSON。")
    try:
        source = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        raise ValueError("视频轨迹 JSON 无法读取。") from None
    if source.get("type") != "offline_video_trajectories" or source.get("job_id") != run:
        raise ValueError("视频轨迹 JSON 与当前任务不匹配。")

    cameras = {
        int(item["camera_id"]): item for item in source.get("source", {}).get("cameras", [])
        if type(item.get("camera_id")) is int
    }
    origins = _camera_origins(source, cameras)
    request_value = request.model_dump(mode="json")
    min_visit = float(request.min_visit_seconds)
    max_gap = float(request.max_gap_seconds)
    results = []

    for definition in request_value["regions"]:
        camera_id = definition["camera_id"]
        camera = cameras.get(camera_id)
        if camera is None:
            raise ValueError(f"摄像头 {camera_id} 不在该轨迹任务中。")
        width, height = float(camera["width"]), float(camera["height"])
        polygon = [(x * width, y * height) for x, y in definition["polygon"]]
        fps = float(camera.get("fps") or 0)
        people = {}
        short_visits = 0
        short_seconds = 0.0

        for track in source.get("trajectories", []):
            gid = int(track["global_id"])
            for segment in track.get("segments", []):
                if segment.get("camera_id") != camera_id:
                    continue
                visits = _segment_visits(
                    segment.get("points", []), polygon, fps, max_gap, origins[camera_id]
                )
                for visit in visits:
                    visit.update(
                        camera_id=camera_id,
                        local_id=int(segment["local_id"]),
                        segment_id=int(segment["segment_id"]),
                    )
                    if visit["dwell_seconds"] + 1e-9 < min_visit:
                        short_visits += 1
                        short_seconds += visit["dwell_seconds"]
                        continue
                    people.setdefault(gid, []).append(visit)

        person_rows = []
        for gid, visits in sorted(people.items()):
            visits.sort(key=lambda item: (item["start_time"], item["local_id"]))
            person_rows.append({
                "global_id": gid,
                "visit_count": len(visits),
                "total_dwell_seconds": _round(sum(v["dwell_seconds"] for v in visits)),
                "unknown_seconds": _round(sum(v["unknown_seconds"] for v in visits)),
                "visits": visits,
            })

        total_dwell = sum(item["total_dwell_seconds"] for item in person_rows)
        unknown = sum(item["unknown_seconds"] for item in person_rows)
        results.append({
            **definition,
            "visitor_count": len(person_rows),
            "visit_count": sum(item["visit_count"] for item in person_rows),
            "total_dwell_seconds": _round(total_dwell),
            "unknown_seconds": _round(unknown),
            "average_dwell_seconds": _round(total_dwell / len(person_rows)) if person_rows else 0.0,
            "short_visit_count": short_visits,
            "short_dwell_seconds": _round(short_seconds),
            "people": person_rows,
        })

    generated_at = datetime.now(timezone.utc).timestamp()
    document = {
        "schema_version": 1,
        "type": "offline_video_region_analysis",
        "generated_at": generated_at,
        "store_id": sid,
        "job_id": run,
        "source_trajectory_generated_at": source.get("generated_at"),
        "parameters": {
            "min_visit_seconds": min_visit,
            "max_gap_seconds": max_gap,
            "gap_policy": "short_missing_intervals_are_unknown_and_not_counted",
            "position": "bbox_bottom_center",
        },
        "summary": {
            "regions": len(results),
            "camera_regions": len({item["camera_id"] for item in results}),
            "visitor_sum": sum(item["visitor_count"] for item in results),
            "total_dwell_seconds": _round(sum(item["total_dwell_seconds"] for item in results)),
            "unknown_seconds": _round(sum(item["unknown_seconds"] for item in results)),
        },
        "regions": results,
    }
    path = region_analysis_path(repo, sid, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        temporary = _write_temporary(path, document)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return document
