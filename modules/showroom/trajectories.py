"""Build durable floor-plan trajectories from completed offline tracking logs."""

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import uuid

from modules.showroom.geometry import inside, project


RUN_RE = re.compile(r"^[a-f0-9]{32}$")
MAX_POINTS = 1_000_000


def _layout(repo, sid, version):
    layouts = repo.layouts(sid)
    selected = next((item for item in layouts if item["version"] == version), None)
    if selected is None:
        raise ValueError("所选布局版本不存在。")
    return selected


def trajectory_path(repo, sid, run, version):
    repo.store(sid)
    if not RUN_RE.fullmatch(run) or type(version) is not int or version < 1:
        raise KeyError("轨迹文件不存在。")
    return repo.root / "trajectories" / sid / f"{run}-layout-{version}.json"


def video_trajectory_path(repo, sid, run):
    repo.store(sid)
    if not RUN_RE.fullmatch(run):
        raise KeyError("轨迹文件不存在。")
    return repo.root / "trajectories" / sid / f"{run}-video.json"


def _reject(counts, reason):
    counts[reason] = counts.get(reason, 0) + 1


def _write_temporary(path, value):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as output:
            json.dump(
                value, output, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
            output.flush()
            os.fsync(output.fileno())
        return temporary
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def generate(repo, client, sid, run, layout_version):
    """Fetch an offline tracks.jsonl over HTTP and atomically publish mapped JSON."""
    store = repo.store(sid)
    layout = _layout(repo, sid, layout_version)
    job = client.job(run)
    if job.get("mode") != "offline" or job.get("status") != "completed":
        raise ValueError("只能为已经完成的离线追踪任务生成轨迹。")
    artifacts = {item.get("name") for item in job.get("artifacts", [])}
    if not {"tracks.jsonl", "id_mapping.json"}.issubset(artifacts):
        raise ValueError("该离线任务缺少 tracks.jsonl 或 id_mapping.json。")

    mapping = client.artifact_json(run, "id_mapping.json")
    source_cameras = {
        int(item["camera_id"]): item for item in mapping.get("cameras", [])
        if type(item.get("camera_id")) is int
    }
    cameras = {int(item["camera_id"]): item for item in layout["cameras"]}
    usable = {}
    mismatched = []
    for camera_id, camera in cameras.items():
        source = source_cameras.get(camera_id)
        if source and (
            int(source.get("width", -1)) != int(camera["width"])
            or int(source.get("height", -1)) != int(camera["height"])
        ):
            mismatched.append(camera_id)
        elif source:
            usable[camera_id] = camera

    rejected = {}
    segment_tail = {}
    by_gid = {}
    scanned = 0
    accepted = 0
    max_gap = float(store["max_gap"])
    for line_number, line in enumerate(client.artifact_lines(run, "tracks.jsonl"), 1):
        scanned += 1
        try:
            row = json.loads(line)
            camera_id = int(row["camera_id"])
            local_id = int(row["local_id"])
            gid = row.get("global_id")
            frame = int(row["frame"])
            timestamp = float(row["timestamp"])
            raw_quality = row.get("feature_quality")
            quality = None if raw_quality is None else float(raw_quality)
            bbox = [float(value) for value in row["bbox"]]
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            raise ValueError(f"tracks.jsonl 第 {line_number} 行结构无效。") from None
        if type(gid) is not int or gid < 1:
            _reject(rejected, "unlinked")
            continue
        key = (gid, camera_id, local_id)
        camera = usable.get(camera_id)
        if camera is None:
            segment_tail.pop(key, None)
            _reject(rejected, "camera_unavailable")
            continue
        if (
            len(bbox) != 4
            or not all(math.isfinite(value) for value in bbox)
            or not math.isfinite(timestamp)
            or (quality is not None and not math.isfinite(quality))
        ):
            segment_tail.pop(key, None)
            _reject(rejected, "invalid_observation")
            continue
        x1, y1, x2, y2 = bbox
        if not (
            0 <= x1 < x2 <= camera["width"]
            and 0 <= y1 < y2 < camera["height"] - 1
        ):
            segment_tail.pop(key, None)
            _reject(rejected, "clipped_or_outside_frame")
            continue
        foot = [(x1 + x2) / 2, y2]
        if not inside(foot, camera["valid_polygon"]):
            segment_tail.pop(key, None)
            _reject(rejected, "outside_calibration")
            continue
        point = project(camera["matrix"], foot)
        if point is None or not (
            0 <= point[0] <= layout["width_m"]
            and 0 <= point[1] <= layout["height_m"]
        ):
            segment_tail.pop(key, None)
            _reject(rejected, "outside_floorplan")
            continue

        segments = by_gid.setdefault(gid, [])
        segment = segment_tail.get(key)
        if segment is not None:
            last = segment["points"][-1]
            continuous = frame > last["frame"] and 0 < timestamp - last["time"] <= max_gap
        else:
            continuous = False
        if not continuous:
            segment = {
                "camera_id": camera_id,
                "local_id": local_id,
                "points": [],
            }
            segments.append(segment)
            segment_tail[key] = segment
        segment["points"].append({
            "frame": frame,
            "time": round(timestamp, 6),
            "x": round(float(point[0]), 4),
            "y": round(float(point[1]), 4),
            "quality": round(quality, 4) if quality is not None else None,
        })
        accepted += 1
        if accepted > MAX_POINTS:
            raise ValueError(
                f"有效轨迹点超过 {MAX_POINTS} 个，请缩短视频或分批处理。"
            )

    trajectories = []
    segment_count = 0
    for gid, segments in sorted(by_gid.items()):
        segments.sort(key=lambda item: item["points"][0]["time"])
        for index, segment in enumerate(segments, 1):
            points = segment["points"]
            segment.update(
                segment_id=index,
                start_frame=points[0]["frame"],
                end_frame=points[-1]["frame"],
                start_time=points[0]["time"],
                end_time=points[-1]["time"],
                point_count=len(points),
            )
        segment_count += len(segments)
        trajectories.append({
            "global_id": gid,
            "start_time": min(item["start_time"] for item in segments),
            "end_time": max(item["end_time"] for item in segments),
            "point_count": sum(item["point_count"] for item in segments),
            "cameras": sorted({item["camera_id"] for item in segments}),
            "segments": segments,
        })

    if not trajectories:
        raise ValueError("没有可映射到所选平面图的有效 GID 轨迹点。")
    document = {
        "schema_version": 1,
        "type": "offline_floorplan_trajectories",
        "generated_at": datetime.now(timezone.utc).timestamp(),
        "store_id": sid,
        "job_id": run,
        "coordinate_unit": "meter",
        "coordinate_origin": "top_left_x_right_y_down",
        "layout": {
            "version": layout["version"],
            "floorplan_id": layout["floorplan_id"],
            "width_m": layout["width_m"],
            "height_m": layout["height_m"],
            "vehicles": layout["vehicles"],
        },
        "source": {
            "tracks": "tracks.jsonl",
            "mapping": "id_mapping.json",
            "identity_mode": mapping.get("identity_mode"),
            "timing_mode": mapping.get("timing_mode"),
            "frame_index_base": mapping.get("frame_index_base"),
            "cameras": mapping.get("cameras", []),
        },
        "summary": {
            "identities": len(trajectories),
            "segments": segment_count,
            "points": accepted,
            "source_observations": scanned,
            "rejected": rejected,
            "missing_calibrations": sorted(set(source_cameras) - set(cameras)),
            "dimension_mismatches": sorted(mismatched),
        },
        "trajectories": trajectories,
    }

    path = trajectory_path(repo, sid, run, layout_version)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = path.with_suffix(".meta.json")
    metadata = {
        "job_id": run,
        "layout_version": layout_version,
        "generated_at": document["generated_at"],
        "summary": document["summary"],
    }
    temporary = None
    metadata_temporary = None
    try:
        temporary = _write_temporary(path, document)
        metadata_temporary = _write_temporary(metadata_path, metadata)
        os.replace(temporary, path)
        os.replace(metadata_temporary, metadata_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if metadata_temporary is not None:
            metadata_temporary.unlink(missing_ok=True)
    return document


def generate_video(repo, client, sid, run):
    """Build per-camera pixel trajectories without requiring a floor plan."""
    store = repo.store(sid)
    job = client.job(run)
    if job.get("mode") != "offline" or job.get("status") != "completed":
        raise ValueError("只能为已经完成的离线追踪任务生成轨迹。")
    artifacts = {item.get("name") for item in job.get("artifacts", [])}
    if not {"tracks.jsonl", "id_mapping.json"}.issubset(artifacts):
        raise ValueError("该离线任务缺少 tracks.jsonl 或 id_mapping.json。")

    mapping = client.artifact_json(run, "id_mapping.json")
    cameras = {}
    for item in mapping.get("cameras", []):
        try:
            camera_id = int(item["camera_id"])
            width, height = int(item["width"]), int(item["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if width <= 0 or height <= 0:
            continue
        cameras[camera_id] = {
            "camera_id": camera_id,
            "width": width,
            "height": height,
            "fps": item.get("fps"),
            "frames": item.get("frames"),
        }
    if not cameras:
        raise ValueError("离线任务缺少可用的视频尺寸信息。")

    rejected = {}
    segment_tail = {}
    by_gid = {}
    scanned = 0
    accepted = 0
    max_gap = float(store["max_gap"])
    for line_number, line in enumerate(client.artifact_lines(run, "tracks.jsonl"), 1):
        scanned += 1
        try:
            row = json.loads(line)
            camera_id = int(row["camera_id"])
            local_id = int(row["local_id"])
            gid = row.get("global_id")
            frame = int(row["frame"])
            timestamp = float(row["timestamp"])
            raw_quality = row.get("feature_quality")
            quality = None if raw_quality is None else float(raw_quality)
            bbox = [float(value) for value in row["bbox"]]
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            raise ValueError(f"tracks.jsonl 第 {line_number} 行结构无效。") from None
        if type(gid) is not int or gid < 1:
            _reject(rejected, "unlinked")
            continue
        key = (gid, camera_id, local_id)
        camera = cameras.get(camera_id)
        if camera is None:
            segment_tail.pop(key, None)
            _reject(rejected, "camera_unavailable")
            continue
        if (
            len(bbox) != 4
            or not all(math.isfinite(value) for value in bbox)
            or not math.isfinite(timestamp)
            or (quality is not None and not math.isfinite(quality))
        ):
            segment_tail.pop(key, None)
            _reject(rejected, "invalid_observation")
            continue
        x1, y1, x2, y2 = bbox
        if not (
            0 <= x1 < x2 <= camera["width"]
            and 0 <= y1 < y2 <= camera["height"]
        ):
            segment_tail.pop(key, None)
            _reject(rejected, "outside_frame")
            continue

        segments = by_gid.setdefault(gid, [])
        segment = segment_tail.get(key)
        if segment is not None:
            last = segment["points"][-1]
            continuous = frame > last["frame"] and 0 < timestamp - last["time"] <= max_gap
        else:
            continuous = False
        if not continuous:
            segment = {"camera_id": camera_id, "local_id": local_id, "points": []}
            segments.append(segment)
            segment_tail[key] = segment
        segment["points"].append({
            "frame": frame,
            "time": round(timestamp, 6),
            "x": round((x1 + x2) / 2, 2),
            "y": round(y2, 2),
            "quality": round(quality, 4) if quality is not None else None,
        })
        accepted += 1
        if accepted > MAX_POINTS:
            raise ValueError(f"有效轨迹点超过 {MAX_POINTS} 个，请缩短视频或分批处理。")

    trajectories = []
    segment_count = 0
    for gid, segments in sorted(by_gid.items()):
        segments.sort(key=lambda item: (item["camera_id"], item["points"][0]["time"]))
        for index, segment in enumerate(segments, 1):
            points = segment["points"]
            segment.update(
                segment_id=index,
                start_frame=points[0]["frame"],
                end_frame=points[-1]["frame"],
                start_time=points[0]["time"],
                end_time=points[-1]["time"],
                point_count=len(points),
            )
        segment_count += len(segments)
        trajectories.append({
            "global_id": gid,
            "start_time": min(item["start_time"] for item in segments),
            "end_time": max(item["end_time"] for item in segments),
            "point_count": sum(item["point_count"] for item in segments),
            "cameras": sorted({item["camera_id"] for item in segments}),
            "segments": segments,
        })

    generated_at = datetime.now(timezone.utc).timestamp()
    document = {
        "schema_version": 1,
        "type": "offline_video_trajectories",
        "generated_at": generated_at,
        "store_id": sid,
        "job_id": run,
        "coordinate_unit": "pixel",
        "coordinate_origin": "top_left_x_right_y_down",
        "source": {
            "tracks": "tracks.jsonl",
            "mapping": "id_mapping.json",
            "identity_mode": mapping.get("identity_mode"),
            "timing_mode": mapping.get("timing_mode"),
            "frame_index_base": mapping.get("frame_index_base"),
            "cameras": [cameras[key] for key in sorted(cameras)],
        },
        "summary": {
            "identities": len(trajectories),
            "segments": segment_count,
            "points": accepted,
            "source_observations": scanned,
            "rejected": rejected,
        },
        "trajectories": trajectories,
    }
    path = video_trajectory_path(repo, sid, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = path.with_suffix(".meta.json")
    metadata = {
        "job_id": run,
        "mode": "video",
        "generated_at": generated_at,
        "summary": document["summary"],
    }
    temporary = metadata_temporary = None
    try:
        temporary = _write_temporary(path, document)
        metadata_temporary = _write_temporary(metadata_path, metadata)
        os.replace(temporary, path)
        os.replace(metadata_temporary, metadata_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if metadata_temporary is not None:
            metadata_temporary.unlink(missing_ok=True)
    return document


def list_files(repo, sid):
    repo.store(sid)
    folder = repo.root / "trajectories" / sid
    results = []
    if not folder.is_dir():
        return results
    for path in folder.glob("*-video.meta.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if not RUN_RE.fullmatch(value.get("job_id", "")):
                continue
            results.append({
                "job_id": value["job_id"],
                "mode": "video",
                "generated_at": value["generated_at"],
                "summary": value["summary"],
            })
        except (OSError, ValueError, KeyError, TypeError):
            continue
    for path in folder.glob("*-layout-*.meta.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if (
                not RUN_RE.fullmatch(value.get("job_id", ""))
                or type(value.get("layout_version")) is not int
            ):
                continue
            results.append({
                "job_id": value["job_id"],
                "mode": "floorplan",
                "layout_version": value["layout_version"],
                "generated_at": value["generated_at"],
                "summary": value["summary"],
            })
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(results, key=lambda item: item["generated_at"], reverse=True)
