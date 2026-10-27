"""Standalone showroom API/UI. Does not import or load tracking/model internals."""

import asyncio
from contextlib import asynccontextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sqlite3
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
import uuid
import warnings

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from modules.showroom.client import TrackingClient
from modules.showroom.repository import Repository
from modules.showroom.reports import bounds, generate
from modules.showroom.regions import (
    analyze_regions,
    load_region_config,
    region_analysis_path,
    save_region_config,
)
from modules.showroom.trajectories import (
    generate as generate_trajectory,
    generate_video as generate_video_trajectory,
    list_files as list_trajectories,
    trajectory_path,
    video_trajectory_path,
)
from modules.showroom.schemas import (
    StoreCreate,
    LayoutCreate,
    BindingCreate,
    BindingPause,
    RoleSet,
    TrajectoryCreate,
    TrajectoryWorkflowCreate,
    RegionAnalysisCreate,
)
from modules.showroom.service import Service

PREFIX = "/api/showroom/v1"
STATIC = Path(__file__).parent / "static"
ROOT = Path(__file__).resolve().parents[2]


def create_app(data_root=None, client=None, background=True):
    root = Path(
        data_root
        or os.environ.get("MTMC_SHOWROOM_DATA_DIR", ROOT / "web_data" / "showroom")
    ).resolve()
    upstream = client or TrackingClient(
        os.environ.get("MTMC_TRACKING_URL", "http://127.0.0.1:8765")
    )
    proxy_upload_limit = int(
        os.environ.get("MTMC_SHOWROOM_MAX_UPLOAD_MB", "2048")
    ) * 1024 * 1024

    @asynccontextmanager
    async def lifespan(app):
        root.mkdir(parents=True, exist_ok=True)
        handle = (root / ".server.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                handle.write(b"0")
                handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise RuntimeError("展车数据目录已有服务运行，请使用单 worker。") from None
        repo = None
        service = None
        try:
            repo = Repository(root)
            service = Service(repo, upstream)
            app.state.repo, app.state.service = repo, service
            if background:
                service.start()
            yield
        finally:
            if service:
                await asyncio.to_thread(service.close)
            if repo:
                repo.close()
            handle.close()

    app = FastAPI(title="MTMC 独立展车分析", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=[
            v.strip()
            for v in os.environ.get(
                "MTMC_SHOWROOM_ALLOWED_HOSTS", "127.0.0.1,localhost,::1,testserver"
            ).split(",")
        ],
    )

    @app.middleware("http")
    async def boundary(request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if request.headers.get("x-mtmc-client") != "web" or (
                origin and urlsplit(origin).netloc != request.headers.get("host")
            ):
                return JSONResponse(
                    {"detail": "仅允许同源请求，并需要 X-MTMC-Client: web。"},
                    status_code=403,
                )
            # Video proxy uploads are streamed to a bounded temporary file by their route.
            if request.url.path != PREFIX + "/tracking/uploads":
                limit = (
                    8 * 1024 * 1024
                    if request.url.path.endswith("/floorplans")
                    else 1024 * 1024
                )
                parts, size = [], 0
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        return JSONResponse({"detail": "上传内容过大。"}, status_code=413)
                    parts.append(chunk)
                request._body = b"".join(parts)
        response = await call_next(request)
        response.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            }
        )
        return response

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail": "门店或所请求的数据不存在。"}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)[:300]}, status_code=422)

    @app.exception_handler(sqlite3.Error)
    async def database_error(request, exc):
        return JSONResponse(
            {"detail": "分析存储暂不可用，请检查磁盘空间和服务日志。"}, status_code=503
        )

    def repo():
        return app.state.repo

    def upstream_error(exc):
        if isinstance(exc, HTTPError):
            detail = None
            try:
                value = json.loads(exc.read(1024 * 1024))
                detail = value.get("detail") if isinstance(value, dict) else None
            except (OSError, ValueError, TypeError):
                pass
            code = exc.code if 400 <= exc.code < 500 else 503
            return HTTPException(code, detail or "追踪服务拒绝了请求。")
        return HTTPException(
            503, "追踪服务或画面暂不可用，请确认服务地址、任务和摄像头状态。"
        )

    def remote(method, *args):
        try:
            return getattr(upstream, method)(*args)
        except (HTTPError, URLError, OSError, TimeoutError) as exc:
            raise upstream_error(exc) from None

    def analyze_saved_video_regions(sid, run):
        """Rebuild region statistics from the regions saved before tracking."""
        region_config = load_region_config(repo(), sid, run)
        if not region_config:
            return None
        return analyze_regions(
            repo(), sid, run, RegionAnalysisCreate(
                min_visit_seconds=region_config["min_visit_seconds"],
                max_gap_seconds=region_config["max_gap_seconds"],
                regions=region_config["regions"],
            )
        )

    def safe_job(job):
        return {
            key: job.get(key)
            for key in (
                "id", "mode", "status", "created_at", "finished_at", "message",
                "error", "progress", "processed_frames", "total_frames",
                "identity_count", "fps", "cameras", "artifacts",
            )
        }

    @app.get(PREFIX + "/health")
    def health():
        service = app.state.service
        return {
            "status": "ok",
            "tracking_url": upstream.base_url,
            "last_poll": service.last_poll,
            "last_reports": service.last_reports,
            "worker_error": service.error,
            "features": "memory_only",
            "max_upload_bytes": proxy_upload_limit,
        }

    @app.get(PREFIX + "/stores")
    def stores():
        return {"stores": repo().stores()}

    @app.post(PREFIX + "/stores", status_code=201)
    def create_store(body: StoreCreate):
        return repo().create_store(body.model_dump())

    @app.post(PREFIX + "/stores/{sid}/floorplans", status_code=201)
    async def upload(sid: str, request: Request):
        repo().store(sid)
        content = await request.body()

        def normalize():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(BytesIO(content)) as source:
                        if (
                            source.format not in ("PNG", "JPEG")
                            or source.width * source.height > 12_000_000
                        ):
                            raise ValueError(
                                "仅支持不超过 1200 万像素的 PNG / JPEG 平面图。"
                            )
                        source.load()
                        normalized = ImageOps.exif_transpose(source).convert("RGB")
                        output = BytesIO()
                        normalized.save(output, format="PNG")
                        return output.getvalue(), normalized.size
            except (
                UnidentifiedImageError,
                OSError,
                Image.DecompressionBombWarning,
                Image.DecompressionBombError,
            ):
                raise ValueError("图片损坏、格式不支持或尺寸过大。") from None

        data, (width, height) = await asyncio.to_thread(normalize)
        aid = uuid.uuid4().hex
        path = root / "floorplans" / f"{aid}.png"
        try:
            with path.open("xb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            with repo().transaction() as db:
                db.execute(
                    "INSERT INTO assets VALUES(?,?,?,?)", (aid, sid, width, height)
                )
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return {"id": aid, "width": width, "height": height}

    @app.get(PREFIX + "/stores/{sid}/floorplans/{aid}.png")
    def floorplan(sid: str, aid: str):
        repo().asset(sid, aid)
        return FileResponse(root / "floorplans" / f"{aid}.png", media_type="image/png")

    @app.get(PREFIX + "/stores/{sid}/layouts")
    def layouts(sid: str):
        repo().store(sid)
        return {"layouts": repo().layouts(sid)}

    @app.post(PREFIX + "/stores/{sid}/layouts", status_code=201)
    def publish(sid: str, body: LayoutCreate):
        return repo().publish_layout(sid, body)

    @app.post(PREFIX + "/tracking/uploads", status_code=201)
    async def tracking_upload(request: Request, filename: str):
        name = Path(filename.replace("\\", "/")).name[:200]
        if Path(name).suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
            raise HTTPException(415, "仅支持 MP4 / AVI / MOV / MKV / WEBM / M4V。")
        upstream_limit = int(remote("health").get("max_upload_bytes", proxy_upload_limit))
        limit = min(proxy_upload_limit, upstream_limit)
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > limit:
            raise HTTPException(413, "单个视频超过上传大小限制。")
        staging = root / "proxy_uploads"
        staging.mkdir(exist_ok=True)
        temporary = staging / f"{uuid.uuid4().hex}.part"
        size = 0
        try:
            with temporary.open("xb") as output:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, "单个视频超过上传大小限制。")
                    if shutil.disk_usage(root).free < len(chunk) + 64 * 1024 * 1024:
                        raise HTTPException(507, "展车服务磁盘剩余空间不足。")
                    output.write(chunk)
            if size == 0:
                raise HTTPException(400, "上传文件为空。")
            try:
                return await asyncio.to_thread(upstream.upload_file, temporary, name)
            except (HTTPError, URLError, OSError, TimeoutError) as exc:
                raise upstream_error(exc) from None
        finally:
            temporary.unlink(missing_ok=True)

    @app.get(PREFIX + "/tracking/uploads/{upload_id}/frame.jpg")
    def tracking_upload_frame(upload_id: str):
        try:
            content = upstream.upload_frame(upload_id)
        except (HTTPError, URLError, OSError, TimeoutError, ValueError) as exc:
            raise upstream_error(exc) from None
        return Response(content, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get(PREFIX + "/tracking/uploads")
    def tracking_uploads():
        return {
            "uploads": [
                {key: item.get(key) for key in ("id", "name", "size", "created_at")}
                for item in remote("uploads")
            ]
        }

    @app.get(PREFIX + "/tracking/jobs")
    def jobs(mode: str = "online"):
        if mode not in ("online", "offline"):
            raise HTTPException(422, "任务类型仅支持 online / offline。")
        # Only safe metadata crosses the module boundary, never stream addresses.
        return {
            "jobs": [
                safe_job(j)
                for j in remote("jobs")
                if j["mode"] == mode
            ]
        }

    @app.get(PREFIX + "/stores/{sid}/trajectory-workflows")
    def trajectory_workflows(sid: str):
        return {"workflows": repo().trajectory_workflows(sid)}

    @app.post(PREFIX + "/stores/{sid}/trajectory-workflows", status_code=202)
    def create_trajectory_workflow(sid: str, body: TrajectoryWorkflowCreate):
        repo().store(sid)
        videos = sorted(body.videos, key=lambda item: item.camera_id)
        camera_ids = [item.camera_id for item in videos]
        if camera_ids != list(range(len(videos))):
            raise ValueError("当前追踪链路要求摄像头编号从 0 开始连续选择。")
        job = remote(
            "offline",
            [item.upload_id for item in videos],
            {"offline_output_size": body.offline_output_size},
        )
        try:
            workflow = repo().create_trajectory_workflow(
                sid,
                job["id"],
                [item.model_dump() for item in videos],
                job["status"],
                generate=body.generate_trajectory,
                trajectory_mode="video",
            )
            if body.regions:
                save_region_config(repo(), sid, job["id"], body)
        except Exception:
            try:
                upstream.stop_job(job["id"])
            except Exception:
                pass
            raise
        return {"workflow": workflow, "job": safe_job(job)}

    @app.get(PREFIX + "/stores/{sid}/trajectory-workflows/{run}")
    def trajectory_workflow(sid: str, run: str):
        workflow = repo().trajectory_workflow(sid, run)
        job = remote("job", run)
        status, error = job["status"], job.get("error")
        if (
            status == "completed"
            and workflow["generate"]
            and workflow["status"] not in ("completed", "mapping_failed")
        ):
            try:
                if workflow["trajectory_mode"] == "video":
                    generate_video_trajectory(repo(), upstream, sid, run)
                    analyze_saved_video_regions(sid, run)
                else:
                    generate_trajectory(repo(), upstream, sid, run, workflow["layout"])
                status, error = "completed", None
            except ValueError as exc:
                status, error = "mapping_failed", str(exc)[:300]
            except (HTTPError, URLError, OSError, TimeoutError) as exc:
                raise upstream_error(exc) from None
        elif status in ("failed", "cancelled"):
            error = error or job.get("message")
        workflow = repo().update_trajectory_workflow(sid, run, status, error)
        return {
            "workflow": workflow,
            "job": safe_job(job),
            "trajectory": (
                {
                    "job_id": run,
                    "mode": workflow["trajectory_mode"],
                    "layout_version": workflow["layout"],
                }
                if status == "completed" and workflow["generate"] else None
            ),
        }

    @app.post(PREFIX + "/stores/{sid}/trajectory-workflows/{run}/stop")
    def stop_trajectory_workflow(sid: str, run: str):
        repo().trajectory_workflow(sid, run)
        job = remote("stop_job", run)
        workflow = repo().update_trajectory_workflow(sid, run, job["status"])
        return {"workflow": workflow, "job": safe_job(job)}

    @app.get(PREFIX + "/tracking/jobs/{run}/cameras/{camera}/frame.jpg")
    def snapshot(run: str, camera: int):
        return Response(remote("frame", run, camera), media_type="image/jpeg")

    @app.get(PREFIX + "/stores/{sid}/bindings")
    def bindings(sid: str):
        repo().store(sid)
        return {"bindings": repo().bindings(sid)}

    @app.post(PREFIX + "/stores/{sid}/bindings", status_code=201)
    def bind(sid: str, body: BindingCreate):
        repo().bind(sid, remote("job", body.job_id))
        return {"bindings": repo().bindings(sid)}

    @app.post(PREFIX + "/stores/{sid}/bindings/{run}/pause")
    def pause(sid: str, run: str, body: BindingPause):
        repo().pause(sid, run, body.paused)
        return {"bindings": repo().bindings(sid)}

    @app.get(PREFIX + "/stores/{sid}/live")
    def live(sid: str):
        return repo().live(sid)

    @app.post(PREFIX + "/stores/{sid}/roles")
    def role(sid: str, body: RoleSet):
        repo().role(sid, body.run_id, body.global_id, body.role)
        return {"status": "ok"}

    @app.get(PREFIX + "/stores/{sid}/trajectories")
    def trajectories(sid: str):
        return {"trajectories": list_trajectories(repo(), sid)}

    @app.post(PREFIX + "/stores/{sid}/trajectories", status_code=201)
    def create_trajectory(sid: str, body: TrajectoryCreate):
        try:
            if body.layout_version is None:
                document = generate_video_trajectory(repo(), upstream, sid, body.job_id)
                analyze_saved_video_regions(sid, body.job_id)
                return document
            return generate_trajectory(repo(), upstream, sid, body.job_id, body.layout_version)
        except (HTTPError, URLError, OSError, TimeoutError):
            raise HTTPException(
                503, "无法读取离线追踪产物，请确认追踪服务仍在运行。"
            ) from None

    @app.get(PREFIX + "/stores/{sid}/trajectories/{run}/video")
    def video_trajectory(sid: str, run: str, download: bool = False):
        path = video_trajectory_path(repo(), sid, run)
        if not path.is_file():
            raise HTTPException(404, "视频轨迹 JSON 尚未生成。")
        return FileResponse(
            path,
            media_type="application/json",
            filename=f"video-trajectories-{run[:8]}.json" if download else None,
        )

    @app.get(PREFIX + "/stores/{sid}/trajectories/{run}/video/regions")
    def video_regions(sid: str, run: str, download: bool = False):
        path = region_analysis_path(repo(), sid, run)
        if not path.is_file():
            return {"analysis": None}
        if download:
            return FileResponse(
                path,
                media_type="application/json",
                filename=f"video-region-analysis-{run[:8]}.json",
            )
        try:
            return {"analysis": json.loads(path.read_text(encoding="utf-8"))}
        except (OSError, ValueError):
            raise HTTPException(500, "区域统计 JSON 无法读取。") from None

    @app.post(
        PREFIX + "/stores/{sid}/trajectories/{run}/video/regions",
        status_code=201,
    )
    def create_video_regions(sid: str, run: str, body: RegionAnalysisCreate):
        return analyze_regions(repo(), sid, run, body)

    @app.post(PREFIX + "/stores/{sid}/trajectories/{run}/video/regions/recompute")
    def recompute_video_regions(sid: str, run: str):
        analysis = analyze_saved_video_regions(sid, run)
        if analysis is None:
            raise HTTPException(404, "该任务没有处理前保存的区域配置。")
        return analysis

    @app.get(PREFIX + "/stores/{sid}/trajectories/{run}/{version}")
    def trajectory(sid: str, run: str, version: int, download: bool = False):
        path = trajectory_path(repo(), sid, run, version)
        if not path.is_file():
            raise HTTPException(404, "轨迹 JSON 尚未生成。")
        return FileResponse(
            path,
            media_type="application/json",
            filename=(
                f"floorplan-trajectories-{run[:8]}-layout-{version}.json"
                if download else None
            ),
        )

    @app.get(PREFIX + "/stores/{sid}/reports")
    def reports(sid: str):
        repo().store(sid)
        with repo().lock:
            rows = repo().db.execute(
                "SELECT day,MAX(revision) AS revision,MAX(generated) AS generated FROM reports WHERE store=? GROUP BY day ORDER BY day DESC LIMIT 366",
                (sid,),
            )
            return {"reports": [dict(r) for r in rows]}

    @app.post(PREFIX + "/stores/{sid}/reports/{day}")
    def report(sid: str, day: str):
        return generate(repo(), sid, day)

    @app.get(PREFIX + "/stores/{sid}/reports/{day}.{format}")
    def download(sid: str, day: str, format: str, download: bool = False):
        bounds(day, repo().store(sid)["timezone"])
        if format not in ("html", "json"):
            raise HTTPException(404, "报告格式仅支持 HTML / JSON。")
        with repo().lock:
            row = (
                repo()
                .db.execute(
                    "SELECT * FROM reports WHERE store=? AND day=? ORDER BY revision DESC LIMIT 1",
                    (sid, day),
                )
                .fetchone()
            )
            if row is None:
                raise HTTPException(404, "该日报尚未生成。")
            content = row["html"] if format == "html" else row["payload"]
        headers = (
            {"Content-Disposition": f'attachment; filename="showroom-{day}.{format}"'}
            if download
            else {}
        )
        return Response(
            content,
            media_type="text/html" if format == "html" else "application/json",
            headers=headers,
        )

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.mount("/ui", StaticFiles(directory=ROOT / "ui"), name="shared-ui")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app
