"""Public tracking HTTP client. No imports from web or tracking internals."""

import json
import re
from urllib.parse import urlencode, urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class TrackingClient:
    def __init__(self, base_url):
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("追踪服务地址必须是无凭据的 HTTP/HTTPS 根地址。")
        self.base_url = base_url.rstrip("/")
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def get(self, path):
        with self.opener.open(self.base_url + path, timeout=3) as response:
            content = response.read(2 * 1024 * 1024 + 1)
            if len(content) > 2 * 1024 * 1024:
                raise ValueError("追踪响应超出限制。")
            return json.loads(content)

    def post(self, path, value, timeout=10):
        content = json.dumps(value, ensure_ascii=False).encode("utf-8")
        request = Request(
            self.base_url + path,
            data=content,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(content)),
                "X-MTMC-Client": "web",
            },
        )
        with self.opener.open(request, timeout=timeout) as response:
            result = response.read(2 * 1024 * 1024 + 1)
            if len(result) > 2 * 1024 * 1024:
                raise ValueError("追踪响应超出限制。")
            return json.loads(result)

    def jobs(self):
        return self.get("/api/jobs")["jobs"]

    def job(self, job_id):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise ValueError("无效任务编号。")
        return self.get("/api/jobs/" + job_id)

    def health(self):
        return self.get("/api/health")

    def uploads(self):
        return self.get("/api/uploads")["uploads"]

    def upload_file(self, path, filename):
        name = str(filename).replace("\\", "/").rsplit("/", 1)[-1][:200]
        if not name:
            raise ValueError("视频文件名无效。")
        size = path.stat().st_size
        with path.open("rb") as source:
            request = Request(
                self.base_url + "/api/uploads?" + urlencode({"filename": name}),
                data=source,
                method="POST",
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(size),
                    "X-MTMC-Client": "web",
                },
            )
            with self.opener.open(request, timeout=300) as response:
                content = response.read(1024 * 1024 + 1)
                if len(content) > 1024 * 1024:
                    raise ValueError("上传响应超出限制。")
                return json.loads(content)

    def offline(self, upload_ids, options=None):
        payload = {"upload_ids": upload_ids}
        if options:
            payload["options"] = options
        return self.post("/api/jobs/offline", payload, timeout=30)

    def upload_frame(self, upload_id):
        if not re.fullmatch(r"[a-f0-9]{32}", upload_id):
            raise ValueError("无效上传文件编号。")
        with self.opener.open(
            f"{self.base_url}/api/uploads/{upload_id}/frame.jpg", timeout=30
        ) as response:
            data = response.read(8 * 1024 * 1024 + 1)
            if len(data) > 8 * 1024 * 1024 or not data.startswith(b"\xff\xd8"):
                raise ValueError("无法读取视频预览画面。")
            return data

    def stop_job(self, job_id):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise ValueError("无效任务编号。")
        return self.post(f"/api/jobs/{job_id}/stop", {})

    def events(self, job_id, cursor):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise ValueError("无效任务编号。")
        return self.get(
            "/api/jobs/"
            + job_id
            + "/events?"
            + urlencode({"cursor": cursor, "limit": 500})
        )

    def frame(self, job_id, camera_id):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id) or not 0 <= camera_id <= 10000:
            raise ValueError("无效任务或摄像头编号。")
        with self.opener.open(
            f"{self.base_url}/api/jobs/{job_id}/cameras/{camera_id}/frame.jpg",
            timeout=3,
        ) as response:
            data = response.read(8 * 1024 * 1024 + 1)
            if len(data) > 8 * 1024 * 1024 or not data.startswith(b"\xff\xd8"):
                raise ValueError("无法读取 JPEG 画面。")
            return data

    def artifact_lines(self, job_id, name, max_bytes=512 * 1024 * 1024):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id) or name != "tracks.jsonl":
            raise ValueError("无效任务或轨迹产物名称。")
        total = 0
        with self.opener.open(
            f"{self.base_url}/api/jobs/{job_id}/artifacts/{name}", timeout=30
        ) as response:
            while True:
                line = response.readline(1024 * 1024 + 1)
                if not line:
                    break
                total += len(line)
                if len(line) > 1024 * 1024 or total > max_bytes:
                    raise ValueError("轨迹日志超出安全读取限制。")
                try:
                    yield line.decode("utf-8")
                except UnicodeDecodeError:
                    raise ValueError("轨迹日志不是有效 UTF-8。") from None

    def artifact_json(self, job_id, name):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id) or name != "id_mapping.json":
            raise ValueError("无效任务或映射产物名称。")
        return self.get(f"/api/jobs/{job_id}/artifacts/{name}")
