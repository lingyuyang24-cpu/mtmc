# MTMC 多摄像头行人追踪与重识别

使用 **YOLO11 + Deep SORT + TransReID** 检测和追踪行人，并在不同摄像头之间关联同一个人的全局身份（GID）。支持嵌入式 Web 工作台、实时视频流和离线视频文件。

新增可独立运行的 **4S 店展车分析模块**：人工上传平面图、标定摄像头与展车区域，消费在线追踪结果，分析区域停留与回访，按自然日生成 HTML／JSON 日报。启动及使用方法见第 8 节。当前为可联调的第一版，不等同于已通过门店现场验收。

每个摄像头都有独立的本地跟踪器；跨摄像头关联由 ReID 外观特征完成。GID 是模型推断的轨迹身份，不代表经过认证的真实人员身份。

## 1. 快速启动网页

先获取项目：

```bash
git clone https://github.com/lingyuyang24-cpu/mtmc.git
cd mtmc
```

仓库包含源码、网页、测试与示例展示素材，不包含模型权重、输入视频、运行结果或虚拟环境。首次运行前请按下方“模型文件”准备权重。

以下命令在项目的 `mtmc` 目录执行，建议使用 Python 3.12（已验证），推理依赖要求 Python 3.10 或更高版本。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-web.txt
python serve.py
```

Windows 激活虚拟环境时使用 `.venv\Scripts\activate`。如果项目已有可用的 `.venv`，直接激活、安装 Web 依赖并启动即可，无需重新创建。

打开 [本地工作台](http://127.0.0.1:8765/)。前端 HTML、CSS、JavaScript 由 FastAPI 直接提供，**无需 Node.js、npm 或单独启动前端服务**。交互式接口文档位于 [接口文档](http://127.0.0.1:8765/docs)，OpenAPI 描述位于 `/openapi.json`；接口文档页面的第三方静态资源可能需要联网，工作台自身不依赖 CDN。

默认仅监听本机。改变端口：

```bash
python serve.py --port 9000
```

模型在点击“开始追踪”后由独立子进程加载，网页和接口不会等待模型加载才启动。页面显示“权重就绪”仅表示所需文件存在，不等于模型已经加载成功。

### 模型文件

Web 工作台使用本地 YOLO11 检测权重和 TransReID MSMT17 权重，**不自动下载模型，也不接受浏览器指定的模型路径或 Python 适配器**。

默认位置：

```text
mtmc/
├── yolo11l.pt
└── external/transreid/
    ├── repo/
    └── weights/vit_transreid_msmt.pth
```

缺少 TransReID 时，先在联网环境中准备：

```bash
python transreid_adapter.py --download --variant msmt17
```

缺少 YOLO 权重时，可在联网环境执行以下命令下载，随后将文件保存在项目根目录：

```bash
python -c "from ultralytics import YOLO; YOLO('yolo11l.pt')"
```

权重和 TransReID 源码准备完成后，离线视频追踪无需联网；实时模式仅需能够访问对应的视频流。默认自动选择 CUDA，否则使用 CPU；有 NVIDIA GPU 时请安装与驱动兼容的 PyTorch。当前默认推理路径不会自动选择 Apple MPS。

## 2. 页面使用

左侧纵向导航依次为“实时在线”“离线追踪”“展车分析”，当前模块高亮，右侧显示对应内容。在线／离线在当前工作台切换并保留已填写的流地址和已选文件；展车入口切换到独立服务，展车页面也提供相同的左侧导航。切换模块不会停止后台任务。可通过 `/?mode=online` 或 `/?mode=offline` 直接进入对应追踪模块。未配置展车服务地址时，展车入口仍显示但不可用，配置方式见第 8 节。

### 选择追踪版本

实时在线和离线追踪共用“追踪版本”选择器，每个任务从下面三种方案中选择一种。

| 网页选项 | 检测 | 特征与身份关联 | 接入代码 |
| --- | --- | --- | --- |
| 原版 MTMC（Legacy，默认） | YOLO11 | TransReID、DeepSORT、Legacy 全局身份管理 | [pipeline.py](web/pipeline.py) |
| CrossMOT 原版（MVTracker） | CrossMOT | 作者的单镜和跨镜特征与 MVTracker | [tracking_engines.py](web/tracking_engines.py) |
| 新版 GMT | GMT | GMT 特征与 GTA | [tracking_engines.py](web/tracking_engines.py) |

#### 已能运行 Legacy 时，启用 CrossMOT 原版与 GMT

拉取项目更新后，CrossMOT 和 GMT 的推理源码已随仓库提供。把另行收到的两个权重放到以下位置，再在原来的 Python 环境中运行 `python serve.py`。

| 网页追踪版本 | 权重放置位置（相对仓库根目录） |
| --- | --- |
| CrossMOT 原版（MVTracker） | `external/trackers/CrossMOT_repro/CrossMOT/models/model_last/model_last.pth` |
| 新版 GMT | `external/trackers/GMT_repro/weights/GMT_DIVO.pth` |

拉取更新后，这两个目录中各有一个 README。把对应的权重文件放在同一目录下，保留原文件名。权重留在本地，由 Git 忽略。CrossMOT 和 GMT 需要可用的 NVIDIA CUDA 环境；已有 CUDA 版 PyTorch 与 torchvision 可继续使用。如果点击开始追踪时提示缺少 Python 库，在同一个环境中补装后重试：

```bash
python -m pip install -r requirements-trackers.txt
```

已有其它目录中的模型可继续使用 `MTMC_CROSSMOT_ROOT`、`MTMC_CROSSMOT_WEIGHTS`、`MTMC_GMT_ROOT`、`MTMC_GMT_WEIGHTS` 指定位置。如果已有独立的模型环境，可通过 `MTMC_EXTERNAL_TRACKER_PYTHON` 指定其 Python。源码版本与兼容改动见[第三方源码说明](external/trackers/README.md)。

CrossMOT 和 GMT 离线按各视频从开头计时的相对时间配对画面，导出保留各自源视频的时间和帧号。多机位同时拍摄的素材需提前对齐。CrossMOT 的在线和离线任务同时记录检测、关联耗时和已分配的身份数。

Windows 上的 CrossMOT 使用共享内存传送原始帧。离线追踪同时预读每路下一张已消耗的画面。该路径保留视频配对、检测和匹配顺序，前端诊断中的解码耗时表示追踪线程实际等待解码的时间。

离线按各视频的相对时间配对，因此请从同一录制时刻裁齐各路起点。两套新增方案在线取各路最新画面，按接收时间配对，暂时缺画的摄像头在后续画面抵达后继续参与。GMT 在线身份需要在最近五次关联中至少出现三次才发布为 GID，确认前显示灰色框。GMT 离线成片应用模型配置中的最短轨迹筛选。两套新增方案可使用网页的离线视频清晰度设置，追踪参数来自各自的模型配置。

### 实时在线追踪

1. 选择“实时在线”。
2. 填写一个或多个 RTSP、HTTP 或 HTTPS 视频流地址，点击“添加视频流”继续增加，也可逐路移除。
3. 可展开“追踪参数”调整检测置信度、跨镜匹配阈值和特征提取批大小。
4. 点击“开始在线追踪”，等待模型加载。每路摄像头独立显示追踪画面、帧数和连接状态。
5. 点击“停止任务”释放视频流，并下载已经写出的 `tracks.jsonl` 轨迹日志。

输入数量不写死，输入顺序决定从 0 开始的 `camera_id`。GID 仅在同一任务内有效，不跨任务继承。实际可承载路数取决于内存、显存、分辨率、网络与推理速度。HTTP/HTTPS 必须指向 OpenCV 可以解码的视频流，不是摄像头管理网页。

Web 在线采用独立拉流、连续原画发布、模型推理三条路径。拉流线程不等待模型，每路推理队列最多保留 30 帧且不超过 64 MiB；短时积压按顺序处理，超出上限才丢弃最旧的待推理帧并累计计数，不会无限增加内存或延迟。RTSP 使用 TCP，Web 不启用 `nobuffer`。断流自动尝试重连；某一路异常不立刻终止其他摄像头，所有流长时间没有新画面则报告失败。

每路画面上方为 WebSocket 连续原画，下方为对应推理帧的模型标注，标注约每秒刷新一次。两者刻意分开：慢推理不会降低原画帧率，也不会把旧框叠到不对应的新帧上。灰色 `GID:?` 表示身份尚未确认。页面显示已收帧数、已推理帧数、排队帧数、推理溢出帧数、播放发布丢帧和标注耗时。在线默认只保存轨迹日志与最新标注图；需要录像可使用命令行 `--output`。

连续播放按收到的帧时间调度，浏览器逐帧解码、绘制并确认；单个浏览器最多一帧待确认。短缓冲吸收抖动，慢观众不会阻塞其他观众或拉流。每路编码输入缓存上限 60 帧/32 MiB，进程间传输上限 64 张压缩图，服务端共享缓存上限 512 张/32 MiB。只有发生积压溢出才跳帧；新连接从接近实时的位置加入，不补放历史。页面隐藏时暂停原画连接以释放资源，恢复可见后重连。

### 离线视频追踪

1. 选择“离线视频”。
2. 一次选择或拖入多个视频；也可以继续添加、移除文件。
3. 原版 MTMC 默认使用“整段轨迹融合”。处理时预览显示每个机位的局部 ID，全部视频结束后统一生成全局 ID、标注视频和轨迹日志。需要在预览时看到全局 ID，可选择“直接 GID”。
4. 检测分辨率可选 640（速度优先）或 1280（准确率优先，默认）等档位。结果视频清晰度单独设置，默认最高 1920×1080。选择并行路数后点击“开始离线追踪”。
5. 完成后可选择“逐帧回放（不主动跳帧）”或“播放器回放”，也可下载视频与身份映射。

支持 MP4、AVI、MOV、MKV、WEBM、M4V 扩展名，实际是否可读取决于文件编码与本机 PyAV/FFmpeg。文件不能解码时会报告任务失败。单文件默认上限 2 GiB，可由环境变量修改；文件数量不写死。重复选择同名、同大小、同修改时间的文件会在页面去重。

上传文件使用服务器生成的唯一 ID 保存，不会因同名文件相互覆盖。每个文件视为一个摄像头，按所选顺序编号；不同分辨率、长度和帧率的视频分别处理。MP4 保留逐帧顺序和相对时间戳；为兼容 H.264 的 YUV420 格式，奇数宽高会补一列/行黑边。轨迹日志的边框坐标仍以源视频像素为准，`id_mapping.json` 同时记录源尺寸和输出尺寸。不同摄像头不假定做过硬件同步。

原版 MTMC 的两种 Web 离线模式都支持 1–4 路并行推理，默认 2 路。“直接 GID”让每路顺序解码、检测和提取特征，再按各路视频的相对时间先后更新全局身份。同一时刻按摄像头编号处理。每个输入帧都参与追踪，单路 MP4 和多路总览保留媒体时间。总览在任一摄像头有新画面时更新，其余机位显示最近一帧。`id_mapping.json` 的 `composite.fps` 记录标称编码帧率，各帧的实际播放时刻由 MP4 时间戳决定。多机位素材应先对齐录制起点。

每个推理工作线程在自己的线程内创建并持有独立 YOLO 和 TransReID 模型，处理下一段视频时复用；每个视频有独立的跟踪器、解码器、特征库和临时记录。由于 TransReID 初始化涉及共享模块导入路径，模型初始化受锁保护，但实际检测和 ReID 推理不共用一把锁。并行会增加模型内存/显存占用，不保证并行路数越多就越快；显存不足或 CPU 资源紧张时选 1 路或减小特征提取批大小。[Ultralytics 模型线程安全说明](https://docs.ultralytics.com/guides/yolo-thread-safe-inference/)

整段轨迹融合（API 值 `posthoc`）第一遍逐帧检测、追踪和抽样外观特征，统一分配身份后第二遍并行生成标注 MP4。直接 GID（`streaming`）读取一次源视频，每帧做完身份决策后即交给对应的 MP4 编码线程。

任一路失败会取消尚未启动的视频，并让其他工作线程在检查点停止，保留原始错误；用户取消同样作用于整批任务。帧数与时间戳校验、原生 MP4 和逐帧回放机制保持不变。此并行参数仅用于 Web/API 离线处理，原有 `demo.py` 命令行流程不受影响。

结果文件：

| 文件 | 内容 |
| --- | --- |
| `tracking.mp4` | 多摄像头总览；随清晰度使用 640×360、960×540 或 1280×720 的单路画面拼接 |
| `camera-1.mp4`、`camera-2.mp4` 等 | H.264 全局 ID 标注视频；可选流畅 720p、默认清晰 1080p、超清 1440p 或各路源尺寸 |
| `id_mapping.json` | 身份生成方式、摄像头、本地 ID、内部数字轨迹 ID、全局 ID、起止帧和样本数 |
| `tracks.jsonl` | 每行一条目标观察：摄像头、帧号、时间、本地/全局 ID、边框、特征质量及拒绝原因 |
| `global_decisions.jsonl` | 直接 GID 模式的候选距离、重连确认、冷却重试、复核与纠错决策日志 |

新任务提供两种回放方式：

- **逐帧回放：**按 MP4 时间戳逐帧读取，通过 WebSocket 发送 JPEG，浏览器绘制后确认，才读取下一帧。负载较高时放慢速度，不主动跳帧追赶；隐藏页面时暂停绘制和取帧，重新可见后继续。页面显示实际绘制帧数，结束时核对总帧数。当前从头回放，不支持拖动；下载文件使用任务选择的输出分辨率。
- **播放器回放：**使用原生 MP4 播放器，支持 Range 分段读取、播放缓冲、暂停、拖动进度和倍速（取决于浏览器控件）。首播先等一秒可播缓冲或浏览器确认数据充足。画面下方显示浏览器报告的解码帧数和丢弃帧数；浏览器可能为保持实时速度主动丢弃显示帧，逐帧检查请用上一种模式。

MP4 使用 `faststart`，不必下载完整文件才开始播放；编码不抽帧，写完后核对编码帧数与处理帧数。容器声明了帧数时，会与实际解码帧数核对；解码出错或两阶段模式的两遍帧数不一致都会报告失败，不发布半成品。结果视频不保留音轨。

已有历史任务仅有 AVI 时仍提供原 MJPEG 兼容回放，不自动修改已有结果；重新运行该离线任务即可生成新的 MP4。

**保帧边界：**离线处理不主动抽帧，播放帧率与模型推理耗时解耦。在线“原画播放完整”和“模型逐帧处理”是不同指标：模型速度长期低于输入速度时，有限内存下无法同时做到逐帧推理、低延迟和无限连续运行。网络/摄像头在解码前丢失的帧无法从 OpenCV 的本地序号统计得知；浏览器或硬件过载也可能丢弃显示帧，因此不能承诺任意网络、硬件和路数下绝对零丢帧。

### 任务管理与停止

- 一个服务同时运行一个追踪任务，在线与离线共用该限制。再次提交会返回 HTTP 409；这不限制同一个离线任务内通过“离线并行路数”控制的视频并行。
- 页面关闭或刷新不会停止后台任务，重新打开后可从“最近任务”查看进度和结果。
- 点击停止先请求正常结束；若解码器或模型调用没有响应，约 5 秒后强制终止子进程。只有已经完整生成并登记的结果文件可下载，停止时的部分结果不等于完整追踪结果。
- 任务信息持久化在磁盘上，列表显示最近 50 个任务。服务重启后保留历史结果，将未结束任务标记为中断，不自动恢复推理。

## 3. 后端与接口

```text
浏览器页面（同源 HTTP API）
    ↓ 上传 / 启动 / 查询 / 停止 / 预览 / 下载
FastAPI + 单任务管理器（持久化任务 JSON）
    ↓ 独立推理子进程
YOLO11 → 每摄像头 Deep SORT → TransReID 特征
    ├── 在线：多帧确认、身份复核、流重连、最新画面
    └── 离线：全轨迹融合、二次视频渲染、结果文件
```

任务状态为 `starting → running → completed / failed`，主动停止时为 `stopping → cancelled`。

所有写入接口必须带上 `X-MTMC-Client: web` 请求头；浏览器另外必须同源。该请求头是跨站请求防护的一部分，**不是用户认证或访问令牌**。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/api/health` | 服务、权重文件状态、上传限制、当前任务 |
| POST | `/api/uploads?filename=xxx.mp4` | 上传一个原始二进制视频，返回上传 ID |
| POST | `/api/jobs/online` | 用自定义数量的流地址启动在线任务 |
| POST | `/api/jobs/offline` | 用自定义数量的上传 ID 启动离线任务 |
| GET | `/api/jobs` | 最近任务 |
| GET | `/api/jobs/{id}` | 状态、进度、摄像头统计和结果列表 |
| POST | `/api/jobs/{id}/stop` | 停止任务，重复请求安全 |
| GET | `/api/jobs/{id}/cameras/{camera_id}/frame.jpg` | 最新追踪画面 |
| GET | `/api/jobs/{id}/cameras/{camera_id}/video.mp4` | 原生 MP4 播放，支持 HTTP Range / 206 |
| WebSocket | `/api/jobs/{id}/cameras/{camera_id}/live` | 连续原画；同源握手，每帧 JSON 元数据 + JPEG，客户端绘制后回传序号字符串 |
| WebSocket | `/api/jobs/{id}/cameras/{camera_id}/frames` | 离线逐帧回放；同源握手、逐帧确认，不跳帧；EOF 返回 ended 与总帧数 |
| GET | `/api/jobs/{id}/cameras/{camera_id}/replay.mjpeg` | 已完成的离线视频回放 |
| GET | `/api/jobs/{id}/artifacts/{name}` | 下载该任务已登记的结果 |

上传使用原始二进制流，不是 multipart 表单；浏览器逐文件发送，后端分块写磁盘，不把整个文件读入内存。接口示例：

```bash
curl -X POST "http://127.0.0.1:8765/api/uploads?filename=camera1.mp4" \
  -H "X-MTMC-Client: web" -H "Content-Type: application/octet-stream" \
  --data-binary @videos/init/camera1.mp4
```

启动离线任务，替换下面的上传 ID：

```bash
curl -X POST http://127.0.0.1:8765/api/jobs/offline \
  -H "X-MTMC-Client: web" -H "Content-Type: application/json" \
  -d '{"upload_ids":["第一个上传ID","第二个上传ID"],"options":{"confidence":0.35,"reid_threshold":0.30,"batch_size":4,"min_reid_frames":10,"offline_workers":2}}'
```

启动在线任务：

```bash
curl -X POST http://127.0.0.1:8765/api/jobs/online \
  -H "X-MTMC-Client: web" -H "Content-Type: application/json" \
  -d '{"streams":[{"name":"入口","url":"rtsp://camera-a/live"},{"name":"走廊","url":"rtsp://camera-b/live"}],"options":{"confidence":0.35,"reid_threshold":0.30,"batch_size":4}}'
```

错误状态：400 参数/空文件错误，403 跨站或缺少请求头，404 资源不存在，409 任务冲突，413 上传或参数过大，415 文件扩展名不支持，422 参数验证失败，507 磁盘空间不足。模型或视频解码错误会写入任务的 `failed` 状态，需查询任务结果，而不是只看启动接口的 HTTP 202。

### 参数和部署配置

网页参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `confidence` | 0.20 | 检测置信度，范围 0.05–1 |
| `detector_imgsz` | 1280 | 检测输入尺寸，网页也提供 640、960 和 1536 |
| `reid_threshold` | 0.35 | 归一化特征余弦距离阈值，越小越保守 |
| `batch_size` | 2 | ReID 批大小，API 支持 1–32，低内存时调小 |
| `offline_identity_mode` | `posthoc` | 原版 MTMC 离线默认整段轨迹融合，指定 `streaming` 可逐帧生成 GID |
| `min_reid_frames` | 10 | 离线轨迹融合最少有效特征帧，范围 1–64；不影响在线模式 |
| `offline_workers` | 2 | 离线同时处理的视频数，整数 1–4；实际不超过输入文件数，超出路数的文件排队；1 为串行，不影响在线模式 |

原版 MTMC 的局部轨迹默认需 3 次命中才能确认。允许失联时长 `tracker_max_age_seconds` 默认为 2 秒，设为 0 时使用 `tracker_max_age` 指定的帧数，默认 30 帧。

服务器环境变量：

| 变量 | 默认值 / 用途 |
| --- | --- |
| `MTMC_DATA_DIR` | 项目下 `web_data`，存放上传、任务、中间记录与结果 |
| `MTMC_MAX_UPLOAD_MB` | 2048，单文件大小上限，按 MiB 计算 |
| `MTMC_UPLOAD_RETENTION_HOURS` | 168，已上传源文件的保留小时数；0 表示不自动清理 |
| `MTMC_FAILED_JOB_RETENTION_HOURS` | 168，失败和取消任务目录的保留小时数；0 表示不自动清理 |
| `MTMC_CPU_THREADS` | 2，PyTorch CPU 推理线程数 |
| `MTMC_DETECTOR` | 项目下 `yolo11l.pt`，可信的本地 YOLO 权重 |
| `MTMC_TRANSREID_REPO` | 项目下 `external/transreid/repo` |
| `MTMC_TRANSREID_WEIGHTS` | 项目下 `external/transreid/weights/vit_transreid_msmt.pth` |
| `MTMC_ALLOWED_HOSTS` | 默认允许本机主机名；内网访问时填写允许的 IP/域名，逗号分隔，不含端口 |

需要内网访问时，管理员可配置允许的主机名并显式监听网络接口：

```bash
MTMC_ALLOWED_HOSTS=127.0.0.1,localhost,192.168.1.20 python serve.py --host 0.0.0.0
```

将示例 IP 换成服务器实际 IP。此服务没有用户登录和权限隔离；流地址可访问服务器能够到达的网络，因此**只应向受信任用户开放**。不要直接暴露到公网。多用户或公网部署需另加认证网关、TLS、上传配额和网络访问限制。

HTTP 服务默认单 worker，并对数据目录加进程锁；不要使用多个 Uvicorn worker 启动共享同一个目录。离线视频并行在线程池中完成，仍在同一个可整体终止的任务子进程内，不会另外遗留视频子进程。流地址只在任务内存中使用，不写入任务 JSON，也不会回显到参数验证错误；第三方解码器的原始输出在推理子进程中被屏蔽，以避免泄露流密码。对外错误只返回经过处理的信息。

上传源文件以及失败、取消任务默认保留 168 小时，服务空闲时每小时清理一次；正在运行的任务不会参与清理。已完成任务不会自动删除，也没有磁盘总配额，长期使用仍应定期备份并清理不再需要的完成任务。输出目录已加入 `.gitignore`。

## 4. 原有命令行入口

Web 功能不替代原有脚本。只使用命令行时可安装较少的依赖：

```bash
python -m pip install -r requirements-runtime.txt
```

历史 `requirements.txt` 保留了旧训练库和 TensorFlow 时代的版本约束，不建议用于当前推理环境。

### 离线视频

```bash
python demo.py --videos videos/init/camera1.mp4 videos/init/camera2.mp4 \
  --detector yolo11l.pt --reid-backend transreid \
  --encoder-batch-size 4 --reid-batch-size 4 \
  --reid-threshold 0.30 --reid-margin 0.05 --reid-gallery-size 32
```

默认输出到 `videos/output/`：

- `tracking.avi`：融合前的数字轨迹 ID。
- `Complete.avi`：融合后的全局 ID。
- `tracking_side_by_side.avi`、`Complete_side_by_side.avi`：多路输入的并排展示。
- `tracking.txt`：旧版八列记录。
- `id_mapping.json`：摄像头、本地轨迹、数字轨迹与全局 ID 映射。

旧版 `tracking.txt` 字段为 `拼接后的帧号(从1开始), tracking_id, x1, y1, x2, y2, 原宽度, 原高度`，**不是 MOTChallenge 标准十列格式**。评测前需要按摄像头拆分并转换格式。映射文件中的每路起止帧从 0 开始。并排视频按第一路帧率展示，不构成严格时间同步。

命令行离线脚本仍保留原有整段视频内存处理方式；长视频、多文件优先使用 Web 流式离线流程。Web 和命令行复用检测、跟踪与融合模块，但采样和输出组织不同，不能假定结果逐位一致。

### 在线视频流

```bash
python demo_stream.py --streams rtsp://camera-a/live rtsp://camera-b/live \
  --display false --output videos/output/live.avi \
  --track-log videos/output/live.jsonl
```

也可用本地文件测试在线算法。需要完整逐帧覆盖时使用有界队列：

```bash
python demo_stream.py --streams videos/init/camera1.mp4 videos/init/camera2.mp4 \
  --stream-mode queue --stream-queue-size 30 --display false \
  --output videos/output/test.avi --track-log videos/output/test.jsonl
```

`latest` 为最新帧策略，`queue` 按解码顺序处理。低延迟 FFmpeg 的 `nobuffer` 选项只对全网络流输入生效，避免本地文件丢帧。命令行合成录像固定为 25 FPS，不等于实际推理速度。

在线日志包含 `camera_id, frame, timestamp, local_id, global_id, bbox, feature_quality`。帧号取自拉流线程，时间戳取自本机接收时间。未确认的全局 ID 为 `null`。Web 离线“直接 GID”的帧号从 1 开始，日志时间等于任务共同起点加上该路相对媒体时间。整段轨迹融合、CrossMOT 和 GMT 的帧号从 0 开始，时间相对各路首帧。各模式的起始帧号记录在 `id_mapping.json` 的 `frame_index_base` 字段中。

### 可选模型后端

命令行还支持 Torchreid、自定义 ReID 和 torchvision 检测器；Web 页面目前固定使用 YOLO + TransReID。

```bash
python demo.py --videos videos/init/camera1.mp4 \
  --reid-backend torchreid --reid-weights model_data/models/model.pth

python demo.py --videos videos/init/camera1.mp4 \
  --detector-backend torchvision --detector fasterrcnn_resnet50_fpn

python demo.py --videos videos/init/camera1.mp4 \
  --reid-backend custom --custom-reid-name my_reid_model
```

Torchreid 训练库可能额外需要 TensorBoard、h5py、imageio 等依赖。自定义模型目录格式见 [自定义 ReID 说明](custom_reid_models/README.md)。只加载来自可信来源的权重和 Python 适配器。

## 5. 身份关联与准确率控制

### 共同逻辑

- 修正 RGB/BGR 通道约定，保留检测置信度。
- 默认沿用检测器内部 NMS，不重复删除重叠框。
- 可用 `--post-nms nms --nms-max-overlap 0.4` 做额外的按分数排序 IoU NMS 对照。
- 零向量、NaN、Inf 等无效外观特征不进入特征库，由运动/IoU 匹配兜底。
- 不同输入摄像头采用独立本地跟踪器；内部轨迹键为 `(camera_id, local_id)`。

### 离线融合

整段轨迹融合先比较完整轨迹的外观，优先合并证据最强的一对，再用更新后的代表特征复核剩余轨迹。同一摄像头内时间重叠的两人始终分开。如果两个互斥身份与同一轨迹的匹配得分过于接近，该轨迹保留独立身份。短轨迹和无有效特征的轨迹也各自保留编号。

### 在线确认与复核

单镜轨迹刚出现时会在内存中暂存清晰、遮挡少的外观特征，默认每条最多 4 份。局部轨迹稳定后，用当前人框剔除外观不一致的样本。只有当前画面和早期样本各自都明确匹配到其他机位的同一个已知身份时，才将这些样本用于首次全局身份确认。中途漏检会清空暂存样本。首次分配仍需满足最短观察时间，同机位的多个候选仍需通过竞争和歧义检查。

原版 MTMC 在线和离线“直接 GID”共用内存中的身份库。检索按块计算全部身份原型的距离。同一机位两人同时争取同一个 GID，优先比较外观证据。候选距离过于接近时保留待确认，后续清晰画面可完成匹配。设置了 `tracker_max_age_seconds` 时，超过时限的断流会结束旧局部轨迹，恢复后重新核对身份。CrossMOT 和 GMT 会暂时移出未按时送帧的机位，接收恢复后自动重新参与同步。

| 命令行参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--global-confirm-windows` | 3 | 复用现有 GID 前，需要连续多个不重叠特征窗口确认 |
| `--global-feature-aggregate-frames` | 5 | 每个质量加权特征窗口的有效观察数 |
| `--global-revalidate-threshold` | 0.4 | 外观不一致时暂停特征库更新 |
| `--global-revalidate-windows` | 3 | 连续不一致后评估纠错或撤销试用期重连 |
| `--global-revalidate-reassign-threshold` | 0.35 | 连续多个窗口支持同一替代身份时的纠错上限 |
| `--global-revalidate-reassign-margin` | 0.06 | 替代身份相对当前身份必须保持的距离优势 |
| `--global-pending-timeout` | 10 秒 | 释放没有新增有效证据的停滞候选 |
| `--same-camera-reconnect-timeout` | 8 秒 | 普通位置重连候选的最大媒体时间间隔 |
| `--same-camera-short-reconnect-timeout` | 3 秒 | 短遮挡后允许使用上一条稳定局部轨迹原始位置的时间间隔 |
| `--same-camera-short-reconnect-distance` | 0.5 | 短遮挡重连允许的检测框中心移动比例 |
| `--same-camera-short-reconnect-reid-threshold` | 0.65 | 短遮挡候选检索上限；后续聚合确认仍使用约 0.46 的独立上限 |
| `--same-camera-reconnect-confirm-threshold` | 0.38 | 候选进入 GID 前必须满足的独立严格阈值 |
| `--same-camera-reconnect-probation-windows` | 2 | 重连后正式写入 Gallery 前的干净观察窗口数 |
| `--same-camera-reconnect-retry-seconds` | 2 秒 | 位置候选失败后的短暂冷却；到期后允许清晰特征重新证明原 GID |
| `--tracker-max-age-seconds` | 2 秒 | 按媒体/采集时间换算本地轨迹丢失帧数；0 表示只用帧数 |
| `--global-feature-min-box-height-ratio` | 0.067 | 低分辨率视频按画面高度缩放固定框高下限 |
| `--global-feature-max-occlusion` | 0.2 | 与其他人物重叠过高时跳过 ReID 入库，但继续保留跟踪框 |
| `--global-feature-min-visibility` | 0.65 | 检测框相对近期轨迹突然缩短时跳过 ReID 入库 |

新身份仍需满足 `--global-delay` 和 `--global-min-features`。位置重连先用较宽阈值检索候选，再用滚动窗口确认；遮挡后的最初坏裁剪不会立即否决整条新轨迹。短遮挡使用新局部轨迹刚出现时的检测框判断断点位置，不会因等待特征确认期间人物继续行走而丢失入口连续性。间隔不超过 0.75 秒且入口位置足够近时，可在受控上限内接受较大的姿态变化；随后试用期检查新片段自身是否连续，一致后才把新姿态写入 Gallery。失败候选只在冷却期内排除，之后可凭新证据重试，冷却期间也允许明确的其他身份胜出。试用期持续不一致会恢复原位置状态并撤销绑定。短遮挡分支接受持续时间足够长，或已经积累足够多高质量特征的前序局部轨迹；它不会放宽跨摄像头关联。同一摄像头同一帧内对 GID 做排他占用，避免两个人使用同一全局 ID；不同摄像头可共享身份。离线文件使用共同起点的媒体时间，重连窗口不再随推理速度变化。

TransReID 推理固定使用 `cam_label=0`，不会把新视频的摄像头编号误当成 MSMT17 训练摄像头编号。未假定摄像头拓扑或跨镜行走时间限制。

余弦阈值变小通常会减少错误合并，但也可能造成身份碎片化。离线 `--reid-distance euclidean` 与在线 `--global-distance euclidean` 都使用归一化向量的普通欧氏距离，不是旧版离线的平方欧氏距离；切换距离度量时必须重新标定全部相关阈值。

## 6. 测试与评估

离线并行回归额外验证实际推理/编码重叠执行、模型线程隔离与复用、并行度上限、串行/并行的 ID 和日志及逐帧画面一致性、可变时间戳，以及取消/单路失败后的资源释放。

```bash
python -m unittest discover -s tests -v
python -m compileall -q web serve.py demo.py demo_stream.py deep_sort
```

测试覆盖重叠检测、无效特征、独立摄像头跟踪、多帧确认、错误重连、身份漂移、低帧率候选、离线多视频融合、实际文件解码，以及 Web 上传、状态、取消、并发限制、持久化、预览与下载。媒体回归还覆盖 90 帧/30 FPS 完整编码、可变时间戳、奇数分辨率、截断帧数检查、有界队列溢出统计、慢推理不阻塞原画发布、HTTP Range，以及慢客户端的 WebSocket 顺序回放、断开和同源校验。自动测试使用确定性检测/特征输出，不需要下载权重。

真实模型的流程验证与场景准确率评测是两件事。回归测试通过不代表在现场视频上的准确率已经提高某个百分比。建议建立包含遮挡、相似衣着、远距离行人和跨摄像头移动的标注集，固定输入并逐项比较漏检、ID 切换、错误合并和漏关联。

### 身份检索优化的跨镜匹配对照

基线为 `c1b411b`。测试取 EPFL Laboratory 六人序列的 0、1 号机位，分别重放源帧区间 `[1200, 1700)` 和 `[1950, 2950)`。原视频为 25 FPS，本次评估每隔 5 帧做一次 YOLO11l、TransReID 和局部追踪，两版身份算法使用相同的观测和默认阈值。每 25 帧使用一次人工标注。[EPFL 数据与标定说明（Fleuret 等）](https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/)

先用机位标定把人工脚点和头顶投影到画面，在单个机位把检测框底边中心与人工脚点做一对一匹配，最大误差为投影身高的 30%。两个机位内共有 275 个同人配对机会，其中 190 对在两路都能对应到局部轨迹。正确配对要求两路给同一人分配相同且已确认的 GID。召回率以全部 275 对为分母，精确率以两路都能对应到标注的已输出配对为分母。表中 F1 是跨镜配对精确率与召回率的调和平均。

| 匹配方式 | 正确配对 | 错配 | 精确率 | 召回率 | 配对 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 在线及离线直接 GID，基线 | 66 | 7 | 90.4% | 24.0% | 37.9% |
| 在线及离线直接 GID，本次 | 66 | 7 | 90.4% | 24.0% | 37.9% |
| 离线两阶段融合，基线 | 115 | 6 | 95.0% | 41.8% | 58.1% |
| 离线两阶段融合，本次 | 122 | 9 | 93.1% | 44.4% | 60.1% |

另以 256 个身份、每人 3 个 3840 维原型做 48 次热检索。单次检索的中位耗时由 22.83 毫秒降到 0.63 毫秒，48 次查询的前三名顺序全部一致。不同帧率、在线断流恢复、候选打平和长视频身份导出的回归用例在 `tests/test_cross_camera_matching.py`。

在两个已知身份先同框、再分别出现在另一机位的模拟测试中，交替使用清晰外观和暂时无法区分的外观。320 次观测里，正确绑定由 195 次增至 210 次，错误绑定由 55 次降至 0 次，待确认由 70 次增至 110 次。

在本机 CPU 上，以相同的 YOLO11l、1280 输入尺寸和 TransReID 处理 EPFL 双路各 32 帧。含模型加载、追踪和 MP4 输出的用时从串行的 65.1 秒缩短到最终版本两路并行的 59.1 秒，两版均导出 64 帧。另在 25 FPS 双流模拟中让一路中断 6 秒，另一路送入 CrossMOT/GMT 共用同步器的帧数从 46 增至 148，两路恢复后重新配对。该同步测试使用零耗时的模拟引擎。

本地 90 帧、30 FPS 的单路素材在模型预热后，基线两次用时 36.9 秒和 38.6 秒，最终版本用时 38.7 秒。两版都写出 90 帧，176 条观测的局部 ID、全局 ID 和边框逐条一致。总览时长由 3.6 秒修正为源视频的 3.0 秒。

### 首次身份确认与离线默认模式复测

复测取同一组 EPFL 双机位录像，共 300 组画面、60 个标注时刻、275 次同人配对机会。下表的精确率把所有输出的同 ID 配对计入分母，包括无法在两侧都对上人工标注的配对。在线比较初始特征复用前后，离线比较旧默认“直接 GID”和新默认“整段轨迹融合”实际导出的轨迹日志。

| 检测尺寸 | 在线正确配对 | 在线配对精确率 | 在线配对 F1 | 离线默认配对 F1 |
| --- | ---: | ---: | ---: | ---: |
| 1280 | 66 → 72 | 81.5% → 81.8% | 37.1% → 39.7% | 37.1% → 49.6% |
| 640 | 59 → 65 | 79.7% → 79.3% | 33.8% → 36.4% | 33.8% → 67.4% |

从首次输出局部轨迹到拿到首个全局 ID，以两版都拿到 ID 的轨迹配对统计。1280 档的 36 条轨迹平均由 2.85 秒降到 2.62 秒，640 档的 37 条由 3.47 秒降到 3.16 秒。640 档还多确认了 1 条轨迹，标注中可辨认的错配也从 8 次增加到 9 次。

在 Apple M1 Pro、CPU 4 线程上，用真实权重分别完整运行 300 组画面。每组从两路已解码画面开始，依次完成检测、特征提取和身份匹配。1280 档吞吐由每秒 0.329 组变为 0.324 组，640 档由每秒 0.807 组变为 0.863 组。每个配置计时一次。

离线回放复用同一批真实 YOLO11l 和 TransReID 输出，经两路工作线程生成视频和日志。这组 360×288 的原始录像在 640 档融合成功 151 对，在 1280 档融合成功 98 对。解码检查两段素材的每路视频和总览，分别为 100 帧和 200 帧，逐帧时间戳与 5 FPS 输入一致。

另取第二段开头的 20 组画面运行真实离线任务，使用默认两路并行和 1080p 输出。从读取视频、加载权重到最终 MP4 写完，1280 档旧默认直接 GID 用时 41.1 秒，新默认整段融合用时 39.9 秒。640 档两者均约 17.5 秒。

## 7. 主要目录

```text
serve.py                 # Web 启动入口
serve_showroom.py         # 独立展车服务入口，默认 8766
tracking_contracts/      # 通用、版本化追踪事件；无展车业务依赖
ui/                      # 两个服务共用的左侧导航样式，不含业务逻辑
modules/showroom/         # 展车专属配置、存储、统计、调度、API 与页面
web/
  app.py                 # HTTP API、同源防护、上传、静态页面、回放
  schemas.py             # 参数校验
  jobs.py                # 独立进程任务调度与磁盘持久化
  worker.py              # 模型加载、状态报告、预览编码
  pipeline.py            # 在线与流式离线推理流程
  media.py               # 保留时间戳的 MP4、独立原画编码与有界播放缓存
  static/                # 嵌入式中文页面
demo.py                  # 原有离线命令行入口
demo_stream.py           # 在线命令行入口、流读取、单摄像头跟踪
torch_detector.py        # YOLO / torchvision 检测适配
global_identity.py       # 在线全局身份管理
offline_association.py   # 离线轨迹融合
reid_backends/           # ReID 后端注册与适配
transreid_adapter.py     # TransReID 源码、权重与推理适配
deep_sort/               # 单摄像头多目标跟踪
tests/                   # 自动回归测试
web_data/                # 运行时数据，不提交版本控制
```

## 8. 独立展车分析（4S 店第一版）

### 模块边界

```text
在线追踪进程（唯一模型实现、内存特征）
    → tracking_contracts：不含特征向量的帧观察与健康事件
    → 追踪服务只读 HTTP 事件接口
    → modules/showroom：独立消费、标定映射、区域停留、日报

离线轨迹页
    → 展车服务的受限上传代理
    → 追踪服务公共上传／离线任务接口（仍使用唯一模型实现）
    → 完成后按用户选择读取 tracks.jsonl 并生成分摄像头视频轨迹 JSON
    → 已有平面图与标定时，也可另行生成平面图轨迹 JSON
```

展车模块不导入追踪私有类、不复制模型、不读取追踪数据目录、不加载 PyTorch。在线统计只读事件接口；离线轨迹的一键流程仅通过追踪服务的公共 HTTP 接口转发上传、创建／停止离线任务并读取公开产物。升级追踪算法后，只要保持这些公共协议兼容，展车模块就会使用新的追踪结果。业务统计准确性仍需现场验证。

**特征向量仍只保存在追踪进程内存。** 展车 SQLite 保存的是门店、布局、位置与停留区间、消费游标、统计、人工角色和日报，不保存外观特征。报告不包含特征向量。追踪重启后不能恢复原有身份；统计身份键为 `run_id + global_id`，跨运行可能重复计人，报告会提示。

### 启动两个独立服务

在已有项目虚拟环境中安装展车依赖：

```bash
python -m pip install -r requirements-showroom.txt
```

终端一启动原追踪工作台，并显示展车入口：

```bash
python serve.py --showroom-url http://127.0.0.1:8766
```

终端二启动展车服务：

```bash
python serve_showroom.py --tracking-url http://127.0.0.1:8765
```

- 追踪工作台：[http://127.0.0.1:8765](http://127.0.0.1:8765/)
- 展车分析：[http://127.0.0.1:8766](http://127.0.0.1:8766/)
- 展车接口文档：[http://127.0.0.1:8766/docs](http://127.0.0.1:8766/docs)

两个服务可以独立启停。停止展车服务不停止追踪；再次启动后从持久化游标补读。仅使用追踪时，照旧执行 `python serve.py`，无需运行展车服务。每个数据目录只允许单进程、单 worker；不能用多个 Uvicorn worker 共享此 SQLite 目录。

若分析部署在另一台机器，可单独安装 `requirements-showroom.txt`，无需下载模型。`--tracking-url` 是分析服务器访问追踪 API 的地址，`--showroom-url` 是用户浏览器访问展车页面的地址，两者不要混淆。

### 页面配置流程

1. **创建门店**：填写名称、时区、营业时间和有效停留阈值。默认 `Asia/Shanghai`，09:00–18:00，停留阈值 10 秒。本版营业时段必须在同一天内。
2. **上传平面图**：接受 PNG／JPEG，最多 8 MiB、1200 万像素；服务校验并去除元数据后保存 PNG。填写图片所覆盖矩形的实际宽高（米），去掉图外页边留白。坐标原点在左上，右为 X，下为 Y。
3. **绘制展车区域**：填写稳定的车辆编号、名称、车型，在平面图点选至少三点形成关注区域。应覆盖车辆周围可站立的位置，不能只圈车身。支持继续添加多个展车；重叠区域不会强行归属。
4. **摄像头标定**：先在实时概览选择在线任务，再读取摄像头画面；也可上传截图。输入摄像头编号及原视频宽高。每组先点摄像头画面中的地面点，再点平面图对应位置，至少四组分散、非共线的点；点击“保存摄像头标定”，可继续添加其他摄像头。预览缩放会换算回原视频坐标，手工截图禁止裁剪。
5. **发布布局**：确认生效时间。首次配置可早于任务开始；已有数据时只允许对尚未处理的未来数据生效。发布时检查多边形与标定有效性。拟合误差不是现场定位精度，四点标定必须额外用独立测点验收。
6. **绑定在线任务**：核对各任务摄像头编号（按流输入顺序从 0 开始）。绑定后持续补读日志，实时图显示最近 10 秒的观察。新追踪任务需重新确认并绑定，不自动套用身份。暂停／恢复只影响分析消费者。
7. **查看日报**：选择门店日期生成当前草稿或补算历史日报，查看／下载 HTML 及同版本 JSON。当前人员可标记为员工或访客；角色修改后重新生成相关日报。

### 离线视频轨迹

“离线轨迹”页可以直接上传多路摄像头视频，不要求上传平面图或进行标定。每个视频需明确选择对应摄像头编号；当前追踪链路要求从 0 开始连续选择，例如 0、1、2。页面顺序上传文件并创建原有高准确率离线任务，同时显示处理进度。勾选“处理完成后生成轨迹图”时，任务完成后自动生成并载入分摄像头视频轨迹；取消勾选则只生成原有追踪视频、`tracks.jsonl` 和身份映射等结果。

视频轨迹以各摄像头最后一张模型标注画面为背景，使用检测框底边中心作为人物脚点。页面以两列自适应卡片网格同时显示全部摄像头，每张卡片可单独放大／还原，并可统一筛选 GID；同一 GID 在不同摄像头中的轨迹分别绘制，不把不同画面坐标直接连成一条线。超过门店 `max_gap` 的断检、局部轨迹编号变化或摄像头变化都会创建新轨迹段。

页面同时保留“使用已经完成的离线任务”入口。默认从原任务生成视频轨迹，不重新运行检测、Deep SORT 或 ReID。若已经配置平面图和摄像头标定，可在此选择标定方案，额外生成原有的平面图轨迹。

视频轨迹保存在 `trajectories/{store_id}/{job_id}-video.json`，坐标单位为原视频像素。可选平面图轨迹仍保存在 `trajectories/{store_id}/{job_id}-layout-{version}.json`，坐标单位为米。两者都包含任务、来源元数据、排除计数、GID、摄像头、帧号、时间、坐标和质量，不包含特征向量；重新生成会原子替换派生文件，不修改原始 `tracks.jsonl`。离线视频缺少可靠的绝对录制起始时间，因此不纳入按自然日计算的展车日报。

勾选“处理前标注统计区域”后，每路待处理视频会先显示本地预览。可拖动时间滑块选择清晰画面，并像截图选区一样按住鼠标拖出一个或多个矩形区域，再修改区域名称。区域坐标按画面宽高归一化，并在开始追踪时随任务保存到 `trajectories/{store_id}/{job_id}-video-regions-config.json`。追踪和轨迹 JSON 完成后，系统自动计算区域结果，无需再次画区域或点击计算。结果保存在 `trajectories/{store_id}/{job_id}-video-regions.json`，包括每个区域的去重 GID 人数、访问次数、累计人物停留、断检未知时间以及逐 GID 访问明细。

区域使用检测框底边中心判断。相邻、正常间隔且都位于区域内的观察才累计有效停留；短时缺失可保留为同一次访问，但缺失秒数单列为未知且不加入停留，超过配置的断检上限后拆成新访问。同一 GID 多次进入只计一个人，访问次数和停留时间分别累加。人数仍依赖 GID 稳定性；总停留是“人·秒”，两人同时各停留 10 秒记为 20 秒。区域按摄像头独立统计，重叠区域分别计数。

配置支持导出／导入 JSON；图片 ID 是当前门店的上传资产 ID，跨服务搬迁配置需先上传平面图并替换 ID。日报中的布局带生效版本，不覆盖历史布局。

### 统计口径与每日调度

- 用人员框底边中点近似脚点，通过地面单应变换映射平面图。只在标定控制点凸包内归属车辆；图像尺寸变化、脚点截断、无可靠特征质量、未标定或区域重叠记为未知。
- 只累计连续帧、同一身份、同一车区的已观测时间。空帧、跳帧和超出 `max_gap`（默认 2 秒）的间隔不补计停留。近邻片段可归为同一访问段，但其中断档单列为未知秒数，不加到有效秒数。
- 同运行同 GID 的多镜头、同车区停留取时间并集，避免重复计时；同一身份同时归属不同展车的冲突区间全部剔除。回访需要达到停留阈值、观察到离开，并满足默认 15 秒离开间隔。
- 日报包括全部配置展车（含零观察展车）、车型、人员会话、停留、中位时长、回访、逐次访问明细、小时分布、平面图区域、摄像头覆盖和缺失说明。没有观测的小时标记未知，不当作零客流。车辆区域停留不等于视线或购买意愿。
- 按门店时区自然日 `[00:00, 次日00:00)` 截断跨日停留。营业时间只用于覆盖率分母，日报仍包含当天全部已收到数据。展示的是访问片段，不是经过入口验证的新到店次数。
- 服务运行时，**当地时间 00:10 后**生成昨日报告，并每分钟检查近 30 天自门店创建以来的日期，补算未生成／有数据变化的日报。停机期间不运行调度，重启后补算；更早日期可手动生成。不会创建系统 cron，也不会发送外部通知。
- HTML 与 JSON 在同一数据库事务、同一报告修订中保存；无输入变化不重复增版，有迟到数据、角色变化或质量变化则产生新修订。下载接口返回该日期最新修订。今日标记草稿，过去日期分为已完成、数据不完整、无有效数据；“已完成”不是准确率保证。

### 数据与运行配置

| 配置 | 默认值 / 作用 |
| --- | --- |
| `MTMC_SHOWROOM_DATA_DIR` | `web_data/showroom`，独立业务 SQLite 与上传平面图 |
| `MTMC_TRACKING_URL` | `http://127.0.0.1:8765`，追踪公共 API 地址，可用启动参数覆盖 |
| `MTMC_SHOWROOM_URL` | 不设置时原工作台不显示展车入口，可用 `serve.py --showroom-url` 设置 |
| `MTMC_SHOWROOM_ALLOWED_HOSTS` | `127.0.0.1,localhost,::1,testserver`；内网部署需指定实际访问主机 |
| `MTMC_SHOWROOM_MAX_UPLOAD_MB` | `2048`，一键离线轨迹的单文件代理上限；还会服从追踪服务自身上限 |
| `serve_showroom.py --host / --port` | 默认 `127.0.0.1 / 8766` |

业务库为 `web_data/showroom/showroom.sqlite3`，平面图在其下的 `floorplans/`。在线事件日志由追踪服务拥有，位于各任务的 `events/`，按 16 MiB 或小时分段，以已同步到磁盘的 manifest 暴露游标；空帧也输出事件。写入队列最多 2048 条且不超过 16 MiB，磁盘慢或队列满时记录事件丢弃数，**不会无限阻塞追踪，也不承诺日志零丢失**。相机本身未传到服务器的帧无法从本日志恢复。

本版不自动删除业务数据、图片、报告或追踪日志。需监控磁盘并制定保留期；删除源日志会使尚未消费的历史无法补读。备份时应先停止展车服务，再备份整个展车目录（含 SQLite 的 WAL／SHM，如存在）并保留相应追踪日志。不要在服务运行时仅复制主 `.sqlite3` 文件。正式保留删除及在线备份流程留待下一阶段，不会擅自清理原有项目数据。

### API 与扩展点

追踪事件接口：`GET /api/jobs/{job_id}/events?cursor=0:0&limit=250`。返回 `schema_version=1`、普通观察、下一游标、是否读到已保存日志末尾、丢弃数及上游状态；不输出向量或视频源地址。**旧任务没有此日志，需要升级后新建在线任务**。当前命令行 `demo_stream.py` 不提供此 Web 事件接口。

展车 API 前缀：`/api/showroom/v1`。写请求需要 `X-MTMC-Client: web`，浏览器写入需同源。

| 路径 | 方法与用途 |
| --- | --- |
| `/stores` | GET 门店列表；POST 创建门店 |
| `/stores/{id}/floorplans` | POST 原始 PNG／JPEG 二进制 |
| `/stores/{id}/layouts` | GET 版本；POST 发布标定、车辆配置 |
| `/tracking/uploads` | POST 流式转发离线视频到追踪服务 |
| `/tracking/jobs` | GET 上游任务列表；`?mode=offline` 查询离线任务 |
| `/stores/{id}/bindings` | GET 绑定列表；POST 绑定在线任务 |
| `/stores/{id}/bindings/{run}/pause` | POST `{"paused":true/false}` |
| `/stores/{id}/live` | GET 最近位置与消费状态 |
| `/stores/{id}/trajectories` | GET 已生成轨迹；POST 从完成的离线任务生成轨迹 JSON |
| `/stores/{id}/trajectories/{run}/video` | GET 查看分摄像头视频轨迹；`?download=true` 下载 JSON |
| `/stores/{id}/trajectories/{run}/video/regions` | GET 查看自动生成的区域统计；POST 供接口调用方基于已有轨迹重新计算；`?download=true` 下载 JSON |
| `/stores/{id}/trajectories/{run}/{version}` | GET 查看平面图轨迹；`?download=true` 下载 JSON |
| `/stores/{id}/trajectory-workflows` | GET 一键任务；POST 按摄像头映射创建离线追踪，可同时提交处理前矩形区域 |
| `/stores/{id}/trajectory-workflows/{run}` | GET 进度，并在追踪完成后自动生成轨迹及区域统计 |
| `/stores/{id}/trajectory-workflows/{run}/stop` | POST 停止一键离线轨迹任务 |
| `/stores/{id}/roles` | POST 人工标记 `run_id / global_id / role` |
| `/stores/{id}/reports` | GET 最近最多 366 个日期的报告索引 |
| `/stores/{id}/reports/{YYYY-MM-DD}` | POST 生成／更新日报 |
| `/stores/{id}/reports/{YYYY-MM-DD}.html` 或 `.json` | GET 最新修订；`?download=true` 下载附件 |

模块目录内：`client.py` 管上游边界，`repository.py` 管业务存储与幂等消费，`geometry.py` 管几何映射，`reports.py` 管业务统计和报告，`service.py` 管消费与日调度，`app.py` 与 `static/` 管接口和页面。未来替换业务存储不必修改追踪模型；特征数据库适配属于未来追踪侧工作，本版没有实现。

### 已验证及仍需现场完成

专项测试执行：`python -m unittest discover -s tests -p test_showroom.py -v`。覆盖事件轮转与游标、实际 HTTP 协议联通、原子回滚、去重、断帧、跨车冲突、暂停续算、员工排除、日报修订、跨午夜及夏令时、每日补算、上传与同源边界；不加载模型。

实时消费和按日统计仍只绑定 Web 在线任务；离线任务已支持处理完成后的分摄像头视频轨迹和可选平面图轨迹，但因缺少绝对录制起始时间，不接入按自然日展车统计。尚未实现跨运行身份恢复、员工自动识别、视线／开门／坐入识别、录像证据索引、历史重新标定回放、生产认证权限和自动数据清理。默认接收时间也不是硬件同步时间。上线前需完成实店标定、独立标注准确率验收、容量与长时间故障测试，以及访问控制、备份和现场告知安排。**不要直接暴露在公网。**

## 致谢与参考

项目基于多摄像头行人追踪与 ReID 相关开源工作演进，感谢以下项目：

- [原始多摄像头追踪项目](https://github.com/samihormi/Multi-Camera-Person-Tracking-and-Re-Identification)
- [Deep SORT](https://github.com/nwojke/deep_sort) 与 [余弦度量学习](https://github.com/nwojke/cosine_metric_learning)
- [Deep Person ReID](https://github.com/KaiyangZhou/deep-person-reid)
- [TransReID](https://github.com/damo-cv/TransReID)
- [Ultralytics](https://github.com/ultralytics/ultralytics)
- [Deep SORT YOLOv3](https://github.com/Qidian213/deep_sort_yolov3)
- [Keras YOLO4](https://github.com/Ma-Dan/keras-yolo4)
- [Human Tracking Multicam](https://github.com/lyrgwlr/Human-tracking-multicam)
- [FastAPI 静态文件文档](https://fastapi.tiangolo.com/tutorial/static-files/) 与 [服务生命周期文档](https://fastapi.tiangolo.com/advanced/events/)

部署或商用前，请分别核对各模型、权重、代码和训练数据的许可证与使用条件。




