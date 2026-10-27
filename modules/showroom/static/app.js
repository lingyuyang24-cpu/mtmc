'use strict';
const $ = id => document.getElementById(id);
const base = '/api/showroom/v1';
const state = {
  sid: '',
  stores: [],
  jobs: [],
  layouts: [],
  floorplan: null,
  mapImage: null,
  cameraImage: null,
  vehicles: [],
  cameras: [],
  mode: null,
  polygon: [],
  points: [],
  pending: null,
  live: [],
  offlineJobs: [],
  trajectoryFiles: [],
  trajectory: null,
  trajectoryVideos: [],
  trajectoryUploads: new Map(),
  reusableUploads: null,
  reusableUploadsPromise: null,
  trajectoryWorkflow: null,
  trajectoryTimer: null,
  trajectoryRegions: [],
  regionAnalysis: null,
  regionDraft: null,
  dirty: false,
  busy: false
};
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;'
} [c]));
const statuses = {
  draft: '当日草稿',
  complete: '统计已完成',
  partial: '数据不完整',
  no_data: '无有效数据'
};

function notify(message, error = false) {
  $('notice').textContent = message;
  $('notice').className = error ? 'error' : '';
  $('notice').hidden = false;
}

function ask(message) {
  return new Promise(resolve => {
    const dialog = $('confirm-dialog');
    $('confirm-message').textContent = message;
    const done = value => {
      dialog.close();
      resolve(value);
    };
    $('confirm-yes').onclick = () => done(true);
    $('confirm-no').onclick = () => done(false);
    dialog.oncancel = e => {
      e.preventDefault();
      done(false);
    };
    dialog.showModal();
  });
}
async function api(path, body, raw = false) {
  const response = await fetch(base + path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? {} : {
      'X-MTMC-Client': 'web',
      'Content-Type': raw ? 'application/octet-stream' : 'application/json'
    },
    body: body === undefined ? undefined : raw ? body : JSON.stringify(body)
  });
  const content = await response.json();
  if (!response.ok) throw new Error(Array.isArray(content.detail) ? content.detail.map(e => e.msg)
    .join('；') : content.detail || '请求失败');
  return content;
}

function route(suffix = '') {
  if (!state.sid) throw new Error('请先创建或选择门店。');
  return '/stores/' + state.sid + suffix;
}

function action(id, fn, event = 'click') {
  $(id).addEventListener(event, async e => {
    e.preventDefault();
    if (state.busy) return notify('请等待当前操作完成。');
    state.busy = true;
    $('stores').disabled = true;
    const button = e.currentTarget;
    button.disabled = true;
    try {
      await fn(e);
    } catch (error) {
      notify(error.message, true);
    } finally {
      button.disabled = false;
      $('stores').disabled = false;
      state.busy = false;
    }
  });
}

function tab(name) {
  document.querySelectorAll('[data-tab]').forEach(b => b.classList.toggle('selected', b.dataset
    .tab === name));
  document.querySelectorAll('.tab-panel').forEach(p => p.hidden = p.id !== name);
}
document.querySelectorAll('[data-tab]').forEach(b => b.addEventListener('click', () => tab(b.dataset
  .tab)));

function localTime(date) {
  return new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 19);
}

function selectedStore() {
  return state.stores.find(s => s.id === state.sid);
}

function storeDay() {
  return new Intl.DateTimeFormat('sv-SE', {
    timeZone: selectedStore()?.timezone || 'Asia/Shanghai',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit'
  }).format(new Date());
}

function effectiveDefault(first = false) {
  const d = new Date();
  if (first) d.setHours(0, 0, 0, 0);
  else d.setSeconds(d.getSeconds() + 30);
  $('effective').value = localTime(d);
}

function imageFrom(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('图片无法加载，请检查上传文件或在线任务。'));
    img.src = url;
  });
}

function mapSize() {
  const w = Number($('map-width').value),
    h = Number($('map-height').value);
  if (!(w > 0 && h > 0)) throw new Error('请输入有效平面图尺寸。');
  return [w, h];
}

function resetDraft() {
  Object.assign(state, {
    floorplan: null,
    mapImage: null,
    cameraImage: null,
    vehicles: [],
    cameras: [],
    mode: null,
    polygon: [],
    points: [],
    pending: null,
    dirty: false
  });
  effectiveDefault(true);
  renderEditors();
}
async function refreshStores(preferred) {
  state.stores = (await api('/stores')).stores;
  $('stores').replaceChildren(...state.stores.map(s => new Option(s.name, s.id)));
  if (!state.stores.length) $('stores').add(new Option('请先创建门店', ''));
  state.sid = preferred || state.stores[0]?.id || '';
  $('stores').value = state.sid;
  await changeStore();
}
async function changeStore() {
  resetDraft();
  resetTrajectoryWorkflow();
  state.layouts = [];
  state.live = [];
  resetTrajectoryView();
  $('report-summary').replaceChildren();
  $('report-day').value = storeDay();
  if (state.sid) {
    state.layouts = (await api(route('/layouts'))).layouts;
    if (state.layouts.length) await loadLayout();
    await Promise.all([refreshLive(), refreshReports(), refreshTrajectoryFiles()]);
    renderTrajectoryLayouts();
    await resumeTrajectoryWorkflow();
  } else {
    drawLive();
    drawTrajectory();
    $('store-form').hidden = false;
  }
}
async function loadLayout() {
  if (!state.layouts.length) throw new Error('尚无已发布布局。');
  const layout = state.layouts.at(-1);
  state.floorplan = layout.floorplan_id;
  state.mapImage = await imageFrom(base + route('/floorplans/' + state.floorplan + '.png'));
  $('map-width').value = layout.width_m;
  $('map-height').value = layout.height_m;
  state.vehicles = structuredClone(layout.vehicles);
  state.cameras = layout.cameras.map(({
    camera_id,
    width,
    height,
    points
  }) => ({
    camera_id,
    width,
    height,
    points: structuredClone(points)
  }));
  state.mode = null;
  state.polygon = [];
  state.points = [];
  state.pending = null;
  state.dirty = false;
  effectiveDefault();
  $('published').textContent = `已载入布局 v${layout.version}。修改后需重新发布；旧版本保留。`;
  renderEditors();
}
async function refreshJobs() {
  state.jobs = (await api('/tracking/jobs')).jobs;
  const selected = $('jobs').value;
  $('jobs').replaceChildren(new Option('请选择在线任务', ''), ...state.jobs.map(j => new Option(
    `${j.id.slice(0,8)} · ${j.status} · ${j.cameras.length} 路`, j.id)));
  if (state.jobs.some(j => j.id === selected)) $('jobs').value = selected;
}

function renderTrajectoryLayouts() {
  const selected = $('trajectory-layouts').value;
  $('trajectory-layouts').replaceChildren(
    new Option('不使用平面图（视频轨迹）', ''),
    ...state.layouts.map(layout => new Option(
      `布局 v${layout.version} · ${layout.cameras.length} 路摄像头`, layout.version
    ))
  );
  if (state.layouts.some(layout => String(layout.version) === selected)) {
    $('trajectory-layouts').value = selected;
  }
}

function videoKey(file) {
  return `${file.name}:${file.size}:${file.lastModified}`;
}

function displaySize(bytes) {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function selectedTrajectoryLayout() {
  const version = Number($('trajectory-layouts').value);
  return state.layouts.find(layout => layout.version === version);
}

function updatePreviewStatus(item, message, error = false) {
  const element = item.previewStatus;
  if (!element) return;
  element.textContent = message;
  element.classList.toggle('preview-error', error);
}

function drawPretrackPreview(item) {
  const canvas = item.previewCanvas;
  const video = item.previewVideo;
  const source = item.previewImage || (item.forceServerPreview ? null : video);
  if (!canvas) return;
  const context = canvas.getContext('2d');
  const width = source?.naturalWidth || source?.videoWidth || 16;
  const height = source?.naturalHeight || source?.videoHeight || 9;
  canvas.width = Math.min(1280, width);
  canvas.height = Math.max(1, Math.round(canvas.width * height / width));
  context.fillStyle = '#15262c';
  context.fillRect(0, 0, canvas.width, canvas.height);
  if (item.previewReady) context.drawImage(source, 0, 0, canvas.width, canvas.height);
  else {
    context.fillStyle = '#d8e5e5';
    context.textAlign = 'center';
    context.font = '18px sans-serif';
    context.fillText(item.previewError || '正在读取视频预览…', canvas.width / 2, canvas.height / 2);
  }
  for (const region of item.regions || []) drawRegionPolygon(context, region);
  const index = state.trajectoryVideos.indexOf(item);
  if (state.regionDraft?.itemIndex === index) {
    const {start, current} = state.regionDraft;
    drawRegionPolygon(context, {
      color: '#f59e0b',
      points: [[start[0], start[1]], [current[0], start[1]], current,
        [start[0], current[1]]]
    }, true);
  }
}

async function ensureServerTrajectoryPreview(item) {
  if (item.previewFallbackPromise) return item.previewFallbackPromise;
  item.previewFallbackPromise = (async () => {
    try {
      updatePreviewStatus(item, '本地浏览器无法解码，正在上传视频并生成兼容预览…');
      const key = videoKey(item.file);
      let uploaded = await reusableTrajectoryUpload(item.file);
      if (!uploaded) {
        uploaded = await uploadTrajectoryVideo(item.file, 1, 1);
        state.trajectoryUploads.set(key, uploaded);
        if (state.reusableUploads) state.reusableUploads.unshift(uploaded);
      }
      const response = await fetch(`${base}/tracking/uploads/${uploaded.id}/frame.jpg`, {
        cache: 'no-store'
      });
      if (!response.ok) {
        let detail = '';
        try { detail = (await response.json()).detail || ''; } catch (_) {}
        if (response.status === 404 && (!detail || detail === 'Not Found')) {
          throw new Error('追踪服务仍在运行旧代码，请重启追踪服务和展车服务。');
        }
        throw new Error(detail || `预览接口返回 HTTP ${response.status}`);
      }
      const blob = await response.blob();
      if (!blob.type.startsWith('image/')) throw new Error('预览接口没有返回图片。');
      const objectUrl = URL.createObjectURL(blob);
      let image;
      try {
        image = await imageFrom(objectUrl);
      } finally {
        URL.revokeObjectURL(objectUrl);
      }
      item.previewImage = image;
      item.previewReady = true;
      item.previewError = '';
      updatePreviewStatus(item, `${image.naturalWidth} × ${image.naturalHeight} · 服务端首帧预览`);
      drawPretrackPreview(item);
    } catch (error) {
      item.previewImage = null;
      item.previewReady = false;
      item.previewError = `视频预览失败：${error.message}`;
      updatePreviewStatus(item, item.previewError, true);
      drawPretrackPreview(item);
    }
  })();
  return item.previewFallbackPromise;
}

async function reusableTrajectoryUpload(file) {
  const key = videoKey(file);
  const selected = state.trajectoryUploads.get(key);
  if (selected) return selected;
  if (!state.reusableUploadsPromise) {
    state.reusableUploadsPromise = api('/tracking/uploads').then(result => {
      state.reusableUploads = result.uploads || [];
      return state.reusableUploads;
    }).catch(() => {
      state.reusableUploads = [];
      return state.reusableUploads;
    });
  }
  const uploads = await state.reusableUploadsPromise;
  const existing = uploads.find(item =>
    item.name === file.name && Number(item.size) === Number(file.size));
  if (existing) state.trajectoryUploads.set(key, existing);
  return existing || null;
}

function ensureTrajectoryPreview(item) {
  if (item.previewVideo) {
    if (item.previewImage) {
      updatePreviewStatus(item,
        `${item.previewImage.naturalWidth} × ${item.previewImage.naturalHeight} · 服务端首帧预览`);
    } else if (item.previewReady) {
      updatePreviewStatus(item,
        `${item.previewVideo.videoWidth} × ${item.previewVideo.videoHeight} · 当前 ${item.previewVideo.currentTime.toFixed(1)} 秒`);
    }
    drawPretrackPreview(item);
    return;
  }
  const video = document.createElement('video');
  item.previewVideo = video;
  video.preload = 'metadata';
  video.muted = true;
  video.playsInline = true;
  const draw = () => {
    if (item.forceServerPreview) return;
    item.previewReady = video.readyState >= 2 && video.videoWidth > 0;
    if (item.previewReady) {
      item.duration = Number.isFinite(video.duration) ? video.duration : 0;
      if (item.previewRange) {
        item.previewRange.disabled = false;
        item.previewRange.max = Math.max(.01, item.duration);
        item.previewRange.value = video.currentTime;
      }
      updatePreviewStatus(item,
        `${video.videoWidth} × ${video.videoHeight} · 当前 ${video.currentTime.toFixed(1)} 秒`);
    }
    drawPretrackPreview(item);
  };
  video.addEventListener('loadedmetadata', () => {
    item.duration = Number.isFinite(video.duration) ? video.duration : 0;
    video.currentTime = Math.min(.1, Math.max(0, item.duration / 100));
  });
  video.addEventListener('loadeddata', draw);
  video.addEventListener('seeked', draw);
  video.addEventListener('error', () => {
    item.forceServerPreview = true;
    item.previewReady = false;
    ensureServerTrajectoryPreview(item);
  });
  video.src = item.previewUrl;
}

function renderTrajectoryVideos() {
  const cameras = state.trajectoryVideos.map((_, camera_id) => ({camera_id}));
  const annotate = $('annotate-regions-option').checked;
  document.querySelector('.trajectory-columns')?.classList.toggle('region-setup-active', annotate);
  $('trajectory-region-setup').hidden = !annotate;
  if (!state.trajectoryVideos.length) {
    $('trajectory-video-list').innerHTML = '<p class="muted">尚未选择视频。</p>';
    return;
  }
  $('trajectory-video-list').replaceChildren(...state.trajectoryVideos.map((item, index) => {
    if (!cameras.some(camera => camera.camera_id === item.camera_id)) item.camera_id = index;
    const row = document.createElement('div');
    row.className = 'trajectory-video-item';
    row.dataset.videoIndex = index;
    const header = document.createElement('div');
    header.className = 'trajectory-video-header';
    const description = document.createElement('div');
    description.innerHTML = `<strong>${esc(item.file.name)}</strong><small>${displaySize(item.file.size)}${state.trajectoryUploads.has(videoKey(item.file))?' · 已上传':''}</small>`;
    const controls = document.createElement('div');
    controls.className = 'trajectory-video-controls';
    const select = document.createElement('select');
    select.setAttribute('aria-label', `${item.file.name} 对应摄像头`);
    select.dataset.index = index;
    select.replaceChildren(...cameras.map(camera => new Option(
      `摄像头 ${camera.camera_id}`, camera.camera_id, false, camera.camera_id === item.camera_id
    )));
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'secondary';
    remove.dataset.removeVideo = index;
    remove.textContent = '移除';
    controls.append(select, remove);
    header.append(description, controls);
    row.append(header);
    if (annotate) {
      const preview = document.createElement('div');
      preview.className = 'pretrack-preview';
      const canvas = document.createElement('canvas');
      canvas.dataset.regionPreviewIndex = index;
      canvas.setAttribute('aria-label', `${item.file.name} 区域标注预览`);
      item.previewCanvas = canvas;
      preview.append(canvas);
      const timeline = document.createElement('input');
      timeline.type = 'range';
      timeline.min = '0';
      timeline.max = String(Math.max(.01, item.duration || 1));
      timeline.step = '.1';
      timeline.value = String(item.previewVideo?.currentTime || 0);
      timeline.disabled = !(item.previewReady && !item.previewImage);
      timeline.dataset.previewTimeIndex = index;
      timeline.setAttribute('aria-label', `${item.file.name} 预览时间`);
      item.previewRange = timeline;
      const status = document.createElement('small');
      status.className = 'preview-status';
      status.textContent = item.previewError || (item.previewImage ?
        `${item.previewImage.naturalWidth} × ${item.previewImage.naturalHeight} · 服务端首帧预览` :
        item.previewReady ?
          `${item.previewVideo.videoWidth} × ${item.previewVideo.videoHeight} · 当前 ${item.previewVideo.currentTime.toFixed(1)} 秒` :
          '正在读取视频预览…');
      item.previewStatus = status;
      const hint = document.createElement('p');
      hint.className = 'pretrack-drag-hint';
      hint.textContent = '在画面上按住鼠标并拖动，松开后生成矩形区域。';
      const regionList = document.createElement('div');
      regionList.className = 'pretrack-region-list';
      if (!(item.regions || []).length) {
        regionList.innerHTML = '<span class="muted">还没有区域。</span>';
      } else {
        for (const [regionIndex, region] of item.regions.entries()) {
          const regionRow = document.createElement('div');
          regionRow.className = 'pretrack-region-row';
          const swatch = document.createElement('span');
          swatch.className = 'region-swatch';
          swatch.style.background = region.color;
          const input = document.createElement('input');
          input.value = region.name;
          input.maxLength = 80;
          input.dataset.regionNameIndex = index;
          input.dataset.regionIndex = regionIndex;
          input.setAttribute('aria-label', `摄像头 ${item.camera_id} 区域名称`);
          const del = document.createElement('button');
          del.type = 'button';
          del.className = 'secondary';
          del.textContent = '删除';
          del.dataset.removePretrackRegion = index;
          del.dataset.regionIndex = regionIndex;
          regionRow.append(swatch, input, del);
          regionList.append(regionRow);
        }
      }
      row.append(preview, timeline, status, hint, regionList);
      queueMicrotask(() => ensureTrajectoryPreview(item));
    } else {
      item.previewCanvas = null;
      item.previewRange = null;
      item.previewStatus = null;
    }
    return row;
  }));
}

function releaseTrajectoryVideo(item) {
  if (item.previewVideo) {
    item.previewVideo.removeAttribute('src');
    item.previewVideo.load();
  }
  if (item.previewUrl) URL.revokeObjectURL(item.previewUrl);
}

function resetTrajectoryWorkflow() {
  if (state.trajectoryTimer) clearTimeout(state.trajectoryTimer);
  state.trajectoryTimer = null;
  state.trajectoryWorkflow = null;
  state.trajectoryVideos.forEach(releaseTrajectoryVideo);
  state.trajectoryVideos = [];
  state.trajectoryUploads = new Map();
  if ($('trajectory-videos')) $('trajectory-videos').value = '';
  if ($('trajectory-progress')) {
    $('trajectory-progress').hidden = true;
    $('trajectory-progress').value = 0;
  }
  if ($('stop-trajectory-workflow')) $('stop-trajectory-workflow').hidden = true;
  if ($('trajectory-workflow-status')) {
    $('trajectory-workflow-status').textContent =
      '请选择视频，并核对每个视频对应的摄像头编号。';
  }
  if ($('trajectory-video-list')) renderTrajectoryVideos();
}

async function refreshTrajectoryJobs() {
  state.offlineJobs = (await api('/tracking/jobs?mode=offline')).jobs.filter(job =>
    job.status === 'completed' &&
    job.artifacts?.some(item => item.name === 'tracks.jsonl') &&
    job.artifacts?.some(item => item.name === 'id_mapping.json'));
  const selected = $('trajectory-jobs').value;
  $('trajectory-jobs').replaceChildren(
    new Option('请选择已完成离线任务', ''),
    ...state.offlineJobs.map(job => new Option(
      `${job.id.slice(0,8)} · ${job.cameras.length} 路 · ${new Date((job.finished_at || job.created_at) * 1000).toLocaleString()}`,
      job.id
    ))
  );
  const target = state.offlineJobs.some(job => job.id === selected) ? selected : state.offlineJobs[0]?.id;
  if (target) $('trajectory-jobs').value = target;
}

async function refreshTrajectoryFiles(preferred = '') {
  if (!state.sid) return;
  state.trajectoryFiles = (await api(route('/trajectories'))).trajectories;
  const selected = preferred || $('trajectory-files').value;
  $('trajectory-files').replaceChildren(
    new Option('请选择已生成轨迹', ''),
    ...state.trajectoryFiles.map(item => new Option(
      `${item.job_id.slice(0,8)} · ${item.mode === 'video' ? '视频轨迹' : `布局 v${item.layout_version}`} · ${item.summary.identities} 个 GID / ${item.summary.points} 点`,
      item.mode === 'video' ? `${item.job_id}:video` : `${item.job_id}:layout:${item.layout_version}`
    ))
  );
  if ([...$('trajectory-files').options].some(option => option.value === selected)) {
    $('trajectory-files').value = selected;
  }
}

function uploadTrajectoryVideo(file, index, total) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${base}/tracking/uploads?filename=${encodeURIComponent(file.name)}`);
    xhr.setRequestHeader('X-MTMC-Client', 'web');
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.upload.onprogress = event => {
      const percent = event.lengthComputable ? Math.round(event.loaded / event.total * 100) : 0;
      $('trajectory-workflow-status').textContent =
        `正在上传第 ${index}/${total} 个视频：${file.name} · ${percent}%`;
    };
    xhr.onerror = () => reject(new Error('视频上传失败，请检查两个服务是否正常运行。'));
    xhr.onload = () => {
      let content = {};
      try { content = JSON.parse(xhr.responseText); } catch (_) {}
      if (xhr.status >= 200 && xhr.status < 300) resolve(content);
      else reject(new Error(Array.isArray(content.detail) ? content.detail.map(e => e.msg).join('；') :
        content.detail || `视频上传失败（HTTP ${xhr.status}）。`));
    };
    xhr.send(file);
  });
}

function renderTrajectoryWorkflow(result) {
  const workflow = result.workflow;
  const job = result.job;
  state.trajectoryWorkflow = workflow;
  $('trajectory-progress').hidden = false;
  if (Number.isFinite(job.progress)) $('trajectory-progress').value = job.progress;
  else $('trajectory-progress').removeAttribute('value');
  const frames = job.total_frames ?
    ` · ${Number(job.processed_frames || 0).toLocaleString()}/${Number(job.total_frames).toLocaleString()} 帧` :
    job.processed_frames ? ` · ${Number(job.processed_frames).toLocaleString()} 帧` : '';
  $('trajectory-workflow-status').textContent =
    `${job.message || workflow.status}${frames}${workflow.error ? ` · ${workflow.error}` : ''}`;
  $('stop-trajectory-workflow').hidden =
    ['completed', 'failed', 'cancelled', 'mapping_failed'].includes(workflow.status);
}

function scheduleTrajectoryPoll(run, delay = 1000) {
  if (state.trajectoryTimer) clearTimeout(state.trajectoryTimer);
  state.trajectoryTimer = setTimeout(() => pollTrajectoryWorkflow(run), delay);
}

async function pollTrajectoryWorkflow(run) {
  if (!state.sid || state.trajectoryWorkflow?.run !== run) return;
  const sid = state.sid;
  try {
    const result = await api(route('/trajectory-workflows/' + run));
    if (sid !== state.sid || state.trajectoryWorkflow?.run !== run) return;
    renderTrajectoryWorkflow(result);
    if (result.workflow.status === 'completed' && result.trajectory) {
      const videoMode = result.trajectory.mode === 'video';
      const value = videoMode ? `${run}:video` : `${run}:layout:${result.workflow.layout}`;
      const document = await api(route(videoMode ?
        `/trajectories/${run}/video` : `/trajectories/${run}/${result.workflow.layout}`));
      await refreshTrajectoryFiles(value);
      setTrajectory(document);
      notify(videoMode ? '视频处理完成，分摄像头轨迹已自动生成。' :
        '视频处理完成，平面图轨迹已自动生成。');
      state.trajectoryTimer = null;
      return;
    }
    if (result.workflow.status === 'completed') {
      notify('视频处理完成；本次未选择生成轨迹图。');
      state.trajectoryTimer = null;
      return;
    }
    if (['failed', 'cancelled', 'mapping_failed'].includes(result.workflow.status)) {
      if (result.workflow.error) notify(result.workflow.error, true);
      state.trajectoryTimer = null;
      return;
    }
    scheduleTrajectoryPoll(run);
  } catch (error) {
    if (sid !== state.sid || state.trajectoryWorkflow?.run !== run) return;
    $('trajectory-workflow-status').textContent =
      `暂时无法读取任务进度：${error.message}；正在重试。`;
    scheduleTrajectoryPoll(run, 2500);
  }
}

async function resumeTrajectoryWorkflow() {
  if (!state.sid) return;
  const workflows = (await api(route('/trajectory-workflows'))).workflows;
  const active = workflows.find(item =>
    !['completed', 'failed', 'cancelled', 'mapping_failed'].includes(item.status));
  if (!active) return;
  state.trajectoryWorkflow = active;
  $('trajectory-progress').hidden = false;
  $('stop-trajectory-workflow').hidden = false;
  $('trajectory-workflow-status').textContent = `正在恢复任务 ${active.run.slice(0, 8)} 的进度…`;
  await pollTrajectoryWorkflow(active.run);
}

function canvasBase(id, img, ratio) {
  const canvas = typeof id === 'string' ? $(id) : id;
  canvas.width = 1000;
  canvas.height = Math.round(1000 / Math.max(.15, Math.min(6, ratio || 1.54)));
  const c = canvas.getContext('2d');
  c.fillStyle = '#edf3f3';
  c.fillRect(0, 0, canvas.width, canvas.height);
  if (img) c.drawImage(img, 0, 0, canvas.width, canvas.height);
  else {
    c.fillStyle = '#779096';
    c.textAlign = 'center';
    c.font = '20px sans-serif';
    c.fillText('尚未配置画面', canvas.width / 2, canvas.height / 2);
  }
  return c;
}

function drawPolygon(c, points, w, h, label, pending = false) {
  if (!points.length) return;
  const canvas = c.canvas;
  c.beginPath();
  points.forEach(([x, y], i) => c[i ? 'lineTo' : 'moveTo'](x / w * canvas.width, y / h * canvas
    .height));
  if (!pending) c.closePath();
  c.strokeStyle = pending ? '#e89732' : '#078579';
  c.lineWidth = 3;
  c.fillStyle = pending ? '#e8973233' : '#13a48c33';
  c.fill();
  c.stroke();
  points.forEach(([x, y], i) => drawPoint(c, x / w * canvas.width, y / h * canvas.height, pending ?
    String(i + 1) : '', pending ? '#bd7717' : '#087d73'));
  if (label) {
    const x = points.reduce((s, p) => s + p[0], 0) / points.length / w * canvas.width,
      y = points.reduce((s, p) => s + p[1], 0) / points.length / h * canvas.height;
    c.font = 'bold 18px sans-serif';
    c.textAlign = 'center';
    c.fillStyle = '#075e56';
    c.fillText(label, x, y);
  }
}

function drawPoint(c, x, y, label, color = '#087d73') {
  c.beginPath();
  c.arc(x, y, 7, 0, Math.PI * 2);
  c.fillStyle = color;
  c.fill();
  c.strokeStyle = 'white';
  c.lineWidth = 2;
  c.stroke();
  if (label) {
    c.font = 'bold 17px sans-serif';
    c.textAlign = 'left';
    c.strokeStyle = 'white';
    c.lineWidth = 4;
    c.strokeText(label, x + 11, y - 8);
    c.fillStyle = color;
    c.fillText(label, x + 11, y - 8);
  }
}

function drawEditors() {
  let w = Number($('map-width').value) || 20,
    h = Number($('map-height').value) || 13;
  const c = canvasBase('edit-map', state.mapImage, w / h);
  state.vehicles.forEach(v => drawPolygon(c, v.polygon, w, h, v.name));
  drawPolygon(c, state.polygon, w, h, '', true);
  state.points.forEach((p, i) => drawPoint(c, p[2] / w * c.canvas.width, p[3] / h * c.canvas.height,
    String(i + 1), '#325fd0'));
  const camera = canvasBase('camera-map', state.cameraImage, state.cameraImage ? state.cameraImage
    .width / state.cameraImage.height : 16 / 9);
  const cw = Number($('camera-width').value),
    ch = Number($('camera-height').value);
  state.points.forEach((p, i) => drawPoint(camera, p[0] / cw * camera.canvas.width, p[1] / ch *
    camera.canvas.height, String(i + 1), '#325fd0'));
  if (state.pending) drawPoint(camera, state.pending[0] / cw * camera.canvas.width, state.pending[
    1] / ch * camera.canvas.height, '待配对', '#bd7717');
}

function payload() {
  const [width_m, height_m] = mapSize();
  return {
    floorplan_id: state.floorplan,
    width_m,
    height_m,
    effective_at: new Date($('effective').value).toISOString(),
    vehicles: state.vehicles,
    cameras: state.cameras
  };
}

function renderEditors() {
  drawEditors();
  $('edit-mode').textContent = state.mode === 'vehicle' ? '绘制车辆区域' : state.mode === 'camera' ?
    '地面对应点' : '选择绘制模式';
  $('edit-hint').textContent = state.mode === 'camera' ? (state.pending ? '请在此图点击对应地面位置。' :
      '先点击下方摄像头画面中的地面点。') : state.mode === 'vehicle' ? `已选 ${state.polygon.length} 点；至少 3 点后保存区域。` :
    '从右侧开始绘制车辆区域，或在下方开始标定。';
  $('point-hint').textContent =
    `已配对 ${state.points.length} 组 / 至少 4 组。${state.pending?'等待平面图配对。':''}`;
  $('points').innerHTML = state.points.map(p =>
    `<li>画面 (${p[0].toFixed(1)}, ${p[1].toFixed(1)}) → 平面图 (${p[2].toFixed(2)}, ${p[3].toFixed(2)}) 米</li>`
    ).join('');
  list('vehicle-list', state.vehicles, v => `${v.name} · ${v.id}`, i => {
    state.vehicles.splice(i, 1);
    state.dirty = true;
    renderEditors();
  });
  list('camera-list', state.cameras, c =>
    `摄像头 ${c.camera_id} · ${c.width} × ${c.height} · ${c.points.length} 点`, i => {
      state.cameras.splice(i, 1);
      state.dirty = true;
      renderEditors();
    });
  try {
    $('config-preview').textContent = JSON.stringify(payload(), null, 2);
  } catch {
    $('config-preview').textContent = '请完善尺寸与生效时间。';
  }
}

function list(id, items, title, remove) {
  $(id).replaceChildren(...items.map((v, i) => {
    const row = document.createElement('div');
    row.className = 'item';
    const text = document.createElement('span');
    text.textContent = title(v);
    const button = document.createElement('button');
    button.textContent = '移除';
    button.className = 'secondary';
    button.onclick = () => remove(i);
    row.append(text, button);
    return row;
  }));
}

function clickPosition(e, width, height) {
  const rect = e.currentTarget.getBoundingClientRect();
  return [(e.clientX - rect.left) / rect.width * width, (e.clientY - rect.top) / rect.height *
    height
  ];
}
$('edit-map').addEventListener('click', e => {
  try {
    if (!state.mapImage) throw new Error('请先上传平面图。');
    const p = clickPosition(e, ...mapSize());
    if (state.mode === 'vehicle') {
      if (state.polygon.length >= 32) throw new Error('每个区域最多 32 点。');
      state.polygon.push(p);
    } else if (state.mode === 'camera' && state.pending) {
      state.points.push([...state.pending, ...p]);
      state.pending = null;
    } else return;
    renderEditors();
  } catch (error) {
    notify(error.message, true);
  }
});
$('camera-map').addEventListener('click', e => {
  if (state.mode !== 'camera' || !state.cameraImage) return;
  if (state.points.length >= 32) return notify('每个摄像头最多 32 组标定点。', true);
  state.pending = clickPosition(e, Number($('camera-width').value), Number($('camera-height')
    .value));
  renderEditors();
});
action('new-store', () => {
  $('store-form').hidden = !$('store-form').hidden;
});
action('store-form', async () => {
  const store = await api('/stores', {
    name: $('store-name').value.trim(),
    timezone: $('timezone').value,
    opens: $('opens').value,
    closes: $('closes').value,
    min_dwell: Number($('min-dwell').value)
  });
  await refreshStores(store.id);
  $('store-form').hidden = true;
  tab('configure');
  notify('门店已创建。可直接进入离线轨迹上传视频；展车分析再配置平面图与摄像头。');
}, 'submit');
$('stores').addEventListener('change', async () => {
  try {
    if (state.dirty && !await ask('切换门店会放弃未发布的布局修改，是否继续？')) {
      $('stores').value = state.sid;
      return;
    }
    state.sid = $('stores').value;
    await changeStore();
  } catch (error) {
    notify(error.message, true);
  }
});
action('refresh-jobs', refreshJobs);
action('bind', async () => {
  const job = state.jobs.find(j => j.id === $('jobs').value);
  if (!job) throw new Error('请选择在线任务。');
  if (!await ask(
      `请确认：此任务的摄像头顺序与标定一致。\n${job.cameras.map(c=>`${c.id}：${c.name}`).join('\n')}\n绑定后会从该任务开头补读可用日志。`
      )) return;
  await api(route('/bindings'), {
    job_id: job.id
  });
  await refreshLive();
  notify('已绑定，分析服务将持续读取事件。');
});
action('floorplan-file', async () => {
  route();
  const file = $('floorplan-file').files[0];
  if (!file) return;
  if (file.size > 8 * 1024 * 1024) throw new Error('图片不能超过 8 MiB。');
  if ((state.vehicles.length || state.cameras.length) && !await ask(
      '更换平面图会清空待发布的车辆区域和标定，是否继续？')) return;
  const asset = await api(route('/floorplans'), file, true);
  state.floorplan = asset.id;
  state.mapImage = await imageFrom(base + route('/floorplans/' + asset.id + '.png'));
  state.vehicles = [];
  state.cameras = [];
  state.points = [];
  state.polygon = [];
  state.pending = null;
  state.mode = null;
  state.dirty = true;
  renderEditors();
  notify('平面图已上传。请核对实际尺寸。');
}, 'change');
for (const id of ['map-width', 'map-height']) $(id).addEventListener('change', () => {
  state.dirty = true;
  renderEditors();
});
for (const id of ['camera-width', 'camera-height']) $(id).addEventListener('change', () => {
  state.points = [];
  state.pending = null;
  renderEditors();
});
action('draw-vehicle', () => {
  if (!state.mapImage) throw new Error('请先上传平面图。');
  state.mode = 'vehicle';
  state.polygon = [];
  state.pending = null;
  renderEditors();
});
action('finish-vehicle', () => {
  if (state.mode !== 'vehicle' || state.polygon.length < 3) throw new Error('请先绘制至少 3 个点。');
  const id = $('vehicle-id').value.trim(),
    name = $('vehicle-name').value.trim();
  if (!/^[A-Za-z0-9_-]{1,48}$/.test(id) || !name) throw new Error('请填写编号（字母、数字、下划线、短横线）和展车名称。');
  if (state.vehicles.some(v => v.id === id)) throw new Error('车辆编号已存在，请先移除旧区域再绘制。');
  state.vehicles.push({
    id,
    name,
    model: $('vehicle-model').value.trim(),
    polygon: state.polygon
  });
  state.polygon = [];
  state.mode = null;
  state.dirty = true;
  renderEditors();
});
action('undo', () => {
  if (state.mode === 'vehicle') state.polygon.pop();
  else if (state.pending) state.pending = null;
  else state.points.pop();
  renderEditors();
});
action('cancel-drawing', () => {
  state.mode = null;
  state.polygon = [];
  state.pending = null;
  state.points = [];
  renderEditors();
});
action('camera-file', async () => {
  const file = $('camera-file').files[0];
  if (!file) return;
  if (file.size > 8 * 1024 * 1024) throw new Error('截图不能超过 8 MiB。');
  const url = URL.createObjectURL(file);
  try {
    state.cameraImage = await imageFrom(url);
    $('camera-width').value = state.cameraImage.width;
    $('camera-height').value = state.cameraImage.height;
  } finally {
    URL.revokeObjectURL(url);
  }
  state.points = [];
  state.pending = null;
  renderEditors();
  notify('截图已载入，若截图被缩小，请填写原视频尺寸后再开始标定。');
}, 'change');
action('fetch-frame', async () => {
  const id = $('jobs').value;
  if (!id) throw new Error('请先在实时概览选择在线任务。');
  await refreshJobs();
  const job = state.jobs.find(j => j.id === id),
    camera = job?.cameras.find(c => c.id === Number($('camera-id').value));
  if (!camera?.source_width || !camera?.source_height) throw new Error(
    '任务尚未提供原视频尺寸，请升级后新建在线任务并等待首帧，或上传截图手工填写尺寸。');
  state.cameraImage = await imageFrom(
    `${base}/tracking/jobs/${id}/cameras/${camera.id}/frame.jpg?t=${Date.now()}`);
  $('camera-width').value = camera.source_width;
  $('camera-height').value = camera.source_height;
  state.points = [];
  state.pending = null;
  renderEditors();
});
action('start-calibration', () => {
  if (!state.mapImage || !state.cameraImage) throw new Error('请先载入平面图和摄像头画面。');
  const ratio = Number($('camera-width').value) / Number($('camera-height').value),
    actual = state.cameraImage.width / state.cameraImage.height;
  if (Math.abs(ratio / actual - 1) > .01) throw new Error('原视频尺寸与截图比例不一致，请核对，禁止使用裁剪截图。');
  state.mode = 'camera';
  state.points = [];
  state.pending = null;
  state.polygon = [];
  renderEditors();
});
action('save-camera', () => {
  if (state.mode !== 'camera' || state.points.length < 4 || state.pending) throw new Error(
    '请完成至少 4 组地面对应点。');
  const camera_id = Number($('camera-id').value);
  const camera = {
    camera_id,
    width: Number($('camera-width').value),
    height: Number($('camera-height').value),
    points: state.points
  };
  state.cameras = state.cameras.filter(c => c.camera_id !== camera_id);
  state.cameras.push(camera);
  state.points = [];
  state.pending = null;
  state.mode = null;
  state.dirty = true;
  renderEditors();
  notify('摄像头标定已加入草稿；发布时校验几何有效性。');
});
action('load-layout', async () => {
  if (state.dirty && !await ask('载入会放弃未发布修改，是否继续？')) return;
  state.layouts = (await api(route('/layouts'))).layouts;
  renderTrajectoryLayouts();
  await loadLayout();
});
action('publish', async () => {
  if (state.mode) throw new Error('请先保存或取消正在绘制的区域 / 标定。');
  const layout = await api(route('/layouts'), payload());
  state.dirty = false;
  state.layouts = (await api(route('/layouts'))).layouts;
  renderTrajectoryLayouts();
  $('published').textContent =
    `布局 v${layout.version} 已发布 · 控制点拟合误差：${layout.cameras.map(c=>`摄像头 ${c.camera_id} ${c.fit_error_m.toFixed(3)} 米`).join('；')}。这不是独立测点的定位精度。`;
  notify('布局已发布。请到实时概览确认并绑定在线任务。');
  await refreshLive();
});

function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
action('export-config', () => saveBlob(new Blob([JSON.stringify(payload(), null, 2)], {
  type: 'application/json'
}), 'showroom-layout.json'));
action('import-config', async () => {
  route();
  const file = $('import-config').files[0];
  if (!file) return;
  if (file.size > 1024 * 1024) throw new Error('配置文件过大。');
  const value = JSON.parse(await file.text());
  if (!Array.isArray(value.vehicles) || !Array.isArray(value.cameras) || !Number.isFinite(
      value.width_m) || !Number.isFinite(value.height_m) || !/^[a-f0-9]{32}$/.test(value
      .floorplan_id)) throw new Error('配置结构不完整。');
  const img = await imageFrom(base + route('/floorplans/' + value.floorplan_id + '.png'));
  state.floorplan = value.floorplan_id;
  state.mapImage = img;
  state.vehicles = value.vehicles;
  state.cameras = value.cameras;
  $('map-width').value = value.width_m;
  $('map-height').value = value.height_m;
  $('effective').value = localTime(new Date(value.effective_at));
  state.mode = null;
  state.points = [];
  state.polygon = [];
  state.pending = null;
  state.dirty = true;
  renderEditors();
  notify('配置已载入草稿，发布时进行完整校验。图片 ID 必须属于当前门店；跨服务请先重新上传图片。');
}, 'change');
let liveImageKey = '',
  liveImage = null;
async function drawLive() {
  const layout = state.layouts.filter(l => l.effective_at <= Date.now() / 1000).at(-1);
  if (!layout) {
    canvasBase('live-map', null);
    $('live-hint').textContent = '请先发布已生效的布局。';
    return;
  }
  const key = state.sid + layout.floorplan_id;
  if (liveImageKey !== key) {
    liveImage = await imageFrom(base + route('/floorplans/' + layout.floorplan_id + '.png'));
    liveImageKey = key;
  }
  const c = canvasBase('live-map', liveImage, layout.width_m / layout.height_m);
  layout.vehicles.forEach(v => drawPolygon(c, v.polygon, layout.width_m, layout.height_m, v
  .name));
  state.live.filter(p => p.layout === layout.version && p.x !== null && p.y !== null).forEach(p =>
    drawPoint(c, p.x / layout.width_m * c.canvas.width, p.y / layout.height_m * c.canvas.height,
      `G${p.gid} / C${p.camera}`, '#3659b9'));
  $('live-hint').textContent = `当前布局 v${layout.version} · 显示模型位置近似。跨运行身份不自动去重；区域冲突会在日报中剔除。`;
}
async function refreshLive() {
  if (!state.sid) return;
  const sid = state.sid;
  const data = await api(route('/live'));
  if (sid !== state.sid) return;
  state.layouts = data.layouts;
  state.live = data.positions;
  $('live-count').textContent = `${data.positions.length} 个观察`;
  $('bindings').replaceChildren(...data.bindings.map(b => {
    const row = document.createElement('div');
    row.className = 'item';
    const text = document.createElement('div');
    text.innerHTML =
      `<strong>${esc(b.run.slice(0,8))}</strong><small>${b.paused?'分析已暂停':b.error?esc(b.error):b.caught_up?'已读至当前日志末尾':'等待 / 补读中'} · 上游 ${esc(b.status)}</small><small>事件丢弃 ${Number(b.dropped)||0}</small>`;
    const button = document.createElement('button');
    button.className = 'secondary';
    button.textContent = b.paused ? '恢复' : '暂停';
    button.onclick = async () => {
      button.disabled = true;
      try {
        await api(route('/bindings/' + b.run + '/pause'), {
          paused: !b.paused
        });
        await refreshLive();
      } catch (error) {
        notify(error.message, true);
      } finally {
        button.disabled = false;
      }
    };
    row.append(text, button);
    return row;
  }));
  if (!data.bindings.length) $('bindings').textContent = '尚未绑定追踪任务。';
  if (!document.activeElement?.closest('#positions')) {
    $('positions').innerHTML = data.positions.length ? data.positions.map(p =>
      `<tr><td>${esc(p.run.slice(0,8))} / ${p.gid}</td><td>${p.camera}</td><td>${p.x===null?'未知':p.x.toFixed(2)+', '+p.y.toFixed(2)}</td><td>${esc(p.vehicle||'区域外 / 未知')}</td><td><select aria-label="标记 GID ${p.gid} 的角色" data-run="${esc(p.run)}" data-gid="${p.gid}"><option value="staff" ${p.role==='staff'?'selected':''}>员工（日报排除）</option><option value="visitor" ${p.role==='visitor'?'selected':''}>访客</option><option value="unknown" ${!p.role||p.role==='unknown'?'selected':''}>未知</option></select></td></tr>`
      ).join('') : '<tr><td colspan="5">暂无最近 10 秒的观察；请检查任务、绑定与消费状态。</td></tr>';
  }
  await drawLive();
}
$('positions').addEventListener('change', async e => {
  const select = e.target;
  if (!select.dataset.run || !select.value) return;
  try {
    await api(route('/roles'), {
      run_id: select.dataset.run,
      global_id: Number(select.dataset.gid),
      role: select.value
    });
    notify('角色已保存，请重新生成受影响日期的报告。');
  } catch (error) {
    notify(error.message, true);
  }
});

const trajectoryImages = new Map();
let expandedTrajectoryCamera = null;

function trajectoryCard(title, cameraId = null) {
  const card = document.createElement('article');
  card.className = 'trajectory-camera-card';
  if (cameraId !== null) {
    card.dataset.cameraId = cameraId;
    if (String(cameraId) === String(expandedTrajectoryCamera)) {
      card.classList.add('expanded');
    }
  }
  const header = document.createElement('div');
  header.className = 'trajectory-camera-header';
  const heading = document.createElement('h3');
  heading.textContent = title;
  header.append(heading);
  if (cameraId !== null) {
    const expand = document.createElement('button');
    expand.type = 'button';
    expand.className = 'trajectory-expand secondary';
    expand.dataset.expandTrajectory = cameraId;
    expand.textContent = card.classList.contains('expanded') ? '还原' : '放大';
    expand.setAttribute('aria-label', `${title}${expand.textContent}`);
    header.append(expand);
  }
  const wrap = document.createElement('div');
  wrap.className = 'canvas-wrap';
  const canvas = document.createElement('canvas');
  canvas.width = 1000;
  canvas.height = 650;
  canvas.setAttribute('aria-label', title + '人物轨迹图');
  if (cameraId !== null) canvas.dataset.trajectoryCamera = cameraId;
  wrap.append(canvas);
  card.append(header, wrap);
  return {card, canvas};
}

function resetTrajectoryView() {
  state.trajectory = null;
  state.trajectoryRegions = [];
  state.regionAnalysis = null;
  state.regionDraft = null;
  trajectoryImages.clear();
  expandedTrajectoryCamera = null;
  $('trajectory-gid').replaceChildren(new Option('全部 GID', 'all'));
  $('trajectory-summary').textContent =
    '轨迹以 run_id + GID 为身份范围；不同摄像头和断检后的轨迹分段绘制。';
  $('download-trajectory').hidden = true;
  $('download-trajectory').removeAttribute('href');
  $('trajectory-region-panel').hidden = true;
  $('download-region-analysis').hidden = true;
  renderRegionPanel();
  drawTrajectory().catch(error => notify(error.message, true));
}

function trajectoryColor(gid) {
  return `hsl(${Math.round((Number(gid) * 137.508) % 360)} 68% 39%)`;
}

const regionPalette = ['#0f766e', '#b45309', '#be123c', '#1d4ed8', '#7e22ce', '#4d7c0f'];

function regionDuration(seconds) {
  const value = Number(seconds || 0);
  if (value < 60) return `${value.toFixed(1)}秒`;
  const minutes = Math.floor(value / 60);
  return `${minutes}分${(value - minutes * 60).toFixed(1)}秒`;
}

function drawRegionPolygon(context, region, pending = false) {
  const points = region.polygon || region.points || [];
  if (!points.length) return;
  context.save();
  context.beginPath();
  points.forEach(([x, y], index) => {
    const px = x * context.canvas.width, py = y * context.canvas.height;
    if (index) context.lineTo(px, py);
    else context.moveTo(px, py);
  });
  if (!pending && points.length >= 3) context.closePath();
  context.strokeStyle = region.color || '#0f766e';
  context.lineWidth = pending ? 4 : 3;
  context.setLineDash(pending ? [10, 7] : []);
  context.stroke();
  if (!pending && points.length >= 3) {
    context.globalAlpha = .15;
    context.fillStyle = region.color || '#0f766e';
    context.fill();
    context.globalAlpha = 1;
    const [x, y] = points[0];
    const stats = state.regionAnalysis?.regions?.find(item => item.id === region.id);
    const label = stats ? `${region.name} · ${stats.visitor_count}人 · ${regionDuration(stats.total_dwell_seconds)}` : region.name;
    context.font = 'bold 17px sans-serif';
    context.lineWidth = 4;
    context.strokeStyle = '#fff';
    context.strokeText(label, x * context.canvas.width + 8, y * context.canvas.height - 8);
    context.fillStyle = region.color || '#0f766e';
    context.fillText(label, x * context.canvas.width + 8, y * context.canvas.height - 8);
  }
  context.setLineDash([]);
  context.fillStyle = region.color || '#0f766e';
  points.forEach(([x, y]) => {
    context.beginPath();
    context.arc(x * context.canvas.width, y * context.canvas.height, pending ? 6 : 4, 0, Math.PI * 2);
    context.fill();
  });
  context.restore();
}

function drawRegionOverlays(context, cameraId) {
  state.trajectoryRegions.filter(region => region.camera_id === cameraId)
    .forEach(region => drawRegionPolygon(context, region));
}

function renderRegionPanel() {
  const videoMode = state.trajectory?.type === 'offline_video_trajectories';
  const panel = $('trajectory-region-panel');
  panel.hidden = !videoMode || (!state.trajectoryRegions.length && !state.regionAnalysis);
  if (!videoMode) return;
  if (!panel.hidden) panel.open = true;

  const list = $('trajectory-region-list');
  if (!state.trajectoryRegions.length) {
    list.innerHTML = '<p class="muted">本次任务没有预先标注区域。</p>';
  } else {
    list.replaceChildren(...state.trajectoryRegions.map(region => {
      const row = document.createElement('div');
      row.className = 'item region-chip';
      const main = document.createElement('div');
      main.className = 'region-chip-main';
      const swatch = document.createElement('span');
      swatch.className = 'region-swatch';
      swatch.style.background = region.color;
      const text = document.createElement('span');
      text.innerHTML = `<strong>${esc(region.name)}</strong><small>摄像头 ${region.camera_id} · 处理前标注</small>`;
      main.append(swatch, text);
      row.append(main);
      return row;
    }));
  }

  const output = $('trajectory-region-results');
  const analysis = state.regionAnalysis;
  if (!analysis) {
    output.innerHTML = '<p class="muted">区域统计尚未生成。</p>';
  } else if (!analysis.regions.length) {
    output.innerHTML = '<p class="muted">当前没有区域统计。</p>';
  } else {
    const rows = analysis.regions.map(region =>
      `<tr><td><span class="region-swatch" style="display:inline-block;background:${esc(region.color)}"></span> ${esc(region.name)}<br><small>摄像头 ${region.camera_id}</small></td><td>${region.visitor_count}</td><td>${region.visit_count}</td><td>${regionDuration(region.total_dwell_seconds)}</td><td>${regionDuration(region.unknown_seconds)}</td></tr>`
    ).join('');
    const details = analysis.regions.map(region => {
      const people = region.people.length ? region.people.map(person =>
        `<li>GID ${person.global_id}：${person.visit_count} 次，${regionDuration(person.total_dwell_seconds)}${person.unknown_seconds ? `，未知 ${regionDuration(person.unknown_seconds)}` : ''}</li>`
      ).join('') : '<li>没有达到有效进入时长的人物。</li>';
      return `<details><summary>${esc(region.name)} · 人员明细</summary><ul class="region-people">${people}</ul></details>`;
    }).join('');
    output.innerHTML = `<table class="region-results"><thead><tr><th>区域</th><th>人数</th><th>访问</th><th>有效停留</th><th>断检未知</th></tr></thead><tbody>${rows}</tbody></table>${details}`;
  }
  $('download-region-analysis').hidden = !analysis;
  if (analysis) {
    $('download-region-analysis').href = `${base}${route(`/trajectories/${analysis.job_id}/video/regions`)}?download=true`;
  }
}

async function loadRegionAnalysis(jobId) {
  const result = await api(route(`/trajectories/${jobId}/video/regions`));
  if (state.trajectory?.job_id !== jobId) return;
  let analysis = result.analysis;
  if (analysis && analysis.source_trajectory_generated_at !== state.trajectory.generated_at) {
    analysis = await api(route(`/trajectories/${jobId}/video/regions/recompute`), {});
    if (state.trajectory?.job_id !== jobId) return;
  }
  if (analysis) {
    state.trajectoryRegions = analysis.regions.map(({id, name, camera_id, color, polygon}) =>
      ({id, name, camera_id, color, polygon}));
    $('region-min-visit').value = analysis.parameters.min_visit_seconds;
    $('region-max-gap').value = analysis.parameters.max_gap_seconds;
    state.regionAnalysis = analysis.source_trajectory_generated_at === state.trajectory.generated_at ?
      analysis : null;
  }
  renderRegionPanel();
  await drawTrajectory();
}

function drawTrackLines(context, tracks, width, height, selected, cameraId = null) {
  const visible = [];
  for (const track of tracks) {
    const segments = track.segments.filter(segment =>
      cameraId === null || segment.camera_id === cameraId);
    if (!segments.length) continue;
    visible.push(track);
    const color = trajectoryColor(track.global_id);
    for (const segment of segments) {
      const points = segment.points;
      if (!points.length) continue;
      context.save();
      context.strokeStyle = color;
      context.lineWidth = selected === 'all' ? 3 : 5;
      context.lineJoin = 'round';
      context.lineCap = 'round';
      context.shadowColor = '#fff9';
      context.shadowBlur = 2;
      context.beginPath();
      const step = Math.max(1, Math.ceil(points.length / 3000));
      const displayPoints = points.filter((_, index) => index % step === 0);
      if (displayPoints.at(-1) !== points.at(-1)) displayPoints.push(points.at(-1));
      displayPoints.forEach((point, index) => {
        const x = point.x / width * context.canvas.width;
        const y = point.y / height * context.canvas.height;
        if (index) context.lineTo(x, y);
        else context.moveTo(x, y);
      });
      context.stroke();
      const first = points[0], last = points.at(-1);
      const fx = first.x / width * context.canvas.width;
      const fy = first.y / height * context.canvas.height;
      const lx = last.x / width * context.canvas.width;
      const ly = last.y / height * context.canvas.height;
      context.shadowBlur = 0;
      context.fillStyle = '#fff';
      context.strokeStyle = color;
      context.lineWidth = 3;
      context.beginPath();
      context.arc(fx, fy, 6, 0, Math.PI * 2);
      context.fill();
      context.stroke();
      context.fillStyle = color;
      context.beginPath();
      context.arc(lx, ly, 7, 0, Math.PI * 2);
      context.fill();
      context.restore();
    }
    const latest = segments.reduce((best, segment) =>
      !best || segment.end_time > best.end_time ? segment : best, null);
    const last = latest.points.at(-1);
    const lx = last.x / width * context.canvas.width;
    const ly = last.y / height * context.canvas.height;
    context.save();
    context.font = 'bold 17px sans-serif';
    context.lineWidth = 4;
    context.strokeStyle = '#fff';
    context.strokeText(`G${track.global_id}`, lx + 10, ly - 8);
    context.fillStyle = color;
    context.fillText(`G${track.global_id}`, lx + 10, ly - 8);
    context.restore();
  }
  return visible;
}

async function drawTrajectory() {
  const document = state.trajectory;
  const container = $('trajectory-maps');
  if (!document) {
    const placeholder = trajectoryCard('尚未载入轨迹');
    container.replaceChildren(placeholder.card);
    canvasBase(placeholder.canvas, null);
    $('trajectory-count').textContent = '尚未载入';
    $('trajectory-hint').textContent = '上传视频并开始处理，完成后将在这里按摄像头显示轨迹。';
    return;
  }
  const videoMode = document.type === 'offline_video_trajectories';
  const selected = $('trajectory-gid').value || 'all';
  const tracks = document.trajectories.filter(track =>
    selected === 'all' || String(track.global_id) === selected);
  if (videoMode) {
    const cards = document.source.cameras.map(camera => ({
      camera,
      ...trajectoryCard(`摄像头 ${camera.camera_id}`, camera.camera_id),
    }));
    container.replaceChildren(...cards.map(item => item.card));
    await Promise.all(cards.map(async item => {
      const camera = item.camera;
      const key = `${document.job_id}:${camera.camera_id}`;
      if (!trajectoryImages.has(key)) {
        try {
          trajectoryImages.set(key, await imageFrom(
            `${base}/tracking/jobs/${document.job_id}/cameras/${camera.camera_id}/frame.jpg`
          ));
        } catch (_) {
          trajectoryImages.set(key, null);
        }
      }
      const context = canvasBase(
        item.canvas, trajectoryImages.get(key), camera.width / camera.height
      );
      const visible = drawTrackLines(
        context, tracks, camera.width, camera.height, selected, camera.camera_id
      );
      drawRegionOverlays(context, camera.camera_id);
      item.card.querySelector('h3').textContent =
        `摄像头 ${camera.camera_id} · ${visible.length} 个 GID`;
    }));
    $('trajectory-count').textContent = `${tracks.length} 个 GID · ${cards.length} 路摄像头`;
    $('trajectory-hint').textContent =
      `任务 ${document.job_id.slice(0,8)} · 所有摄像头同时显示 · 坐标为检测框底边中心。空心点为分段起点，实心点为终点。`;
    renderRegionPanel();
  } else {
    const layout = document.layout;
    const key = state.sid + layout.floorplan_id;
    if (!trajectoryImages.has(key)) trajectoryImages.set(
      key, await imageFrom(base + route('/floorplans/' + layout.floorplan_id + '.png'))
    );
    const item = trajectoryCard(`平面图布局 v${layout.version}`);
    container.replaceChildren(item.card);
    const context = canvasBase(
      item.canvas, trajectoryImages.get(key), layout.width_m / layout.height_m
    );
    layout.vehicles.forEach(vehicle => drawPolygon(
      context, vehicle.polygon, layout.width_m, layout.height_m, vehicle.name
    ));
    drawTrackLines(context, tracks, layout.width_m, layout.height_m, selected);
    $('trajectory-count').textContent = `${tracks.length} 个 GID`;
    $('trajectory-hint').textContent =
      `任务 ${document.job_id.slice(0,8)} · 布局 v${layout.version} · 空心点为分段起点，实心点为终点。断检或摄像头变化不会直接连线。`;
    renderRegionPanel();
  }
}

function setTrajectory(document) {
  state.trajectory = document;
  state.trajectoryRegions = [];
  state.regionAnalysis = null;
  state.regionDraft = null;
  const current = $('trajectory-gid').value;
  $('trajectory-gid').replaceChildren(
    new Option('全部 GID', 'all'),
    ...document.trajectories.map(track => new Option(
      `GID ${track.global_id} · ${track.point_count} 点 · ${track.segments.length} 段`,
      track.global_id
    ))
  );
  if (document.trajectories.some(track => String(track.global_id) === current)) {
    $('trajectory-gid').value = current;
  }
  const rejected = Object.values(document.summary.rejected || {}).reduce((a, b) => a + b, 0);
  $('trajectory-summary').textContent =
    `${document.summary.identities} 个 GID，${document.summary.segments} 段，${document.summary.points} 个有效坐标；排除 ${rejected} 条无效或不可映射观察。`;
  $('download-trajectory').hidden = false;
  $('download-trajectory').href = document.type === 'offline_video_trajectories' ?
    `${base}${route(`/trajectories/${document.job_id}/video`)}?download=true` :
    `${base}${route(`/trajectories/${document.job_id}/${document.layout.version}`)}?download=true`;
  renderRegionPanel();
  drawTrajectory().catch(error => notify(error.message, true));
  if (document.type === 'offline_video_trajectories') {
    loadRegionAnalysis(document.job_id).catch(error => notify(error.message, true));
  }
}

action('refresh-trajectory-jobs', async () => {
  await Promise.all([refreshTrajectoryJobs(), refreshTrajectoryFiles()]);
  renderTrajectoryLayouts();
});
$('trajectory-layouts').addEventListener('change', renderTrajectoryVideos);
$('annotate-regions-option').addEventListener('change', () => {
  state.regionDraft = null;
  renderTrajectoryVideos();
  if ($('annotate-regions-option').checked) {
    requestAnimationFrame(() => $('trajectory-video-list').scrollIntoView({
      behavior: 'smooth', block: 'start'
    }));
  }
});
$('trajectory-videos').addEventListener('change', event => {
  const existing = new Set(state.trajectoryVideos.map(item => videoKey(item.file)));
  const used = new Set(state.trajectoryVideos.map(item => item.camera_id));
  for (const file of event.target.files) {
    if (existing.has(videoKey(file))) continue;
    let cameraId = 0;
    while (used.has(cameraId)) cameraId += 1;
    state.trajectoryVideos.push({
      file,
      camera_id: cameraId,
      regions: [],
      previewUrl: URL.createObjectURL(file),
      previewVideo: null,
      previewReady: false,
      forceServerPreview: false,
      previewError: ''
    });
    existing.add(videoKey(file));
    used.add(cameraId);
  }
  event.target.value = '';
  renderTrajectoryVideos();
});
$('trajectory-video-list').addEventListener('change', event => {
  if (event.target.matches('select[data-index]')) {
    const item = state.trajectoryVideos[Number(event.target.dataset.index)];
    if (item) item.camera_id = Number(event.target.value);
    return;
  }
  if (event.target.matches('input[data-region-name-index]')) {
    const item = state.trajectoryVideos[Number(event.target.dataset.regionNameIndex)];
    const region = item?.regions[Number(event.target.dataset.regionIndex)];
    if (region) {
      region.name = event.target.value.trim();
      drawPretrackPreview(item);
    }
    return;
  }
  if (event.target.matches('input[data-preview-time-index]')) {
    const item = state.trajectoryVideos[Number(event.target.dataset.previewTimeIndex)];
    if (item?.previewVideo) item.previewVideo.currentTime = Number(event.target.value);
  }
});
$('trajectory-video-list').addEventListener('input', event => {
  if (event.target.matches('input[data-region-name-index]')) {
    const item = state.trajectoryVideos[Number(event.target.dataset.regionNameIndex)];
    const region = item?.regions[Number(event.target.dataset.regionIndex)];
    if (region) {
      region.name = event.target.value;
      drawPretrackPreview(item);
    }
    return;
  }
  if (event.target.matches('input[data-preview-time-index]')) {
    const item = state.trajectoryVideos[Number(event.target.dataset.previewTimeIndex)];
    if (item?.previewVideo) item.previewVideo.currentTime = Number(event.target.value);
  }
});
$('trajectory-video-list').addEventListener('click', event => {
  const removeRegion = event.target.closest('[data-remove-pretrack-region]');
  if (removeRegion) {
    event.preventDefault();
    const item = state.trajectoryVideos[Number(removeRegion.dataset.removePretrackRegion)];
    if (item) item.regions.splice(Number(removeRegion.dataset.regionIndex), 1);
    renderTrajectoryVideos();
    return;
  }
  const button = event.target.closest('[data-remove-video]');
  if (!button) return;
  event.preventDefault();
  const [removed] = state.trajectoryVideos.splice(Number(button.dataset.removeVideo), 1);
  if (removed) {
    state.trajectoryUploads.delete(videoKey(removed.file));
    releaseTrajectoryVideo(removed);
  }
  renderTrajectoryVideos();
});

function previewPoint(event, canvas) {
  const bounds = canvas.getBoundingClientRect();
  return [
    Math.min(1, Math.max(0, (event.clientX - bounds.left) / bounds.width)),
    Math.min(1, Math.max(0, (event.clientY - bounds.top) / bounds.height))
  ];
}

$('trajectory-video-list').addEventListener('pointerdown', event => {
  const canvas = event.target.closest('canvas[data-region-preview-index]');
  if (!canvas || !$('annotate-regions-option').checked) return;
  const itemIndex = Number(canvas.dataset.regionPreviewIndex);
  const item = state.trajectoryVideos[itemIndex];
  if (!item?.previewReady) return notify('视频预览尚未加载完成，暂时不能标注。', true);
  event.preventDefault();
  const start = previewPoint(event, canvas);
  state.regionDraft = {itemIndex, start, current: start, pointerId: event.pointerId};
  canvas.setPointerCapture(event.pointerId);
  drawPretrackPreview(item);
});
$('trajectory-video-list').addEventListener('pointermove', event => {
  const draft = state.regionDraft;
  if (!draft || draft.pointerId !== event.pointerId) return;
  const canvas = state.trajectoryVideos[draft.itemIndex]?.previewCanvas;
  if (!canvas) return;
  draft.current = previewPoint(event, canvas);
  drawPretrackPreview(state.trajectoryVideos[draft.itemIndex]);
});
function finishPretrackRegion(event) {
  const draft = state.regionDraft;
  if (!draft || draft.pointerId !== event.pointerId) return;
  const item = state.trajectoryVideos[draft.itemIndex];
  const canvas = item?.previewCanvas;
  if (canvas) draft.current = previewPoint(event, canvas);
  state.regionDraft = null;
  if (!item) return;
  const left = Math.min(draft.start[0], draft.current[0]);
  const right = Math.max(draft.start[0], draft.current[0]);
  const top = Math.min(draft.start[1], draft.current[1]);
  const bottom = Math.max(draft.start[1], draft.current[1]);
  if (right - left < .01 || bottom - top < .01) {
    drawPretrackPreview(item);
    return notify('拖出的区域太小，请按住鼠标拖出一个清晰的矩形。', true);
  }
  const number = item.regions.length + 1;
  const colorIndex = state.trajectoryVideos.reduce((sum, value) =>
    sum + value.regions.length, 0);
  item.regions.push({
    id: `region_${Date.now().toString(36)}_${draft.itemIndex}_${number}`,
    name: `区域 ${number}`,
    color: regionPalette[colorIndex % regionPalette.length],
    polygon: [[left, top], [right, top], [right, bottom], [left, bottom]].map(
      point => point.map(value => Number(value.toFixed(6))))
  });
  renderTrajectoryVideos();
}
$('trajectory-video-list').addEventListener('pointerup', finishPretrackRegion);
$('trajectory-video-list').addEventListener('pointercancel', event => {
  if (state.regionDraft?.pointerId !== event.pointerId) return;
  const item = state.trajectoryVideos[state.regionDraft.itemIndex];
  state.regionDraft = null;
  if (item) drawPretrackPreview(item);
});
action('start-trajectory-workflow', async () => {
  if (state.trajectoryWorkflow &&
      !['completed', 'failed', 'cancelled', 'mapping_failed'].includes(state.trajectoryWorkflow.status)) {
    throw new Error('当前已有离线轨迹任务正在处理，请等待完成或先停止任务。');
  }
  if (!state.trajectoryVideos.length) throw new Error('请至少选择一个离线视频。');
  if ($('annotate-regions-option').checked && !$('generate-trajectory-option').checked) {
    throw new Error('区域统计需要先勾选“处理完成后生成轨迹图”。');
  }
  const items = state.trajectoryVideos.map(item => ({...item}));
  if ($('annotate-regions-option').checked) {
    await Promise.all(items.map(item => item.previewFallbackPromise).filter(Boolean));
    if (items.some(item => !item.previewReady)) {
      throw new Error('至少有一路视频无法生成标注预览，请检查视频文件和两个服务。');
    }
  }
  const cameraIds = items.map(item => item.camera_id).sort((a, b) => a - b);
  if (new Set(cameraIds).size !== cameraIds.length) throw new Error('每个视频必须对应不同的摄像头。');
  if (cameraIds.some((id, index) => id !== index)) {
    throw new Error('当前需要从摄像头 0 开始连续选择，例如 0、1、2。');
  }
  const annotateRegions = $('annotate-regions-option').checked;
  const regions = annotateRegions ? items.flatMap(item => (item.regions || []).map(region => ({
    ...region,
    name: region.name.trim(),
    camera_id: item.camera_id
  }))) : [];
  if (annotateRegions && !regions.length) {
    throw new Error('已选择区域统计，请先在至少一路视频预览上拖出一个区域。');
  }
  if (regions.some(region => !region.name)) throw new Error('区域名称不能为空。');
  const minVisit = Number($('region-min-visit').value);
  const maxGap = Number($('region-max-gap').value);
  if (!(minVisit >= .1 && minVisit <= 600)) throw new Error('有效进入时长应为 0.1～600 秒。');
  if (!(maxGap >= .1 && maxGap <= 10)) throw new Error('断检上限应为 0.1～10 秒。');
  const videos = [];
  for (const [index, item] of [...items].sort((a, b) => a.camera_id - b.camera_id).entries()) {
    const key = videoKey(item.file);
    let uploaded = await reusableTrajectoryUpload(item.file);
    if (!uploaded) {
      uploaded = await uploadTrajectoryVideo(item.file, index + 1, items.length);
      state.trajectoryUploads.set(key, uploaded);
      if (state.reusableUploads) state.reusableUploads.unshift(uploaded);
      renderTrajectoryVideos();
    }
    videos.push({upload_id: uploaded.id, camera_id: item.camera_id});
  }
  const result = await api(route('/trajectory-workflows'), {
    generate_trajectory: $('generate-trajectory-option').checked,
    offline_output_size: $('trajectory-output-size').value,
    videos,
    region_min_visit_seconds: minVisit,
    region_max_gap_seconds: maxGap,
    regions
  });
  renderTrajectoryWorkflow(result);
  notify('视频已经上传，正在使用原离线追踪链路处理。');
  scheduleTrajectoryPoll(result.workflow.run, 300);
});
action('stop-trajectory-workflow', async () => {
  const run = state.trajectoryWorkflow?.run;
  if (!run) throw new Error('当前没有可以停止的离线轨迹任务。');
  const result = await api(route(`/trajectory-workflows/${run}/stop`), {});
  renderTrajectoryWorkflow(result);
  scheduleTrajectoryPoll(run, 300);
});
action('generate-trajectory', async () => {
  const jobId = $('trajectory-jobs').value;
  const layoutVersion = Number($('trajectory-layouts').value);
  if (!jobId) throw new Error('请选择已经完成的离线任务。');
  const body = {job_id: jobId};
  if (layoutVersion) body.layout_version = layoutVersion;
  const document = await api(route('/trajectories'), body);
  const value = layoutVersion ? `${jobId}:layout:${layoutVersion}` : `${jobId}:video`;
  await refreshTrajectoryFiles(value);
  setTrajectory(document);
  notify('轨迹 JSON 已生成并保存，可以筛选 GID 或下载文件。');
});
action('load-trajectory', async () => {
  const [jobId, mode, version] = $('trajectory-files').value.split(':');
  if (!jobId || !mode) throw new Error('请选择已经生成的轨迹文件。');
  setTrajectory(await api(route(mode === 'video' ?
    `/trajectories/${jobId}/video` : `/trajectories/${jobId}/${version}`)));
});
$('trajectory-gid').addEventListener('change', () => {
  drawTrajectory().catch(error => notify(error.message, true));
});

$('trajectory-maps').addEventListener('click', event => {
  const button = event.target.closest('[data-expand-trajectory]');
  if (!button) return;
  const camera = button.dataset.expandTrajectory;
  expandedTrajectoryCamera = String(expandedTrajectoryCamera) === camera ? null : camera;
  drawTrajectory().catch(error => notify(error.message, true));
});

async function refreshReports() {
  if (!state.sid) return;
  const data = await api(route('/reports'));
  $('report-history').innerHTML = data.reports.length ? data.reports.map(r =>
    `<div class="item"><span><strong>${esc(r.day)}</strong><small>修订 ${r.revision} · ${esc(new Date(r.generated*1000).toLocaleString())}</small></span><span><a target="_blank" rel="noopener" href="${base+route('/reports/'+r.day+'.html')}">查看 HTML ↗</a> · <a href="${base+route('/reports/'+r.day+'.json?download=true')}">JSON 下载</a> · <a href="${base+route('/reports/'+r.day+'.html?download=true')}">HTML 下载</a></span></div>`
    ).join('') : '<p class="muted">还没有日报。可手动生成当日草稿。</p>';
}
action('refresh-reports', refreshReports);
action('generate', async () => {
  const day = $('report-day').value;
  if (!day) throw new Error('请选择日期。');
  const p = await api(route('/reports/' + day), {});
  $('report-summary').innerHTML =
    `<p><span class="pill">${esc(statuses[p.status])}</span> ${esc(day)} · ${esc(p.timezone)} · 修订 ${p.revision}</p><div class="cards">${[['人员会话',p.summary.people],['全部展车',p.summary.vehicles],['区域停留 / 分钟',(p.summary.valid_seconds/60).toFixed(1)],['未映射观察',p.summary.unmapped_observations]].map(([label,value])=>`<div class="card"><small>${esc(label)}</small><strong>${esc(value)}</strong></div>`).join('')}</div><p class="note">${p.warnings.map(esc).join('<br>')}</p>`;
  await refreshReports();
  notify('日报已生成；无数据或覆盖不足会明确标记，不作为零客流结论。');
});
$('effective').addEventListener('change', () => {
  state.dirty = true;
  renderEditors();
});
window.addEventListener('beforeunload', e => {
  if (state.dirty) {
    e.preventDefault();
    e.returnValue = '';
  }
});
async function heartbeat() {
    try {
      const health = await api('/health');
      $('connection').textContent = health.worker_error ? '分析后台异常：' + health.worker_error :
        '分析服务已连接';
      const url = new URL(health.tracking_url);
      if (['http:', 'https:'].includes(url.protocol)) {
        for (const mode of ['online', 'offline']) {
          const target = new URL(url.href);
          target.searchParams.set('mode', mode);
          $('nav-' + mode).href = target.href;
          $('nav-' + mode).setAttribute('aria-disabled', 'false');
        }
      }
      if (state.sid) await refreshLive();
    } catch (error) {
      $('connection').textContent = '分析服务连接中断';
    } finally {
      setTimeout(heartbeat, 3000);
    }
  }
  (async () => {
    try {
      effectiveDefault(true);
      await refreshStores();
      try {
        await Promise.all([refreshJobs(), refreshTrajectoryJobs()]);
      } catch (error) {
        notify(error.message, true);
      }
      await heartbeat();
    } catch (error) {
      notify(error.message, true);
      $('connection').textContent = '连接失败，请刷新页面重试';
    }
  })();
