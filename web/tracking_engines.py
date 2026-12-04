"""Frame-based adapters for the two external multi-camera trackers."""
from collections import deque
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from web.engine_process import engine_paths


def add_import_paths(*paths):
    sys.path[:0] = [str(path) for path in paths]


def load_engine(version, view_count):
    if not torch.cuda.is_available():
        raise RuntimeError('CrossMOT 和 GMT 需要可用的 CUDA 显卡。')
    root, weights = engine_paths(version)
    if version == 'crossmot_original':
        return CrossMOTOriginalEngine(root, weights, view_count)
    if version == 'gmt':
        deps = Path(os.environ.get('MTMC_GMT_DEPS', root.parent / 'GMT_repro/deps'))
        return GMTEngine(root, deps, weights, view_count)
    raise ValueError(f'未知追踪版本 {version}')


def make_track(frame, identity, box, confidence):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (float(value) for value in box)
    if identity < 1 or not all(map(math.isfinite, (x1, y1, x2, y2))):
        return None
    bbox = [max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2)]
    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        return None
    quality = min(1., max(0., float(confidence))) if math.isfinite(confidence) else 0.
    return {'local_id': int(identity), 'global_id': int(identity), 'bbox': bbox,
            'feature_quality': quality, 'feature_quality_reason': 'detector_confidence'}


def gmt_host_match_cues(_module, args, kwargs):
    # The released Transformer reads every cue as a Python int, twice.
    # Transfer the tensor once instead of synchronizing CUDA for each token.
    cues = kwargs.get('match_cues')
    if torch.is_tensor(cues) and cues.is_cuda:
        return args, {**kwargs, 'match_cues': cues.cpu()}
    return None


class CrossMOTDetector:
    min_observations = 0
    reference_width, reference_height = 1920, 1080

    def __init__(self, root, weights):
        if not weights.is_file():
            raise ValueError(f'CrossMOT 权重不存在：{weights}')
        code = root / 'CrossMOT/src'
        add_import_paths(root / 'compat', code, code / 'lib')
        import track as author
        from datasets.dataset.jde import letterbox

        self.options = author.opts().init([
            'mot', '--gpus', '0', '--test_divo', '--load_model', str(weights),
            '--conf_thres', '0.5', '--reid_dim', '512',
            '--single_view_threshold', '0.3', '--cross_view_threshold', '0.5'])
        opt = self.options
        self.model = author.create_model(opt.arch, opt.heads, opt.head_conv)
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
        self.model.load_state_dict(
            {key.removeprefix('module.'): value for key, value in checkpoint['state_dict'].items()},
            strict=True)
        self.model.cuda().eval()
        self.author, self.letterbox = author, letterbox
        self.frame = 0
        self.diagnostics = {'groups': 0, 'camera_frames': 0, 'detections': 0,
                            'model_ids_created': 0, 'detection_seconds': 0.,
                            'association_seconds': 0., 'model_output_seconds': 0.}

    def detect_heads(self, frame, heads):
        opt, author = self.options, self.author
        reference_width, reference_height = self.reference_width, self.reference_height
        input_width, input_height = 1088, 608
        image = (frame if frame.shape[:2] == (reference_height, reference_width)
                 else cv2.resize(frame, (reference_width, reference_height)))
        image, *_ = self.letterbox(image, height=input_height, width=input_width)
        image = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        image /= 255.
        blob = torch.from_numpy(image).cuda().unsqueeze(0)
        output = self.model(blob)[-1]
        detections, _, _, _, indices = author.mot_decode(
            output['hm'].sigmoid_(), output['wh'],
            reg=output['reg'] if opt.reg_offset else None, ltrb=opt.ltrb, K=opt.K)
        features = [author._tranpose_and_gather_feat(
            torch.nn.functional.normalize(output[head], dim=1), indices).squeeze(0).cpu().numpy()
            for head in heads]
        scale = max(input_width / input_height * reference_height, reference_width)
        meta = {'c': np.array([reference_width / 2, reference_height / 2], dtype=np.float32),
                's': scale, 'out_height': input_height // opt.down_ratio,
                'out_width': input_width // opt.down_ratio}
        detections = author.merge_outputs(opt, [author.post_process(opt, detections, meta)])[1]
        keep = detections[:, 4] > opt.conf_thres
        scores = detections[keep, 4]
        boxes = detections[keep, :4].astype(int)
        return boxes, scores, [feature[keep] for feature in features]

    def box_scale(self, frame):
        height, width = frame.shape[:2]
        return np.tile([width / self.reference_width, height / self.reference_height], 2)


class CrossMOTOriginalEngine(CrossMOTDetector):
    """Feed the author's MVTracker one timestamp group at a time."""

    def __init__(self, root, weights, view_count):
        super().__init__(root, weights)
        for name, value in [('int', int), ('float', float), ('bool', bool)]:
            if name not in np.__dict__:
                setattr(np, name, value)
        self.views = [f'View{i + 1}' for i in range(view_count)]
        self.sequence = {view: {} for view in self.views}
        self.tracker = self.author.MVTracker(self.options, self.views)
        self.updater = self.author.Update(self.options, self.sequence, self.tracker, 0, self.views)

    def frame_rows(self, frame):
        if frame is None:
            empty = np.empty((0, 10 + self.options.reid_dim))
            return {'detections': empty, 'view_detections': empty}
        boxes, scores, features = self.detect_heads(frame, ('single_view_id', 'id'))
        boxes[:, 2:] -= boxes[:, :2]
        rows = np.column_stack((np.full(len(boxes), self.frame), np.ones(len(boxes)), boxes,
                                scores, np.zeros((len(boxes), 3))))
        return {key: np.column_stack((rows, vectors))
                for key, vectors in zip(('detections', 'view_detections'), features, strict=True)}

    @torch.inference_mode()
    def update(self, frames):
        self.frame += 1
        started = perf_counter()
        for view, frame in zip(self.views, frames, strict=True):
            self.sequence[view] = self.frame_rows(frame)
        detected_at = perf_counter()
        self.updater.frame_matching(self.frame)
        self.updater.frame_callback(self.frame)
        associated_at = perf_counter()
        output = [[] for _ in frames]
        for index, (view, frame) in enumerate(zip(self.views, frames, strict=True)):
            if frame is None:
                continue
            self.updater.frame_display(None, self.frame, view)
            scale = self.box_scale(frame)
            for _, identity, *box in self.updater.result[view]:
                track = make_track(frame, identity, np.asarray(box) * scale, float('nan'))
                if track is not None:
                    track['feature_quality_reason'] = 'mvtracker_output_without_detection_score'
                    output[index].append(track)
            self.updater.result[view].clear()
        self.diagnostics['groups'] += 1
        self.diagnostics['camera_frames'] += sum(frame is not None for frame in frames)
        self.diagnostics['detections'] += sum(len(view['detections']) for view in self.sequence.values())
        self.diagnostics['model_ids_created'] = self.tracker.next_id[0] - 1
        self.diagnostics['detection_seconds'] += detected_at - started
        self.diagnostics['association_seconds'] += associated_at - detected_at
        self.diagnostics['model_output_seconds'] += perf_counter() - associated_at
        return output


class GMTEngine:
    def __init__(self, root, deps, weights, view_count):
        from unittest.mock import patch

        if not weights.is_file():
            raise ValueError(f'GMT 权重不存在：{weights}')
        code = root / 'GMT'
        add_import_paths(code / 'third_party/CenterNet2', code, code / 'detectron2', deps)

        from centernet.config import add_centernet_config
        from centernet.modeling.backbone.dlafpn import DLA
        from detectron2.config import get_cfg
        from detectron2.data import transforms
        from detectron2.modeling import build_model
        from detectron2.structures import Instances
        from gtr.config import add_gtr_config
        from gtr.data.custom_build_augmentation import build_custom_augmentation
        from gtr.modeling.meta_arch import gtr_rcnn

        cfg = get_cfg()
        add_centernet_config(cfg)
        add_gtr_config(cfg)
        cfg.merge_from_file(str(code / 'configs/DIVO_test.yaml'))
        cfg.MODEL.DEVICE = 'cuda'
        cfg.freeze()
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        with patch.object(DLA, 'load_pretrained_model', return_value=None):
            self.model = build_model(cfg).eval()
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
        self.model.load_state_dict(checkpoint['model'], strict=True)
        self.model.roi_heads.transformer.register_forward_pre_hook(gmt_host_match_cues, with_kwargs=True)
        self.augmentations = transforms.AugmentationList(build_custom_augmentation(cfg, False))
        self.aug_input = transforms.AugInput
        self.instances_type = Instances
        self.bank_candidates = gtr_rcnn.poss_ids
        self.bank_candidates.poss_ids = set()
        self.memory_bank = gtr_rcnn.old_reids
        self.memory_bank.old_reids = []
        gtr_rcnn.old_ids.old_ids = set()
        self.capacity = self.model.roi_heads.transformer.traj_emb.num_embeddings - 1
        self.view_count = view_count
        self.frame = 0
        self.history = deque()
        self.had_old_frames = False
        self.id_count = 0
        self.id_counts = {}
        self.id_examples = {}
        self.min_observations = self.model.min_track_len
        self.diagnostics = {'groups': 0, 'camera_frames': 0, 'detections': 0,
                            'model_ids_created': 0, 'detection_seconds': 0.,
                            'association_seconds': 0., 'model_output_seconds': 0.,
                            'history_queries_truncated': 0, 'archive_ids_evicted': 0}

    def detect(self, image, view):
        if image is None:
            return None
        height, width = image.shape[:2]
        aug = self.aug_input(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        self.augmentations(aug)
        tensor = torch.as_tensor(np.ascontiguousarray(aug.image.transpose(2, 0, 1)))
        record = {'image': tensor, 'height': height, 'width': width}
        instances, = self.model.inference(
            [record], self.view_count, [1, self.frame, self.frame], view, do_postprocess=False)
        # GMT compares boxes in normalized coordinates and concatenates
        # observations from different cameras into the same identity bank.
        resized_height, resized_width = instances.image_size
        boxes = instances.pred_boxes.clone()
        boxes.scale(1. / resized_width, 1. / resized_height)
        return self.instances_type((1, 1), **{**instances.get_fields(), 'pred_boxes': boxes})

    def new_ids(self, instances):
        count = len(instances)
        instances.track_ids = torch.arange(self.id_count + 1, self.id_count + count + 1,
                                           device=instances.reid_features.device)
        for offset in range(count):
            identity = self.id_count + offset + 1
            self.id_counts[identity] = 1
            self.id_examples[identity] = instances[offset]
        self.id_count += count

    def limit_history(self, prior):
        # A released GMT checkpoint has 400 association embeddings and a
        # reserved slot. An online task can outlive that many archived IDs.
        archived = self.memory_bank.old_reids
        candidates = self.bank_candidates.poss_ids
        bank_size = (len(archived[0]) if archived else 0) + len(candidates)
        if sum(map(len, prior)) <= self.capacity and bank_size <= self.capacity:
            return prior
        identities = torch.cat([instances.track_ids for instances in prior])
        recent = list(dict.fromkeys(reversed(identities.tolist())))
        if bank_size > self.capacity:
            active = set(recent)
            dormant = sorted(candidates - active)
            discarded = dormant[:-self.capacity]
            candidates.difference_update(discarded)
            slots = self.capacity - min(len(dormant), self.capacity)
            if archived and len(archived[0]) > slots:
                split = len(archived[0]) - slots
                discarded.extend(archived[0].track_ids[:split].tolist())
                archived[:] = [archived[0][split:]] if slots else []
            for identity in set(discarded) - active - candidates:
                self.id_counts.pop(identity, None)
                self.id_examples.pop(identity, None)
            self.diagnostics['archive_ids_evicted'] += len(set(discarded))
        if len(recent) <= self.capacity:
            return prior
        self.diagnostics['history_queries_truncated'] += 1
        keep = identities.new_tensor(recent[:self.capacity])
        return [instances[torch.isin(instances.track_ids, keep)] for instances in prior]

    def associate(self, current, received):
        model = self.model
        if not self.history:
            # Official first-frame ordering: seed with the most detections,
            # breaking ties in favor of the higher camera index.
            anchor = max(range(self.view_count), key=lambda view: (len(current[view]), view))
            self.new_ids(current[anchor])
            window = [current[anchor]]
            for view, instances in enumerate(current):
                if view == anchor:
                    continue
                if not len(instances) and (not received[view] or not any(map(len, window))):
                    self.new_ids(instances)
                    window.append(instances)
                    continue
                candidates = self.limit_history(window) + [instances]
                k = len(candidates) - 1
                logits, boxes, _, previous, _ = model.get_asso(candidates, k)
                candidates, self.id_count, self.id_counts, self.id_examples = model.run_first_tracker_plus(
                    candidates, [logits[0][:, :previous]], boxes[:previous], k, self.id_count,
                    self.id_counts, self.id_examples)
                current[view] = candidates[-1]
                window.append(current[view])
            return

        window = [instances for batch in self.history for instances in batch]
        for view, instances in enumerate(current):
            # A decoded frame with zero detections still has an empty query in
            # the released entry. Skipping it changes the trajectory embeddings
            # sampled by the next query.
            if not len(instances) and (not received[view] or not any(map(len, window))):
                self.new_ids(instances)
                window.append(instances)
                continue
            candidates = self.limit_history(window) + [instances]
            k = len(candidates) - 1
            logits, boxes, _, previous, _ = model.get_asso(candidates, k)
            # The author's bank checks only whether pre-window frames exist.
            candidates, self.id_count, self.id_counts = model.run_global_tracker_plus(
                self.view_count, candidates, [logits[0][:, :previous]], boxes[:previous], k,
                self.id_count, self.id_counts, self.id_examples,
                [None] if self.had_old_frames else [], view)
            current[view] = candidates[-1]
            window.append(current[view])
        # Re-identification uses the first observation and the last bank_size
        # features. Keep those instead of retaining every observation forever.
        for instances in current:
            for identity in instances.track_ids.tolist():
                examples = self.id_examples[identity]
                if len(examples) > model.bank_size + 1:
                    self.id_examples[identity] = self.instances_type.cat([
                        examples[:1], examples[-model.bank_size:]])

    @torch.inference_mode()
    def update(self, frames):
        self.frame += 1
        started = perf_counter()
        detections = [self.detect(frame, view) for view, frame in enumerate(frames)]
        detected_at = perf_counter()
        template = next(instances for instances in detections if instances is not None)
        current = [instances if instances is not None else template[:0] for instances in detections]
        if len(self.history) >= self.model.test_len and self.history:
            self.history.popleft()
            self.had_old_frames = True
        self.associate(current, [instances is not None for instances in detections])
        associated_at = perf_counter()
        self.history.append(current)
        self.observation_gids = []
        result = [[] for _ in frames]
        for index, (frame, instances) in enumerate(zip(frames, current)):
            if frame is None:
                continue
            height, width = frame.shape[:2]
            boxes = instances.pred_boxes.clone()
            boxes.scale(width, height)
            identities = instances.track_ids.tolist()
            self.observation_gids.extend(identities)
            for identity, box, score in zip(
                identities, boxes.tensor.tolist(), instances.scores.tolist(),
            ):
                track = make_track(frame, identity, box, score)
                if track is not None:
                    result[index].append(track)
        self.diagnostics['groups'] += 1
        self.diagnostics['camera_frames'] += sum(frame is not None for frame in frames)
        self.diagnostics['detections'] += len(self.observation_gids)
        self.diagnostics['model_ids_created'] = self.id_count
        self.diagnostics['detection_seconds'] += detected_at - started
        self.diagnostics['association_seconds'] += associated_at - detected_at
        self.diagnostics['model_output_seconds'] += perf_counter() - associated_at
        return result


def serve_engine():
    import pickle
    import traceback
    from multiprocessing.shared_memory import SharedMemory

    # Keep model diagnostics out of the private binary pipe.
    stdout = sys.stdout.fileno()
    with os.fdopen(os.dup(stdout), 'wb') as replies:
        os.dup2(sys.stderr.fileno(), stdout)

        def send(ok, value):
            pickle.dump((ok, value), replies, protocol=5)
            replies.flush()

        shared = None
        try:
            torch.set_num_threads(max(1, int(os.environ.get('MTMC_CPU_THREADS', '2'))))
            engine = load_engine(sys.argv[1], int(sys.argv[2]))
            send(True, engine.min_observations)
            while True:
                try:
                    message = pickle.load(sys.stdin.buffer)
                except EOFError:
                    break
                if isinstance(message, tuple) and len(message) == 2 and isinstance(message[0], str):
                    name, descriptors = message
                    if shared is None or shared.name != name:
                        if shared is not None:
                            shared.close()
                        shared = SharedMemory(name=name)
                    frames = [None if descriptor is None else np.ndarray(
                        descriptor[1], dtype=np.uint8, buffer=shared.buf, offset=descriptor[0])
                        for descriptor in descriptors]
                else:
                    frames = message
                try:
                    tracks = engine.update(frames)
                finally:
                    del frames
                send(True, (tracks, getattr(engine, 'observation_gids', None), getattr(engine, 'diagnostics', None)))
        except BrokenPipeError:
            return
        except ModuleNotFoundError as exc:
            traceback.print_exc()
            send(False, f'追踪环境缺少 {exc.name}。请查看 README 中的模型依赖说明。')
        except Exception as exc:
            traceback.print_exc()
            send(False, f'{type(exc).__name__}: {exc}')
        finally:
            if shared is not None:
                shared.close()


if __name__ == '__main__':
    serve_engine()
