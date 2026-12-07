"""
hiker_sgg.py — inference wrapper around a trained HiKER-SGG (SGCls).

    sys.path.insert(0, HIKER)
    from hiker_sgg import HiKERSGG
    sgg = HiKERSGG(f"{HIKER}/release")
    out = sgg.predict(image01, boxes)          # one image
    outs = sgg.predict_batch(images01, boxes)  # list of images
  
Inputs
    image01 : float tensor [3, H, W] in [0, 1]
    boxes   : array [n, 4] of (x0, y0, x1, y1) in pixel coordinates of that image

SGCls setting: boxes are given, object classes and predicates are predicted.
Ground-truth object labels are not passed to the model.
"""
import os, sys, json, warnings
import numpy as np
import torch
import torch.nn.functional as F

HIKER = os.path.dirname(os.path.abspath(__file__))
if HIKER not in sys.path:
    sys.path.insert(0, HIKER)
warnings.filterwarnings("ignore", message="volatile was removed")

from config import ModelConfig, IM_SCALE                 
from dataloaders.visual_genome import load_info          
from lib.pytorch_misc import optimistic_restore    
from lib.my_model_24 import KERN     
import lib.my_ggnn_10 as _ggnn_module   

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _ConfMatShim:
    """confusion matrix for the one hard-coded np.load in my_ggnn_10.py.

    The model re-reads `conf_mat_updated.npy` from disk on every forward pass. Routing that
    read to an in-memory copy binds the matrix to this release and keeps a concurrent training
    run (which rewrites the file) from changing inference results.
    """
    def __init__(self, real_np, live_path, matrix):
        self._np, self._path, self._m, self.hits = real_np, os.path.abspath(live_path), matrix, 0

    def __getattr__(self, name):
        return getattr(self._np, name)

    def load(self, path, *args, **kwargs):
        if isinstance(path, str) and os.path.abspath(path) == self._path:
            self.hits += 1
            return self._m
        return self._np.load(path, *args, **kwargs)


def _live_conf_path():
    """The path patched into my_ggnn_10.py by notebook 01"""
    src = open(os.path.join(HIKER, "lib", "my_ggnn_10.py")).read()
    marker = "conf_mat_updated.npy'"
    end = src.index(marker) + len(marker) - 1
    start = src.rindex("'", 0, end)
    return src[start + 1:end]


class HiKERSGG:
    def __init__(self, release_dir, device="cuda", max_triplets=100, use_autocast=True):
        manifest = json.load(open(os.path.join(release_dir, "manifest.json")))
        ckpt = os.path.join(release_dir, "hiker_sgcls.tar")
        conf_mat = np.load(os.path.join(release_dir, "conf_mat.npy"))
        self.manifest, self.device = manifest, torch.device(device)
        self.max_triplets, self.use_autocast = max_triplets, use_autocast

        # confusion matrix bound to this release (see _ConfMatShim)
        self._shim = _ConfMatShim(np, _live_conf_path(), conf_mat)
        _ggnn_module.np = self._shim

        # same configuration as notebook 04 (SGCls test)
        conf = ModelConfig(f"-m sgcls -p 1000 -clip 5 -ckpt {ckpt} -test -adam -b 1 -ngpu 1 -lr 1e-5")
        conf.MODEL.CONF_MAT_FREQ_TRAIN = os.path.join(HIKER, "conf_mat_freq_train.npy")
        conf.MODEL.LRGA.USE_LRGA = False
        conf.MODEL.USE_ONTOLOGICAL_ADJUSTMENT = False
        conf.MODEL.NORMALIZE_EOA = False

        vg_dicts = manifest.get("vg_dicts") or os.path.join(os.path.dirname(HIKER), "data", "VG", "VG-SGG-dicts.json")
        self.ind_to_classes, self.ind_to_predicates = load_info(vg_dicts)

        g = lambda p: os.path.join(HIKER, p)
        self.model = KERN(classes=self.ind_to_classes, rel_classes=self.ind_to_predicates,
                          num_gpus=1, mode="sgcls", require_overlap_det=True,
                          use_resnet=conf.use_resnet, use_proposals=conf.use_proposals, pooling_dim=conf.pooling_dim,
                          ggnn_rel_time_step_num=3, ggnn_rel_hidden_dim=1024, ggnn_rel_output_dim=None,
                          graph_path=g("graphs/005/all_edges_with_sccluster2_pred_ent.pkl"),
                          emb_path=g("graphs/001/emb_mtx_with_sccluster2_pred_ent.pkl"),
                          rel_counts_path=g("graphs/001/pred_counts.pkl"),
                          use_knowledge=True, use_embedding=True, refine_obj_cls=True,
                          class_volume=1.0, with_clean_classifier=True, with_transfer=True, sa=True, config=conf)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
        optimistic_restore(self.model, sd, skip_clean=False)
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=self.device).view(3, 1, 1)
        # SquarePad fill colour used by HiKER's dataloader (dataloaders/image_transforms.py)
        self._pad = torch.tensor([int(0.485 * 256), int(0.456 * 256), int(0.406 * 256)],
                                 device=self.device, dtype=torch.float32).view(3, 1, 1) / 255.0

    # ------------------------------------------------------------------ preprocessing
    def prepare(self, image01, boxes):
        """Replicates HiKER's SquarePad -> Resize(IM_SCALE) -> Normalize on a [0,1] tensor."""
        img = image01.to(self.device, torch.float32)
        _, h, w = img.shape
        side = max(h, w)
        if h != w:   # pad bottom/right, as SquarePad does
            canvas = self._pad.expand(3, side, side).clone()
            canvas[:, :h, :w] = img
            img = canvas
        scale = IM_SCALE / side
        img = F.interpolate(img[None], size=(IM_SCALE, IM_SCALE), mode="bilinear", align_corners=False)[0]
        img = (img - self._mean) / self._std
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4) * scale
        return img, boxes, scale

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def _forward(self, x592, boxes592, labels=None):
        n = len(boxes592)
        gt_boxes = torch.as_tensor(boxes592, dtype=torch.float32, device=self.device)
        cls = np.zeros(n, dtype=np.int64) if labels is None else np.asarray(labels, dtype=np.int64)
        gt_classes = torch.as_tensor(np.column_stack([np.zeros(n, np.int64), cls]), device=self.device)
        im_sizes = np.array([[IM_SCALE, IM_SCALE, 1.0]], dtype=np.float32)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_autocast):
            boxes_o, objs, obj_scores, rels, pred_scores = self.model(
                x592[None], im_sizes, 0, gt_boxes, gt_classes, None, None, None)
        return boxes_o, objs, obj_scores, rels, pred_scores

    def predict(self, image01, boxes):
        """Scene graph for one image. Returns a JSON-serializable dict (boxes in input pixel coords)."""
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if len(boxes) < 2:                           # no pair -> no relation to predict
            return {"boxes": boxes.tolist(), "labels": [], "obj_scores": [], "triplets": []}
        x, b592, scale = self.prepare(image01, boxes)
        _, objs, obj_scores, rels, pred_scores = self._forward(x, b592)
        pred_scores = pred_scores.astype(np.float32)
        p_idx = pred_scores[:, 1:].argmax(1) + 1                                  # graph-constrained
        trip_score = obj_scores[rels[:, 0]] * obj_scores[rels[:, 1]] * pred_scores[np.arange(len(rels)), p_idx]
        order = np.argsort(-trip_score, kind="stable")[: self.max_triplets]
        C, P = self.ind_to_classes, self.ind_to_predicates
        return {
            "boxes": boxes.tolist(),
            "labels": [C[int(c)] for c in objs],
            "obj_scores": [float(s) for s in obj_scores],
            "triplets": [[int(rels[j, 0]), P[int(p_idx[j])], int(rels[j, 1]), float(trip_score[j])] for j in order],
        }

    def predict_batch(self, images01, boxes_list):
        return [self.predict(im, b) for im, b in zip(images01, boxes_list)]

    # ------------------------------------------------------------------ checks
    def check_label_independence(self, image01, boxes, n_trials=2, seed=0):
        """Asserts that SGCls outputs do not depend on the label column (no GT-label leakage)."""
        x, b592, _ = self.prepare(image01, boxes)
        ref = self._forward(x, b592)
        rng = np.random.default_rng(seed)
        for _ in range(n_trials):
            fake = rng.integers(1, len(self.ind_to_classes), size=len(b592))
            out = self._forward(x, b592, labels=fake)
            assert np.array_equal(ref[1], out[1]), "object predictions changed with labels"
            assert np.array_equal(ref[3], out[3]), "relation ranking changed with labels"
            assert np.allclose(ref[4], out[4], atol=1e-3), "predicate scores changed with labels"  # fp16 autocast
        return True

    @property
    def conf_mat_reads(self):
        """How many times the model read the release confusion matrix (should grow with each predict)."""
        return self._shim.hits
