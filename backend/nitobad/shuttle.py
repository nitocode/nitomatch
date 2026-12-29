"""Shuttlecock tracking with TrackNetV3.

Model architecture adapted from TrackNetV3 (Chen et al., "TrackNetV3: Enhancing
ShuttleCock Tracking with Augmentations and Trajectory Rectification", 2023),
https://github.com/qaz812345/TrackNetV3 - MIT License, Copyright (c) 2024 qaz812345.
The pretrained checkpoints are distributed under the same license.

Pipeline:
  1. median background image of the video (TrackNet "concat" mode),
  2. TrackNet on sliding windows of 8 frames at 512x288, weighted temporal
     ensemble of the 8 overlapping heatmaps of each frame,
  3. InpaintNet fills the frames where the shuttle was missed in mid-flight.
"""

from __future__ import annotations

import subprocess
import threading
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from .cancel import checkpoint
from .config import MODELS_DIR
from .device import current as current_device
from .video import ffmpeg_bin, probe

NET_W, NET_H = 512, 288
TRACKNET_FILE = MODELS_DIR / "tracknetv3" / "TrackNet_best.pt"
INPAINT_FILE = MODELS_DIR / "tracknetv3" / "InpaintNet_best.pt"
CHECKPOINT_URL = "https://drive.google.com/file/d/1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA/view"
# A pixel of the heatmap above this is the object. 0.5 is TrackNetV3's value, tuned on the
# shuttle; weights trained for another ball can give weaker peaks on a sure detection (a
# volleyball fine-tune on broadcast footage peaks around 0.3), so a tracker can be given its own.
HEATMAP_THRESHOLD = 0.5


# ------------------------------------------------------------------ networks
class _Conv2DBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding="same", bias=False)
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class _Double2DConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv_1 = _Conv2DBlock(in_dim, out_dim)
        self.conv_2 = _Conv2DBlock(out_dim, out_dim)

    def forward(self, x):
        return self.conv_2(self.conv_1(x))


class _Triple2DConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv_1 = _Conv2DBlock(in_dim, out_dim)
        self.conv_2 = _Conv2DBlock(out_dim, out_dim)
        self.conv_3 = _Conv2DBlock(out_dim, out_dim)

    def forward(self, x):
        return self.conv_3(self.conv_2(self.conv_1(x)))


class TrackNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.down_block_1 = _Double2DConv(in_dim, 64)
        self.down_block_2 = _Double2DConv(64, 128)
        self.down_block_3 = _Triple2DConv(128, 256)
        self.bottleneck = _Triple2DConv(256, 512)
        self.up_block_1 = _Triple2DConv(768, 256)
        self.up_block_2 = _Double2DConv(384, 128)
        self.up_block_3 = _Double2DConv(192, 64)
        self.predictor = nn.Conv2d(64, out_dim, (1, 1))
        self.sigmoid = nn.Sigmoid()
        self.pool = nn.MaxPool2d((2, 2), stride=(2, 2))
        self.up = nn.Upsample(scale_factor=2)

    def forward(self, x):
        x1 = self.down_block_1(x)
        x2 = self.down_block_2(self.pool(x1))
        x3 = self.down_block_3(self.pool(x2))
        x = self.bottleneck(self.pool(x3))
        x = self.up_block_1(torch.cat([self.up(x), x3], dim=1))
        x = self.up_block_2(torch.cat([self.up(x), x2], dim=1))
        x = self.up_block_3(torch.cat([self.up(x), x1], dim=1))
        return self.sigmoid(self.predictor(x))


class _Conv1DBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size=3, padding="same", bias=True)
        self.relu = nn.LeakyReLU()

    def forward(self, x):
        return self.relu(self.conv(x))


class _Double1DConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv_1 = _Conv1DBlock(in_dim, out_dim)
        self.conv_2 = _Conv1DBlock(out_dim, out_dim)

    def forward(self, x):
        return self.conv_2(self.conv_1(x))


class InpaintNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_1 = _Conv1DBlock(3, 32)
        self.down_2 = _Conv1DBlock(32, 64)
        self.down_3 = _Conv1DBlock(64, 128)
        self.buttleneck = _Double1DConv(128, 256)  # (sic) name kept to match the checkpoint
        self.up_1 = _Conv1DBlock(384, 128)
        self.up_2 = _Conv1DBlock(192, 64)
        self.up_3 = _Conv1DBlock(96, 32)
        self.predictor = nn.Conv1d(32, 2, 3, padding="same")
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, m):
        x = torch.cat([x, m], dim=2).permute(0, 2, 1)
        x1 = self.down_1(x)
        x2 = self.down_2(x1)
        x3 = self.down_3(x2)
        x = self.buttleneck(x3)
        x = self.up_1(torch.cat([x, x3], dim=1))
        x = self.up_2(torch.cat([x, x2], dim=1))
        x = self.up_3(torch.cat([x, x1], dim=1))
        return self.sigmoid(self.predictor(x)).permute(0, 2, 1)


# ------------------------------------------------------------------- helpers
def _ensemble_weight(seq_len: int) -> np.ndarray:
    w = np.ones(seq_len, dtype=np.float32)
    for i in range(int(np.ceil(seq_len / 2))):
        w[i] = i + 1
        w[seq_len - i - 1] = i + 1
    return w / w.sum()


def _low_res_frames(video: Path, step: int = 1):
    """Decode + scale to 512x288 RGB with ffmpeg (much faster than full-res decoding).
    Close the generator when leaving its loop early: ffmpeg is stopped at once."""
    vf = f"scale={NET_W}:{NET_H}:flags=bicubic"
    if step > 1:
        vf = f"select='not(mod(n\\,{step}))',{vf}"
    cmd = [
        ffmpeg_bin(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = NET_W * NET_H * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(bytearray(buf), np.uint8).reshape(NET_H, NET_W, 3)
    finally:
        proc.kill()  # still decoding when the caller stopped reading (cancelled); else already gone
        proc.stdout.close()
        proc.wait()


def _heatmap_center(hm: np.ndarray, threshold: float = HEATMAP_THRESHOLD) -> tuple[float, float] | None:
    """Centre of the largest blob above `threshold` (TrackNetV3's rule)."""
    mask = (hm > threshold).astype(np.uint8)
    if not mask.any():
        return None
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, w, h = max((cv2.boundingRect(c) for c in cnts), key=lambda r: r[2] * r[3])
    return x + w / 2, y + h / 2


def _inpaint_mask(y: np.ndarray, vis: np.ndarray, th: float, max_gap: int) -> np.ndarray:
    """Frames to inpaint: short gaps between two visible points (shuttle hidden mid-flight)."""
    n = len(vis)
    mask = np.zeros(n, np.float32)
    i = 0
    while i < n:
        if vis[i]:
            i += 1
            continue
        j = i
        while j < n and not vis[j]:
            j += 1
        if 0 < i and j < n and j - i <= max_gap and y[i - 1] > th and y[j] > th:
            mask[i:j] = 1
        i = j
    return mask


# ------------------------------------------------------------------- tracker
class ShuttleTracker:
    _instance: "ShuttleTracker | None" = None
    _lock = threading.Lock()

    def __init__(
        self,
        tracknet_file: Path = TRACKNET_FILE,
        inpaint_file: Path = INPAINT_FILE,
        threshold: float = HEATMAP_THRESHOLD,
    ) -> None:
        """The defaults are the shuttle's TrackNetV3 checkpoints; another object (a ball)
        brings its own TrackNet weights, trained in the same "concat" mode, and the
        heatmap threshold they were checked with."""
        missing = [f for f in (tracknet_file, inpaint_file) if not Path(f).exists()]
        if missing:
            raise FileNotFoundError(
                "TrackNetV3 checkpoints missing: "
                + ", ".join(Path(f).name for f in missing)
                + f" (shuttle checkpoints: put TrackNet_best.pt and InpaintNet_best.pt in "
                f"{TRACKNET_FILE.parent}, download: {CHECKPOINT_URL})"
            )
        self.threshold = threshold
        # NVIDIA, AMD (ROCm), Intel, Apple or the CPU: see device.py. The speed-ups below
        # (channels-last memory, mixed precision) are only turned on for CUDA, where they
        # are proven.
        self.device = current_device().torch
        ck = torch.load(tracknet_file, map_location="cpu", weights_only=True)
        self.seq_len = int(ck["param_dict"]["seq_len"])
        assert ck["param_dict"]["bg_mode"] == "concat"
        self.tracknet = TrackNet((self.seq_len + 1) * 3, self.seq_len)
        self.tracknet.load_state_dict(ck["model"])
        self.tracknet.to(self.device).eval()
        if self.device.type == "cuda":
            self.tracknet.to(memory_format=torch.channels_last)
        ck = torch.load(inpaint_file, map_location="cpu", weights_only=True)
        self.inpaint_len = int(ck["param_dict"]["seq_len"])
        self.inpaintnet = InpaintNet()
        self.inpaintnet.load_state_dict(ck["model"])
        self.inpaintnet.to(self.device).eval()
        self.lock = threading.Lock()

    @classmethod
    def shared(cls) -> "ShuttleTracker":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @staticmethod
    def available(tracknet_file: Path = TRACKNET_FILE, inpaint_file: Path = INPAINT_FILE) -> bool:
        return Path(tracknet_file).exists() and Path(inpaint_file).exists()

    # -------------------------------------------------------------- run
    def track(
        self, video: Path, progress=lambda f: None, batch: int = 16, stride: int = 4, inpaint_s: float = 0.6
    ) -> np.ndarray:
        """Return (n_frames, 3): x, y in original pixels, visibility (0/1).

        `stride` is the positive step between windows, capped at the checkpoint's
        window length so every frame is covered. With the shuttle's 8-frame windows,
        1 is the paper's full temporal ensemble (8 predictions per frame) and 4
        keeps 2 predictions per frame for a quarter of the cost. `inpaint_s`: the
        longest gap InpaintNet fills, in seconds.
        """
        if stride < 1:
            raise ValueError("stride must be positive")
        stride = min(stride, self.seq_len)
        meta = probe(video)
        W, H, n_total = meta["width"], meta["height"], max(1, meta["n_frames"])
        t0 = time.time()
        step = max(1, n_total // 300)
        samples = []
        with closing(_low_res_frames(video, step)) as frames:
            for frame in frames:
                checkpoint()
                samples.append(frame)
        samples = np.stack(samples)
        median = np.median(samples, axis=0).astype(np.float32) / 255.0  # (H, W, 3)
        del samples
        median_t = torch.from_numpy(median.transpose(2, 0, 1)).to(self.device)

        L = self.seq_len
        weight = torch.from_numpy(_ensemble_weight(L)).to(self.device)
        acc: dict[int, torch.Tensor] = {}
        wsum: dict[int, float] = {}
        centers: list[tuple[float, float] | None] = []
        window: list[torch.Tensor] = []
        starts: list[int] = []
        pending: list[torch.Tensor] = []
        n_read = 0
        starts_done = [-1]

        def flush(final: bool = False) -> None:
            nonlocal pending, starts
            if pending:
                x = torch.stack(pending)
                if self.device.type == "cuda":
                    x = x.contiguous(memory_format=torch.channels_last)
                with self.lock, torch.no_grad(), torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                    y = self.tracknet(x).float()  # (B, L, H, W)
                starts_done[0] = starts[-1]
                for b, s in enumerate(starts):
                    for k in range(L):
                        f = s + k
                        acc[f] = acc.get(f, 0) + y[b, k] * weight[k]
                        wsum[f] = wsum.get(f, 0.0) + float(weight[k])
                pending, starts = [], []
            # frames that can no longer receive contributions are final
            done_upto = (starts_done[0] + 1) if not final else n_read
            while len(centers) < done_upto and len(centers) in acc:
                f = len(centers)
                hm = (acc.pop(f) / wsum.pop(f)).cpu().numpy()
                c = _heatmap_center(hm, self.threshold)
                centers.append(None if c is None else (c[0] * W / NET_W, c[1] * H / NET_H))

        with closing(_low_res_frames(video)) as frames:
            for frame in frames:
                checkpoint()
                t = torch.from_numpy(frame).to(self.device).permute(2, 0, 1).float() / 255.0
                window.append(t)
                n_read += 1
                if len(window) > L:
                    window.pop(0)
                if len(window) == L and ((n_read - L) % stride == 0):
                    pending.append(torch.cat([median_t] + window, dim=0))
                    starts.append(n_read - L)
                    if len(pending) == batch:
                        flush()
                        progress(min(0.95, n_read / n_total))
        if n_read >= L and (n_read - L) % stride != 0:  # make sure the last frames are covered
            pending.append(torch.cat([median_t] + window, dim=0))
            starts.append(n_read - L)
        if 0 < n_read < L:  # very short clip: pad with the last frame
            while len(window) < L:
                window.append(window[-1])
            pending.append(torch.cat([median_t] + window, dim=0))
            starts.append(0)
        flush(final=True)
        n = n_read
        centers = centers[:n] + [None] * (n - len(centers))

        xy = np.zeros((n, 2), np.float32)
        vis = np.zeros(n, np.float32)
        for i, c in enumerate(centers):
            if c is not None:
                xy[i], vis[i] = c, 1
        checkpoint()
        xy = self._inpaint(xy, vis, W, H, max_gap=max(3, int(inpaint_s * meta["fps"])))
        vis_out = ((xy[:, 0] > 0) | (xy[:, 1] > 0)).astype(np.float32)
        progress(1.0)
        print(
            f"[nitobad] shuttle: {n} frames in {time.time() - t0:.1f}s, "
            f"visible {vis.mean() * 100:.1f}% -> {vis_out.mean() * 100:.1f}% after inpainting"
        )
        return np.concatenate([xy, vis_out[:, None]], axis=1)

    def _inpaint(self, xy: np.ndarray, vis: np.ndarray, W: int, H: int, max_gap: int) -> np.ndarray:
        n = len(xy)
        L = self.inpaint_len
        mask = _inpaint_mask(xy[:, 1], vis > 0, th=H * 0.05, max_gap=max_gap)
        if mask.sum() == 0 or n < 2:
            return xy
        coor = xy / np.array([W, H], np.float32)
        pad = max(0, L - n)
        coor_p = np.concatenate([coor, np.repeat(coor[-1:], pad, 0)]) if pad else coor
        mask_p = np.concatenate([mask, np.repeat(mask[-1:], pad, 0)]) if pad else mask
        m = len(coor_p)
        starts = list(range(0, m - L + 1))
        weight = _ensemble_weight(L)
        out = np.zeros((m, 2), np.float32)
        wsum = np.zeros(m, np.float32)
        for b0 in range(0, len(starts), 256):
            ss = starts[b0 : b0 + 256]
            c = torch.from_numpy(np.stack([coor_p[s : s + L] for s in ss])).to(self.device)
            mk = torch.from_numpy(np.stack([mask_p[s : s + L] for s in ss])[..., None]).to(self.device)
            with self.lock, torch.no_grad():
                pred = self.inpaintnet(c, mk)
                pred = (pred * mk + c * (1 - mk)).cpu().numpy()
            for j, s in enumerate(ss):
                out[s : s + L] += pred[j] * weight[:, None]
                wsum[s : s + L] += weight
        out = out / np.maximum(wsum, 1e-6)[:, None]
        out = out[:n]
        th = (1.0 / np.sqrt(NET_H**2 + NET_W**2)) * 50
        out[(out[:, 0] < th) & (out[:, 1] < th)] = 0
        res = xy.copy()
        sel = mask[:n] > 0
        res[sel] = out[sel] * np.array([W, H], np.float32)
        return res
