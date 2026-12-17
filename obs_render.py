"""obs_render.py — 离屏渲染：把当前场景画成 RGB 图像（不需要窗口，可在无显示的 Linux 上跑）

给模型训练用的观测图像走这条路：`arm_scene.build_scene` → `render3d.build_draw_ops`
→ PIL 画多边形。和 GUI 用的是同一套几何与光照，只是不经过 tkinter。

依赖：Pillow（有就用；没有则 `render_rgb` 返回 None，训练端退化为纯状态观测）。
"""

import math

try:
    from PIL import Image, ImageDraw
    _HAS_PIL = True
except Exception:                                  # pragma: no cover
    Image = ImageDraw = None
    _HAS_PIL = False

from arm_scene import build_scene
from render3d import Camera, build_draw_ops

BG = (18, 22, 30)


class OffscreenRenderer:
    """固定视角的离屏渲染器。

    视角只定一次（按初始场景取景），之后不再随臂运动重取景 —— 训练时图像里
    “机械臂在动、相机不动”才符合真实相机语义，也避免观测分布随位姿漂移。
    """

    def __init__(self, size=(320, 240), quality=0.7, labels=False, fov=38.0, zoom=1.0):
        self.w, self.h = int(size[0]), int(size[1])
        self.quality = quality
        self.labels = labels
        self.fov = fov
        self.zoom = zoom
        self.cam = Camera()
        self._fitted = False

    def fit(self, arm):
        """按当前场景定一次取景（构造后调用一次，或 reset 时调用）。"""
        S = build_scene(arm, dict(labels=False, eye=self.cam.eye(),
                                  quality=self.quality, fit=True))
        pts = S.fit_pts
        if self.zoom != 1.0 and pts:                 # zoom>1 收紧画面（物体更清楚）
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            cz = sum(p[2] for p in pts) / len(pts)
            k = 1.0 / self.zoom
            pts = [(cx + (p[0] - cx) * k, cy + (p[1] - cy) * k, cz + (p[2] - cz) * k)
                   for p in pts]
        self.cam.fit_points(pts, self.w, self.h)
        self._fitted = True

    def frame(self, arm, target=None):
        """返回 PIL.Image（RGB）。"""
        if not _HAS_PIL:
            return None
        if not self._fitted:
            self.fit(arm)
        S = build_scene(arm, dict(target=target, labels=self.labels,
                                  eye=self.cam.eye(), quality=self.quality))
        img = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(img)
        for depth, kind, data, c1, c2 in build_draw_ops(S, self.cam, self.w, self.h):
            if kind == "poly":
                d.polygon(data, fill=c1, outline=c2)
            elif kind == "line":
                d.line(data, fill=c1, width=max(1, int(round(c2))))
            elif kind == "dot":
                x, y, r = data
                rr = max(1.5, r / self.cam.dist * 1400.0)
                d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=c1)
            elif kind == "text":
                if self.labels:
                    x, y = data
                    d.text((x, y), c1, fill=c2 or (200, 210, 225))
        return img


def to_array(img, copy=True):
    """PIL.Image(RGB) → numpy uint8 (H,W,3)；没有 numpy 就返回 (bytes, shape)。"""
    if img is None:
        return None
    try:
        import numpy as np
        a = np.frombuffer(img.tobytes(), dtype=np.uint8).reshape(img.size[1], img.size[0], 3)
        return a.copy() if copy else a
    except ImportError:
        return img.tobytes(), (img.size[1], img.size[0], 3)


def save_montage(frames, path, cols=4, gap=4, bg=(10, 12, 16)):
    """把若干帧拼成一张对比图（训练可视化 / 交付验收用）。"""
    frames = [f for f in frames if f is not None]
    if not frames:
        return None
    w, h = frames[0].size
    rows = int(math.ceil(len(frames) / cols))
    out = Image.new("RGB", (cols * w + (cols + 1) * gap, rows * h + (rows + 1) * gap), bg)
    for i, f in enumerate(frames):
        r, c = divmod(i, cols)
        out.paste(f, (gap + c * (w + gap), gap + r * (h + gap)))
    out.save(path)
    return path
