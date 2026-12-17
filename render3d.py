"""
render3d.py — 轻量软件 3D 渲染器（正交/透视 + 画家算法 + 平面着色）
==================================================================
不自带任何 3D 库：自己算相机、投影、背面剔除、深度排序。
因此不存在 matplotlib mplot3d 那种「同一个 collection 内 z-order 失效」导致的假穿模。

坐标：X 右、Y 内、Z 上，单位 m。
"""
from __future__ import annotations

import math

# ------------------------------------------------------------------ 向量
def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def mul(a, k): return (a[0] * k, a[1] * k, a[2] * k)
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])
def norm(a):
    l = math.sqrt(dot(a, a)) or 1e-12
    return (a[0] / l, a[1] / l, a[2] / l)
def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t)


def hex2rgb(h):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


_SHADE_CACHE = {}


def shade(color, k, light=(0.35, 0.45, 0.82)):
    """颜色明暗。k 量化到 1/40 档后缓存：一帧上千个面片只解析几次 hex。"""
    key = (color, int(k * 40.0 + 0.5))
    v = _SHADE_CACHE.get(key)
    if v is not None:
        return v
    r, g, b = hex2rgb(color)
    kk = key[1] / 40.0
    r = max(0, min(255, int(r * kk)))
    g = max(0, min(255, int(g * kk)))
    b = max(0, min(255, int(b * kk)))
    v = "#%02x%02x%02x" % (r, g, b)
    _SHADE_CACHE[key] = v
    return v


# ------------------------------------------------------------------ 相机
class Camera:
    def __init__(self):
        self.az = math.radians(-52.0)
        self.el = math.radians(24.0)
        self.dist = 0.235
        self.target = (0.052, 0.0, 0.062)
        self.fov = math.radians(38.0)
        self._cb = None
        self._ckey = None

    def eye(self):
        ce = math.cos(self.el)
        return (self.target[0] + self.dist * ce * math.cos(self.az),
                self.target[1] + self.dist * ce * math.sin(self.az),
                self.target[2] + self.dist * math.sin(self.el))

    def basis(self):
        e = self.eye()
        f = norm(sub(self.target, e))
        wup = (0.0, 0.0, 1.0)
        if abs(dot(f, wup)) > 0.999:
            wup = (0.0, 1.0, 0.0)
        r = norm(cross(f, wup))
        u = cross(r, f)
        return e, f, r, u

    def fit_points(self, pts, w=1000, h=700, fill=0.84):
        """先居中、再二分距离，重复几轮，保证点集落在画面内。"""
        if not pts or w < 40 or h < 40:
            return
        self.target = (sum(p[0] for p in pts) / len(pts),
                       sum(p[1] for p in pts) / len(pts),
                       sum(p[2] for p in pts) / len(pts))
        self.dist = 0.35

        def bbox():
            xs, ys = [], []
            for p in pts:
                q = self.project(p, w, h)
                if q is None:
                    return None
                xs.append(q[0]); ys.append(q[1])
            return min(xs), min(ys), max(xs), max(ys)

        for _ in range(3):
            bb = bbox()
            if bb:
                ox = (bb[0] + bb[2]) * 0.5 - w * 0.5
                oy = (bb[1] + bb[3]) * 0.5 - h * 0.5
                e, f, r, u = self.basis()
                focal = 0.5 * h / math.tan(self.fov * 0.5)
                k = self.dist / focal
                self.target = (self.target[0] + r[0] * ox * k - u[0] * oy * k,
                               self.target[1] + r[1] * ox * k - u[1] * oy * k,
                               self.target[2] + r[2] * ox * k - u[2] * oy * k)
            lo, hi = 0.10, 1.8
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                self.dist = mid
                bb = bbox()
                ok = bb and (bb[2] - bb[0]) < w * fill and (bb[3] - bb[1]) < h * fill
                if ok:
                    hi = mid
                else:
                    lo = mid
            self.dist = hi

    def prepare(self, w=1000, h=700):
        """每帧算一次视觉基（眼点/前向/右/上/焦距）。原来 project() 每个顶点都重算
        一次 basis()（4 次三角函数 + 3 次归一化），一帧 3000 顶点就是 2 万次，是渲染的主要开销。
        参数没变就直接复用，所以轨道/缩放也不会画出错帧。"""
        key = (self.az, self.el, self.dist, self.target, self.fov, w, h)
        if getattr(self, "_ckey", None) == key:
            return self._cb
        e = self.eye()
        f = norm(sub(self.target, e))
        wup = (0.0, 0.0, 1.0)
        if abs(dot(f, wup)) > 0.999:
            wup = (0.0, 1.0, 0.0)
        r = norm(cross(f, wup))
        u = cross(r, f)
        self._cb = (e, f, r, u, 0.5 * h / math.tan(self.fov * 0.5), w * 0.5, h * 0.5)
        self._ckey = key
        return self._cb

    def project(self, p, w, h):
        e, f, r, u, focal, hw, hh = self.prepare(w, h)
        vx, vy, vz = p[0] - e[0], p[1] - e[1], p[2] - e[2]
        z = vx * f[0] + vy * f[1] + vz * f[2]
        if z < 0.02:
            return None
        return (hw + (vx * r[0] + vy * r[1] + vz * r[2]) / z * focal,
                hh - (vx * u[0] + vy * u[1] + vz * u[2]) / z * focal,
                z)


# ------------------------------------------------------------------ 场景
class Scene:
    def __init__(self):
        self.faces = []     # (pts3d, fill, edge, cull_normal or None, alpha, layer)
        self.lines = []     # (p0, p1, color, width, layer)
        self.dots  = []     # (p, color, r, layer)
        self.labels = []    # (p, text, color, layer)
        self.layer = 0      # 0=桌面/料台等背景实体，1=机械臂与目标物体
        self.quality = 1.0  # 网格精度系数：1.0 精细 / 0.7 标准 / 0.55 流畅

    # ---- 基本体 ----
    def quad(self, a, b, c, d, color, edge=None, normal=None, alpha=1.0, sub=True):
        # 大面片递归细分：画家算法对超大面片的深度误差最敏感
        if sub:
            e1 = math.dist(a, b)
            e2 = math.dist(b, c)
            m = max(e1, e2)
            if m > 0.042:
                n = 3
            elif m > 0.012:
                n = 2
            else:
                n = 1
            if n > 1:
                def L(p, q, t):
                    return (p[0] + (q[0] - p[0]) * t,
                            p[1] + (q[1] - p[1]) * t,
                            p[2] + (q[2] - p[2]) * t)
                g = [[None] * (n + 1) for _ in range(n + 1)]
                for j in range(n + 1):
                    t = j / n
                    p0 = L(a, b, t)
                    p1 = L(d, c, t)
                    for i in range(n + 1):
                        g[j][i] = L(p0, p1, i / n)
                for j in range(n):
                    for i in range(n):
                        self.quad(g[j][i], g[j][i + 1], g[j + 1][i + 1], g[j + 1][i],
                                  color, edge if (i == 0 or j == 0) else None,
                                  normal, alpha, sub=False)
                return
        self.faces.append(([a, b, c, d], color, edge, normal, alpha, self.layer))

    def box(self, A, B, w, t, color, edge=None, axis=None):
        """从 A 到 B 的长方体：w=侧向宽(出平面)，t=厚度(平面内)。"""
        d = norm(sub(B, A))
        side = axis if axis else cross(d, (0, 0, 1))
        if math.sqrt(dot(side, side)) < 1e-9:
            side = (1.0, 0.0, 0.0)
        side = norm(side)
        n = norm(cross(side, d))
        hs, hn = w * 0.5, t * 0.5
        c = []
        for p in (A, B):
            for ss, nn in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                c.append(add(add(p, mul(side, ss * hs)), mul(n, nn * hn)))
        # 8 顶点：0-3 A 端，4-7 B 端
        f = self.quad
        nh = mul(n, -1)
        f(c[0], c[1], c[2], c[3], color, edge, nh)
        nh = mul(n, 1)
        f(c[4], c[5], c[6], c[7], color, edge, nh)
        f(c[0], c[4], c[7], c[3], color, edge, mul(side, -1))
        f(c[1], c[5], c[6], c[2], color, edge, mul(side, 1))
        f(c[0], c[1], c[5], c[4], color, edge, mul(d, -1))
        f(c[3], c[2], c[6], c[7], color, edge, d)

    def obox(self, center, half, color, edge=None):
        """轴对齐长方体（目标物体用）。"""
        hx, hy, hz = half
        cx, cy, cz = center
        c = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    c.append((cx + sx * hx, cy + sy * hy, cz + sz * hz))
        # 顶点索引： sx*sy*sz
        def V(sx, sy, sz):
            return (cx + sx * hx, cy + sy * hy, cz + sz * hz)
        f = self.quad
        f(V(-1, -1, -1), V(1, -1, -1), V(1, 1, -1), V(-1, 1, -1), color, edge, (0, 0, -1))
        f(V(-1, -1, 1), V(1, -1, 1), V(1, 1, 1), V(-1, 1, 1), color, edge, (0, 0, 1))
        f(V(-1, -1, -1), V(1, -1, -1), V(1, -1, 1), V(-1, -1, 1), color, edge, (0, -1, 0))
        f(V(-1, 1, -1), V(1, 1, -1), V(1, 1, 1), V(-1, 1, 1), color, edge, (0, 1, 0))
        f(V(-1, -1, -1), V(-1, 1, -1), V(-1, 1, 1), V(-1, -1, 1), color, edge, (-1, 0, 0))
        f(V(1, -1, -1), V(1, 1, -1), V(1, 1, 1), V(1, -1, 1), color, edge, (1, 0, 0))

    def sphere(self, center, r, color, nu=10, nv=6, edge=None):
        q = self.quality
        if q < 0.999:
            nu = max(6, int(round(nu * q)))
            nv = max(4, int(round(nv * q)))
        cx, cy, cz = center
        def P(i, j):
            th = math.pi * j / nv
            ph = 2 * math.pi * i / nu
            return (cx + r * math.sin(th) * math.cos(ph),
                    cy + r * math.sin(th) * math.sin(ph),
                    cz + r * math.cos(th))
        for j in range(nv):
            for i in range(nu):
                a, b = P(i, j), P(i + 1, j)
                c, d = P(i + 1, j + 1), P(i, j + 1)
                m = [(a[k] + b[k] + c[k] + d[k]) * 0.25 for k in range(3)]
                n = [(m[0] - cx) / r, (m[1] - cy) / r, (m[2] - cz) / r]
                # 朝内则翻转顶点顺序
                self.quad(a, b, c, d, color, edge, tuple(n), 1.0)

    def cylinder(self, p0, p1, r, color, n=10, edge=None, caps=True):
        if self.quality < 0.999:
            n = max(6, int(round(n * self.quality)))
        d = norm(sub(p1, p0))
        a = (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0)
        u = norm(cross(d, a))
        v = cross(d, u)
        ring = []
        for p in (p0, p1):
            ring.append([add(p, add(mul(u, r * math.cos(2 * math.pi * i / n)),
                                   mul(v, r * math.sin(2 * math.pi * i / n))))
                         for i in range(n)])
        for i in range(n):
            j = (i + 1) % n
            m = norm(add(mul(u, math.cos(2 * math.pi * (i + .5) / n)),
                         mul(v, math.sin(2 * math.pi * (i + .5) / n))))
            self.quad(ring[0][i], ring[0][j], ring[1][j], ring[1][i], color, edge, m)
        if caps:
            self.faces.append((ring[0][::-1], color, edge, mul(d, -1), 1.0, self.layer))
            self.faces.append((ring[1], color, edge, d, 1.0, self.layer))

    def frustum(self, p0, p1, r0, r1, color, n=14, edge=None, caps=True):
        """圆台：自带上下底，单一实体，不会和自己打架。"""
        if self.quality < 0.999:
            n = max(7, int(round(n * self.quality)))
        d = norm(sub(p1, p0))
        a = (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0)
        u = norm(cross(d, a))
        v = cross(d, u)
        def ring(p, r):
            return [add(p, add(mul(u, r * math.cos(2 * math.pi * i / n)),
                               mul(v, r * math.sin(2 * math.pi * i / n))))
                    for i in range(n)]
        A, B = ring(p0, r0), ring(p1, r1)
        for i in range(n):
            j = (i + 1) % n
            m = norm(add(mul(u, math.cos(2 * math.pi * (i + .5) / n)),
                         mul(v, math.sin(2 * math.pi * (i + .5) / n))))
            self.quad(A[i], A[j], B[j], B[i], color, edge, m)
        if caps:
            self.faces.append((A[::-1], color, edge, mul(d, -1), 1.0, self.layer))
            self.faces.append((B, color, edge, d, 1.0, self.layer))

    def helix(self, p0, p1, r, turns, color, width=2, n=None, phase=0.0, eye=None):
        d = norm(sub(p1, p0))
        a = (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0)
        u = norm(cross(d, a))
        v = cross(d, u)
        L = math.sqrt(dot(sub(p1, p0), sub(p1, p0)))
        n = n or max(24, int(turns * 16))
        pts = []
        for i in range(n + 1):
            t = i / n
            ang = phase + 2 * math.pi * turns * t
            pts.append(add(lerp(p0, p1, t),
                           add(mul(u, r * math.cos(ang)), mul(v, r * math.sin(ang)))))
        for i in range(n):
            if eye is not None:
                mid = lerp(pts[i], pts[i + 1], 0.5)
                axp = lerp(p0, p1, (i + 0.5) / n)
                v = sub(mid, axp)
                if dot(v, sub(eye, mid)) < 0:      # 线圈背侧，被自身挡住
                    continue
            self.lines.append((pts[i], pts[i + 1], color, width, self.layer))
        # 两端引出线
        self.lines.append((p0, add(p0, mul(u, r)), color, 1, self.layer))
        self.lines.append((p1, add(p1, mul(u, r)), color, 1, self.layer))

    def marker(self, p, color="#ff5a5a", r=0.0025):
        self.dots.append((p, color, r, self.layer))

    def label(self, p, text, color="#cfd6e4"):
        self.labels.append((p, text, color, self.layer))


# ------------------------------------------------------------------ 绘制指令
def build_draw_ops(scene, cam, w, h):
    """返回按深度排序的绘制指令列表。"""
    ops = []
    e0, f0, r0, u0, focal, hw, hh = cam.prepare(w, h)
    eye = e0
    light = norm((-0.42, -0.55, 0.72))
    lx, ly, lz = light
    app = ops.append

    # 把视觉基摊成闭包局部变量：每顶点省掉 7 次属性读取 + 元组比较
    def proj_(p, _e=e0, _f=f0, _r=r0, _u=u0, _fo=focal, _hw=hw, _hh=hh):
        vx = p[0] - _e[0]
        vy = p[1] - _e[1]
        vz = p[2] - _e[2]
        z = vx * _f[0] + vy * _f[1] + vz * _f[2]
        if z < 0.02:
            return None
        return (_hw + (vx * _r[0] + vy * _r[1] + vz * _r[2]) / z * _fo,
                _hh - (vx * _u[0] + vy * _u[1] + vz * _u[2]) / z * _fo,
                z)

    for pts, color, edge, nrm, alpha, layer in scene.faces:
        proj = []
        zs = []
        ok = True
        for p in pts:                       # 每个顶点只投一次（原来投影两遍取 z）
            q = proj_(p)
            if q is None:
                ok = False
                break
            proj.append((q[0], q[1]))
            zs.append(q[2])
        if not ok:
            continue
        if nrm is not None:                 # 背面剔除
            n = len(pts)
            cx = cy = cz = 0.0
            for p in pts:
                cx += p[0]
                cy += p[1]
                cz += p[2]
            cx /= n; cy /= n; cz /= n
            if nrm[0] * (eye[0] - cx) + nrm[1] * (eye[1] - cy) + nrm[2] * (eye[2] - cz) <= 0:
                continue
        else:
            n = (0.0, 0.0, 1.0)
        if len(zs) > 1:
            depth = max(zs) * 0.55 + (sum(zs) / len(zs)) * 0.45
        else:
            depth = zs[0]
        d = nrm if nrm else (0.0, 0.0, 1.0)
        k = 0.66 + 0.52 * max(0.0, d[0] * lx + d[1] * ly + d[2] * lz)
        app(((layer, depth), "poly", proj, shade(color, k), edge))

    for p0, p1, color, width, layer in scene.lines:
        a = proj_(p0)
        b = proj_(p1)
        if a is None or b is None:
            continue
        app(((layer, (a[2] + b[2]) * 0.5), "line",
             (a[0], a[1], b[0], b[1]), color, width))

    for p, color, r, layer in scene.dots:
        q = proj_(p)
        if q is None:
            continue
        app(((layer, q[2] - 0.002), "dot", (q[0], q[1], r), color, 0))

    for p, text, color, layer in scene.labels:
        q = proj_(p)
        if q is None:
            continue
        app(((layer, q[2] - 0.003), "text", (q[0], q[1]), text, color))

    ops.sort(key=lambda o: (o[0][0], -o[0][1]))
    return ops


def add_pt(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
