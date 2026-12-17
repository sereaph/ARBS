"""
arm_scene.py — 把 Arm 的物理状态装配成 3D 场景（网格 + 弹簧 + 接触标记）
"""
from __future__ import annotations

import math

from render3d import Scene, add, sub, mul, dot, cross, norm, lerp

C_SERVO  = "#6a7484"
C_SERVO2 = "#525a68"
C_HORN   = "#c8ceda"
C_BASE   = "#5d6676"
C_GRIP   = "#2b3038"
C_SPRING = "#7be0a8"
C_SPRING2= "#ffb45c"
C_TABLE  = "#222833"
C_GRID   = "#39404f"


def build_scene(arm, opts=None):
    opts = opts or {}
    S = Scene()
    S.quality = opts.get("quality", 1.0)
    eye = opts.get("eye")
    S.layer = 0
    P = arm.points()
    t1, a2, a3 = P["t1"], P["a2"], P["a3"]

    # ---------------- 桌面 ----------------
    R = 0.24
    S.faces.append(([(-R, -R, 0), (R, -R, 0), (R, R, 0), (-R, R, 0)],
                    C_TABLE, None, (0, 0, 1), 1.0, S.layer))
    for i in range(-4, 5):
        v = i * 0.05
        S.lines.append(((-R, v, 0), (R, v, 0), C_GRID, 1, S.layer))
        S.lines.append(((v, -R, 0), (v, R, 0), C_GRID, 1, S.layer))

    S.layer = 1
    # ---------------- 底座 ----------------
    hb = arm.h0 - 0.012
    rb = arm.base_r * 0.86
    S.cylinder((0, 0, 0), (0, 0, 0.0035), arm.base_r, "#3f4653", 20)
    S.cylinder((0, 0, 0.0035), (0, 0, hb), rb, C_BASE, 20)
    S.cylinder((0, 0, hb), (0, 0, hb + 0.003), rb * 1.04, "#7c8798", 20)
    S.cylinder((0, 0, hb + 0.003), (0, 0, arm.h0 - 0.003), 0.0072, C_SERVO2, 10)

    hx = norm((-math.sin(t1), math.cos(t1), 0.0))     # 俯仰轴（水平切向）

    def inplane(d):
        return norm(cross(hx, d))

    # ---------------- 连杆 ----------------
    def stick(A, B, color, w=None, t=None):
        w = arm.stick_w if w is None else w
        t = arm.stick_t if t is None else t
        S.box(A, B, w, t, color, edge="#10141a", axis=hx)
        d = norm(sub(B, A))
        n = inplane(d)
        S.lines.append((add(A, mul(n, arm.stick_t * 0.5 + 0.0002)),
                        add(B, mul(n, arm.stick_t * 0.5 + 0.0002)),
                        "#f0e2c6", 1, S.layer))

    # ---------------- 舵机（真实尺寸 22.5×11.5×22.5） ----------------
    def servo_block(p, d, L=0.0165, w_in=0.0078, w_hx=0.0092, side=1, horn_r=0.0050):
        """舵机本体贴在连杆侧向（沿 hx 偏置），输出轴穿过连杆。"""
        c = add(p, mul(hx, side * (w_hx * 0.5 + 0.0042)))
        A = add(c, mul(d, 0.0015))
        B = add(A, mul(d, L))
        S.box(A, B, w_hx, w_in, C_SERVO, edge="#0b0e13", axis=hx)
        # 上盖亮条
        S.box(add(A, mul(d, 0.003)), add(B, mul(d, -0.003)), w_hx * 0.72, 0.0011,
              "#59616d", edge=None, axis=hx)
        # 输出轴 / 舵盘
        S.cylinder(sub(p, mul(hx, 0.0062)), add(p, mul(hx, 0.0062)), horn_r, C_HORN, 12)
        S.cylinder(sub(p, mul(hx, 0.0078)), add(p, mul(hx, 0.0078)),
                   horn_r * 0.42, "#6b7480", 8)

    servo_block(P["S"], norm(sub(P["E"], P["S"])), L=0.0130, w_in=0.0062, w_hx=0.0072,
                side=1, horn_r=0.0052)
    servo_block(P["E"], norm(sub(P["T"], P["E"])), L=0.0105, w_in=0.0056, w_hx=0.0066,
                side=1, horn_r=0.0044)
    servo_block(P["W"], norm(sub(P["T"], P["W"])), L=0.0078, w_in=0.0048, w_hx=0.0058,
                side=1, horn_r=0.0032)

    # ---------------- 连杆本体 ----------------
    stick(P["S"], P["E"], arm.mat["color"])
    stick(P["E"], P["W"], arm.mat["color"])
    S.box(P["W"], P["T"], 0.0098, 0.0060, C_GRIP, edge="#0b0e13", axis=hx)

    # ---------------- 夹爪手指（真实夹指 + 工作面）----------------
    fw, ft, jl = arm.finger_w, arm.finger_t, arm.jaw_len
    d3, n3 = P["u"], P["n"]
    # 夹爪横梁（齿条滑座）：把两根指根连起来，视觉上不再"悬空"
    if True:
        c0 = add(P["T"], mul(d3, 0.0022))
        S.box(sub(c0, mul(n3, arm.grip_max * 0.5 + fw * 0.5)),
              add(c0, mul(n3, arm.grip_max * 0.5 + fw * 0.5)),
              0.0104, 0.0044, "#39404c", edge="#0b0e13", axis=hx)
    for (B, Tt, sgn) in ((P["FBL"], P["FL"], 1), (P["FBR"], P["FR"], -1)):
        S.box(B, Tt, fw, ft, "#b9c3d0", edge="#0b0e13", axis=hx)
        # 内侧工作面（橡胶垫）
        pad0 = add(B, mul(n3, -sgn * (fw * 0.5 + 0.0002)))
        pad1 = add(Tt, mul(n3, -sgn * (fw * 0.5 + 0.0002)))
        pad1 = add(pad1, mul(d3, -0.0006))
        pad0 = add(pad0, mul(d3, 0.0006))
        S.box(pad0, pad1, ft * 0.9, 0.0005, "#3f4653", edge=None, axis=hx)

    # ---------------- 扭簧 ----------------
    if arm.spring_on:
        S.cylinder(sub(P["S"], mul(hx, 0.016)), add(P["S"], mul(hx, 0.016)),
                   0.0095, "#3a414c", 14)
        S.helix(add(P["S"], mul(hx, 0.020)), add(P["S"], mul(hx, 0.034)),
                0.0072, 4.0, C_SPRING, 2, eye=eye)
        d1 = norm(sub(P["E"], P["S"]))
        S.lines.append((add(P["S"], mul(hx, 0.034)),
                        add(add(P["S"], mul(d1, 0.026)), mul(hx, 0.034)), C_SPRING, 1, S.layer))

    # ---------------- 拉簧 ----------------
    if arm.ext_on:
        bp = lerp(P["S"], P["E"], 0.6)
        an = (0.0, 0.0, arm.ext_anchor)
        S.helix(an, bp, 0.0042, 8, C_SPRING2, 2, eye=eye)
        S.cylinder(add(an, (0, 0, -0.002)), add(an, (0, 0, 0.004)), 0.0042,
                   "#4a5160", 10)

    # ---------------- 接触点 ----------------
    for (pt, n, pen, kind) in arm.contacts:
        S.marker(pt, "#ff4d4d", 0.0024)

    # ---------------- 料座（托叉：立柱 + 横梁 + 两根导轨）----------------
    st = getattr(arm, "stage", None)
    if st and st.get("on"):
        x, y, zr = st["x"], st["y"], st["z_rail"]
        ry, L = st["rail_y"], st["rail_len"] * 0.5
        pr, pt = st["post_r"], st["post_top"]
        S.cylinder((x, y, 0.0), (x, y, 0.0018), pr * 3.2, "#3f4653", 16, edge=None)
        S.frustum((x, y, 0.0018), (x, y, pt), pr * 1.35, pr, "#59637a", 14, edge=None)
        # 横梁（沿 Y）
        S.cylinder((x, y - ry - 0.0016, pt - 0.0028), (x, y + ry + 0.0016, pt - 0.0028),
                   0.0017, "#66718a", 10, edge=None)
        for sy in (-1.0, 1.0):
            yy = y + sy * ry
            # 立筋
            S.cylinder((x, yy, pt - 0.0028), (x, yy, zr), 0.0013, "#66718a", 8, edge=None)
            # 导轨
            S.cylinder((x - L, yy, zr), (x + L, yy, zr), st["rail_r"] * 1.35,
                       "#8b97ad", 8, edge=None)

    # ---------------- 目标物体（真实几何）----------------
    o = arm.obj
    if o.on:
        col = opts.get("obj_color") or arm.mat["color"]
        if o.shape == "sphere":
            S.sphere(tuple(o.pos), o.r, col, nu=16, nv=9)
        elif o.shape == "box":
            S.obox(tuple(o.pos), (o.w * 0.5, o.d * 0.5, o.h * 0.5), col)
        else:
            S.cylinder((o.pos[0], o.pos[1], o.pos[2] - o.h * 0.5),
                       (o.pos[0], o.pos[1], o.pos[2] + o.h * 0.5),
                       o.r, col, 18, edge=None)
        # 桌面投影（软阴影）
        rr = max(o.r, max(o.w, o.d) * 0.5)
        zb = arm.stage_top(o.pos[0], o.pos[1])
        S.cylinder((o.pos[0], o.pos[1], zb + 0.0002), (o.pos[0], o.pos[1], zb + 0.0006),
                   rr * 1.12, "#171b22", 16, edge=None)
        if o.grasped:
            S.marker(tuple(o.pos), "#3ddc97", 0.0018)

    # ---------------- 目标点 ----------------
    tgt = opts.get("target")
    if tgt:
        x, y, z = tgt
        e = 0.007
        S.lines.append(((x - e, y, z), (x + e, y, z), "#47ffb0", 2, S.layer))
        S.lines.append(((x, y - e, z), (x, y + e, z), "#47ffb0", 2, S.layer))
        S.lines.append(((x, y, z - e), (x, y, z + e), "#47ffb0", 2, S.layer))
        S.marker((x, y, z), "#47ffb0", 0.0016)

    # ---------------- 取景用点 ----------------
    # 真实几何（面片顶点 + 线段端点），保证不裁切。
    # 只在需要重新取景（窗口尺寸变化 / 复位 / 预设位）时才算——原来每帧都扫全场景，
    # 1200 个面片 × 3 次 min/max，单这一项就占掉 1/3 的构景时间。
    if opts.get("fit", False):
        pts = [P["S"], P["E"], P["W"], P["T"], (0, 0, 0), (0, 0, arm.h0)]

        def span(ps):
            return max(max(p[i] for p in ps) - min(p[i] for p in ps) for i in range(3))
        for f in S.faces:            # 排除桌面/网格等大面片
            if span(f[0]) < 0.13:
                pts.extend(f[0])
        for ln in S.lines:
            if span([ln[0], ln[1]]) < 0.13:
                pts.append(ln[0]); pts.append(ln[1])
        S.fit_pts = pts
    if opts.get("labels", True):
        S.label(add(P["S"], (-0.020, 0.0, -0.016)), "J1/J2", "#7f8ea6")
        S.label(add(P["E"], (0.0, 0.0, -0.012)), "J3", "#7f8ea6")
        S.label(add(P["T"], (0.0, 0.0, -0.010)), "J4", "#7f8ea6")
    return S
