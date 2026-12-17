"""
test_physics.py — 无界面自检（Windows / Linux 均可）
校验：抓取-抬升-释放全过程、三种目标形状、穿透量、杆宽几何是否生效。
运行：python test_physics.py
"""
import math
import sys

import arm_core as A
from arm_scene import build_scene

PHASES = ("settle", "approach", "close", "carry", "release")


def run_case(shape, verbose=True):
    arm = A.Arm()
    arm.obj.shape = shape
    arm.reset()
    pen = {(p, k): 0.0 for p in PHASES for k in ("arm/stage", "obj/stage", "finger", "arm/table")}

    def scan(phase):
        for (pt, n, p, kind) in arm.contacts:
            key = "arm/stage" if kind[0] == "stage" else ("arm/table" if kind[0] == "table" else None)
            if key:
                pen[(phase, key)] = max(pen[(phase, key)], p)
        for (pt, n, p, tag, li) in arm.obj_contacts():
            if tag.startswith("finger"):
                pen[(phase, "finger")] = max(pen[(phase, "finger")], p)
            elif tag == "stage":
                pen[(phase, "obj/stage")] = max(pen[(phase, "obj/stage")], p)

    def run(n, cmd, phase):
        for _ in range(n):
            arm.step(5e-4, cmd)
            scan(phase)

    run(300, [0, 0.6981, 0.7854, 0.0045], "settle")
    z0 = arm.obj.pos[2]
    q = arm.ik_grasp()
    if q is None:
        return dict(shape=shape, ok=False, why="ik 无解")
    arm.q = list(q)
    arm.q[3] = arm.grip_max
    arm.qd = [0.0] * 4
    arm._grip_local = None
    cmd = list(q)
    cmd[3] = arm.grip_max
    run(600, cmd, "approach")
    cmd[3] = arm.grip_cmd()
    run(700, cmd, "close")
    f_n, grasped = arm.obj.grip_force, arm.obj.grasped
    z1 = arm.obj.pos[2]
    cmd[0] += 0.5
    cmd[1] += 0.10
    cmd[2] += 0.05
    run(1200, cmd, "carry")
    z2, carried = arm.obj.pos[2], arm.obj.grasped
    cmd[3] = arm.joints[3].qmax
    run(800, cmd, "release")
    ok = (grasped and carried and f_n > 1.0 and not arm.obj.grasped)
    if verbose:
        print(f"[{shape}] 抓取力 {f_n:.2f} N  夹住 {grasped}  搬运 {carried}  "
              f"z {z0 * 1e3:.1f}→{z1 * 1e3:.1f}→{z2 * 1e3:.1f} mm  释放后 {arm.obj.grasped}")
    return dict(shape=shape, ok=ok, pen=pen, f=f_n)


def check_stick_width():
    """杆宽参数是否真的进了几何（不是只改了个变量）。"""
    out = []
    for w in (0.004, 0.010, 0.020):
        arm = A.Arm()
        arm.stick_w = w
        S = build_scene(arm, dict(labels=False))
        hx = (-math.sin(arm.q[0]), math.cos(arm.q[0]), 0.0)
        widths = []
        for pts, color, edge, nrm, alpha, layer in S.faces:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            zs = [p[2] for p in pts]
            span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
            widths.append(span)
        out.append((w, S))
    # 直接量：大臂 box 在 hx 方向的厚度
    res = []
    for w, S in out:
        arm = A.Arm()
        arm.stick_w = w
        S2 = build_scene(arm, dict(labels=False))
        P = arm.points()
        mid = [(P["S"][i] + P["E"][i]) * 0.5 for i in range(3)]
        hx = (-math.sin(arm.q[0]), math.cos(arm.q[0]), 0.0)
        best = 0.0
        for pts, color, edge, nrm, alpha, layer in S2.faces:
            c = [sum(p[i] for p in pts) / len(pts) for i in range(3)]
            if math.dist(c, mid) < 0.004:
                d = [abs((pts[0][i] - pts[1][i]) * hx[i] + (pts[0][i] - pts[1][i]) * 0) for i in range(3)]
                span = max(p[1] for p in pts) - min(p[1] for p in pts)
                best = max(best, span)
        res.append((w * 1000, round(best * 1000, 2)))
    return res


if __name__ == "__main__":
    allok = True
    for sh in ("sphere", "box", "cyl"):
        r = run_case(sh)
        allok = allok and r["ok"]
        if "pen" in r:
            worst = {}
            for (ph, k), v in r["pen"].items():
                if v > 1e-4:
                    worst[(ph, k)] = round(v * 1e3, 2)
            print("        最大穿透(mm):", worst if worst else "无")
    print("\n杆宽滑块 → 大臂实际宽度:", check_stick_width(), "(mm)")
    print("\n结果:", "通过" if allok else "有问题")
    sys.exit(0 if allok else 1)
