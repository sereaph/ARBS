"""
arm_core.py — 4-DOF 微型机械臂：刚体动力学核心（解析式）
==========================================================
单位：内部 SI（m, kg, s, N·m, rad），对外 mm / deg。

模型
    平面 2R（肩 θ2 + 肘 θ3）+ 竖直偏航 θ1 + 移动夹爪 d
    夹爪刚性固定在小臂末端、与连杆同向 —— 与真实结构一致（无腕关节）

实现
    1. 解析质量矩阵 M(q)（2R 耦合项 + 反射转子惯量）
    2. 解析重力项 G(q)
    3. 解析科氏/离心项 C(q,q̇)
    4. 舵机：位置 PD + 扭矩-转速曲线饱和 + 减速比 + 效率
    5. 摩擦：黏性 + 平滑库仑 + 静摩擦锁定
    6. 回差：换向时输出偏置收敛到 ±β/2
    7. 弹簧：扭簧 + 拉簧（几何求力臂）
    8. 碰撞：连杆胶囊互撞 / 桌面 / 底座立柱；罚函数 + 库仑摩擦，经 Jᵀ 映射
    9. 限位：单边罚弹簧
   10. 积分：半隐式欧拉 @ 0.5 ms

状态向量：q = [θ1 偏航, θ2 肩, θ3 肘, d 夹爪间隙], qd 同理
"""

from __future__ import annotations

import math

G = 9.80665

MATERIALS = {
    "桦木雪糕棒": dict(rho=650.0, E=10.0e9, alpha=5.0e-5, color="#d9b07a"),
    "PLA 3D打印": dict(rho=1240.0, E=3.5e9, alpha=7.0e-5, color="#d8dae0"),
    "铝合金 6061": dict(rho=2700.0, E=69.0e9, alpha=2.3e-5, color="#9aa7b8"),
    "碳纤维板": dict(rho=1600.0, E=150.0e9, alpha=-0.5e-5, color="#2a2d33"),
}

GEARBOX = {
    "直驱 1:1": dict(ratio=1.0, backlash=0.0, eff=0.92),
    "皮带 2:1": dict(ratio=2.0, backlash=0.5, eff=0.88),
    "齿轮 3:1": dict(ratio=3.0, backlash=1.0, eff=0.85),
    "蜗杆 5:1": dict(ratio=5.0, backlash=0.3, eff=0.60),
}

TAU_STALL = 0.176      # N·m
F_GRIP = 25.0          # N  齿条夹爪堵转出力
W_NO_LOAD = 10.47      # rad/s
J_ROTOR = 2.0e-7       # kg·m²


class Obj:
    """被抓取的实物：球 / 长方体 / 圆柱。平移自由度刚体（不建转动，保证数值稳定）。"""

    def __init__(self):
        self.on = True
        self.shape = "sphere"          # sphere | box | cyl
        self.r = 0.0040                # 球半径 / 圆柱半径
        self.w = 0.008                 # 长方体 X
        self.d = 0.008                 # 长方体 Y
        self.h = 0.009                 # 长方体高 / 圆柱高
        self.rho = 620.0               # kg/m³（桦木）
        self.pos = [0.098, 0.0, 0.0040]
        self.vel = [0.0, 0.0, 0.0]
        self.mu = 0.70                 # 与指面/桌面摩擦系数
        self.grasped = False
        self.grip_force = 0.0          # 当前夹持法向力合计 (N)
        self.slip = False

    # ---- 体积 / 质量 ----
    def vol(self):
        if self.shape == "sphere":
            return 4.0 / 3.0 * math.pi * self.r ** 3
        if self.shape == "box":
            return self.w * self.d * self.h
        return math.pi * self.r ** 2 * self.h

    @property
    def mass(self):
        return max(2.0e-4, self.rho * self.vol())

    # ---- 支撑函数：沿单位方向 n 的最大投影（即包围体在该方向的半宽） ----
    def support(self, n):
        nx, ny, nz = n
        if self.shape == "sphere":
            return self.r
        if self.shape == "box":
            return 0.5 * (abs(nx) * self.w + abs(ny) * self.d + abs(nz) * self.h)
        return self.r * math.hypot(nx, ny) + 0.5 * abs(nz) * self.h

    @property
    def bb_r(self):
        """包围球半径（用于接触粗筛）。"""
        if self.shape == "sphere":
            return self.r
        if self.shape == "box":
            return 0.5 * math.sqrt(self.w ** 2 + self.d ** 2 + self.h ** 2)
        return math.hypot(self.r, 0.5 * self.h)

    def inertia(self):
        m = self.mass
        if self.shape == "sphere":
            return m * 2.0 / 5.0 * self.r ** 2
        if self.shape == "box":
            return m * (self.w ** 2 + self.d ** 2) / 12.0
        return m * (3 * self.r ** 2 + self.h ** 2) / 12.0

    def floor(self):                    # 重心最低高度
        return self.support((0.0, 0.0, -1.0))

    def clamp_floor(self):
        f = self.floor()
        if self.pos[2] < f:
            self.pos[2] = f
            if self.vel[2] < 0:
                self.vel[2] = 0.0


class Joint:
    def __init__(self, name, gear="直驱 1:1", kp=1.5, kd=0.02,
                 tau_c=0.004, tau_s=0.008, b=0.0015,
                 qmin=-2.0, qmax=2.0):
        self.name = name
        self.gear_name = gear
        self.kp, self.kd = kp, kd
        self.tau_c, self.tau_s, self.b = tau_c, tau_s, b
        self.qmin, self.qmax = qmin, qmax

    @property
    def g(self):
        return GEARBOX[self.gear_name]

    @property
    def ratio(self):
        return self.g["ratio"]


class Arm:
    # ------------------------------------------------------------------
    def __init__(self):
        # 几何（m）
        self.L1 = 0.070
        self.L2 = 0.070
        self.L3 = 0.020
        self.h0 = 0.030
        self.stick_w = 0.010
        self.stick_t = 0.002
        self.grip_max = 0.009
        self.grasp_lift = 0.0022    # 夹持预置位抬升（补偿舵机下垂，见 ik_grasp）
        self.base_r = 0.016
        # 料座 = "托叉"：细立柱 + 两根沿 X 的导轨（y=±3.8 mm）。
        # 为什么不是实心平台：J4 是平面内直线夹爪（上下开合），下指要从物体下方插入，
        # 实心台面一定会与下指打架（真穿模）。两根细导轨让物体坐在中间，
        # 下指从导轨之间进入，几何上就不冲突。
        # 导轨截面半径 0.5 mm、中心距 3.3 mm：外缘 3.8 < 方盒半宽 4.0（不夹住盒子侧面），
        # 内缘 2.8 > 夹指半宽 2.4（下指仍能从两轨之间插下去）。
        self.stage = dict(on=True, x=0.105, y=0.0, z_rail=0.0898,
                          rail_y=0.0033, rail_r=0.0005, rail_len=0.030,
                          post_r=0.0026, post_top=0.0870)
        self.jaw_len = 0.0105       # 夹指长
        self.finger_w = 0.0048      # 夹指宽（工作面间距 = q3）
        self.finger_t = 0.0016      # 夹指厚

        self.mat_name = "桦木雪糕棒"

        # 关节
        self.joints = [
            Joint("J1 腰转", "直驱 1:1", kp=2.0, kd=0.03,
                  qmin=math.radians(-150), qmax=math.radians(150)),
            Joint("J2 肩", "直驱 1:1", kp=1.6, kd=0.022,
                  qmin=math.radians(-40), qmax=math.radians(100)),
            Joint("J3 肘", "直驱 1:1", kp=1.2, kd=0.015,
                  qmin=math.radians(-95), qmax=math.radians(140)),
            Joint("J4 夹爪", "直驱 1:1", kp=6000.0, kd=6.0,
                  tau_c=0.10, tau_s=0.15, b=0.01,
                  qmin=0.0, qmax=self.grip_max),
        ]

        # 弹簧
        self.spring_on = True
        self.spring_k = 5.0
        self.spring_pre = 35.0
        self.ext_on = False
        self.ext_k = 3.0
        self.ext_rest = 0.040
        self.ext_anchor = 0.010

        # 接触
        self.contact_on = True
        self.k_contact = 2500.0
        self.k_obj = 12000.0        # 物-环境接触刚度（物体已 4 次子步，可更硬）
        self.c_contact = 8.0
        self.mu = 0.35

        # 目标物体
        self.obj = Obj()
        # 记忆化缓存（points/segments/finger_boxes 一步内复用）
        self._pkey = None
        self._pcache = None
        self._matgen = 0
        self.obj.pos = [self.stage["x"], self.stage["y"], self.nest_z(self.obj)]

        # 环境
        self.g_scale = 1.0
        self.dT_c = 0.0

        # 状态
        self.q = [0.0, math.radians(40), math.radians(45), 0.0045]
        self.qd = [0.0, 0.0, 0.0, 0.0]
        self.lash = [0.0, 0.0, 0.0, 0.0]
        self.tau_motor = [0.0] * 4
        self.contacts = []
        self.collision_flag = [False, False]
        self.energy = 0.0

        self.set_material(self.mat_name)

    # ================================================== 质量属性
    def set_material(self, name):
        self.mat_name = name
        self.mat = MATERIALS[name]
        self._matgen += 1
        self._update_mass()

    def _update_mass(self):
        rho = self.mat["rho"]
        m_s = rho * self.stick_w * self.stick_t
        m1_stick = m_s * self.L1
        m2_stick = m_s * self.L2
        m_servo = 0.009
        m_grip = 0.004

        # 连杆1：大臂 + 肘部舵机（远端）
        self.m1 = m1_stick + m_servo
        self.a1 = (m1_stick * self.L1 * 0.5 + m_servo * self.L1) / self.m1
        self.I1 = (m1_stick * (self.L1 ** 2 / 12 + (self.L1 / 2 - self.a1) ** 2)
                   + m_servo * (self.L1 - self.a1) ** 2
                   + m1_stick * self.stick_w ** 2 / 12)

        # 连杆2：小臂 + 夹爪（刚性一体）
        self.m2 = m2_stick + m_servo + m_grip
        self.L2e = self.L2 + self.L3
        d_stick = self.L2 * 0.5
        d_servo = self.L2
        d_grip = self.L2 + self.L3 * 0.6
        self.a2 = (m2_stick * d_stick + m_servo * d_servo + m_grip * d_grip) / self.m2
        self.I2 = (m2_stick * (self.L2 ** 2 / 12 + (d_stick - self.a2) ** 2)
                   + m_servo * (d_servo - self.a2) ** 2
                   + m_grip * (d_grip - self.a2) ** 2
                   + m2_stick * self.stick_w ** 2 / 12)

        # 2R 常量
        self.A = self.m1 * self.a1 ** 2 + self.I1 + self.m2 * (self.L1 ** 2 + self.a2 ** 2) + self.I2
        self.B = self.m2 * self.L1 * self.a2
        self.Cc = self.m2 * self.a2 ** 2 + self.I2

    # ================================================== 运动学
    def points(self, q=None):
        # 同一步内 points() 会被调 30+ 次（接触、Jacobi、夹爪…），按 q 记忆化。
        # 一步只算一次三角，是整条流水线最划算的缓存。
        if q is None:
            q = self.q
        key = (q[0], q[1], q[2], q[3], self.dT_c, self._matgen)
        if key == self._pkey:
            return self._pcache
        t1, t2, t3 = q[0], q[1], q[2]
        k = 1.0 + self.mat["alpha"] * self.dT_c
        L1, L2, L3 = self.L1 * k, self.L2 * k, self.L3 * k
        a2, a3 = t2, t2 + t3
        c1, s1 = math.cos(t1), math.sin(t1)
        ca3, sa3, ca2 = math.cos(a3), math.sin(a3), math.cos(a2)

        S = (0.0, 0.0, self.h0)
        rE = L1 * ca2
        zE = self.h0 + L1 * math.sin(a2)
        E = (rE * c1, rE * s1, zE)
        rW = rE + L2 * ca3
        zW = zE + L2 * sa3
        W = (rW * c1, rW * s1, zW)
        rT = rW + L3 * ca3
        zT = zW + L3 * sa3
        T = (rT * c1, rT * s1, zT)

        # 手指：实心夹指，内侧工作面（pads）间距 = q[3]
        ux, uy, uz = ca3 * c1, ca3 * s1, sa3
        nx, ny, nz = -sa3 * c1, -sa3 * s1, ca3
        h = q[3] * 0.5 + self.finger_w * 0.5      # 指中心线到中轴的距离
        jaw = self.jaw_len
        FBL = (T[0] + nx * h, T[1] + ny * h, T[2] + nz * h)
        FBR = (T[0] - nx * h, T[1] - ny * h, T[2] - nz * h)
        FL = (FBL[0] + ux * jaw, FBL[1] + uy * jaw, FBL[2] + uz * jaw)
        FR = (FBR[0] + ux * jaw, FBR[1] + uy * jaw, FBR[2] + uz * jaw)
        out = dict(S=S, E=E, W=W, T=T, FL=FL, FR=FR, FBL=FBL, FBR=FBR,
                   u=(ux, uy, uz), n=(nx, ny, nz),
                   hx=(-s1, c1, 0.0),
                   a2=a2, a3=a3, t1=t1, L=(L1, L2, L3))
        self._pkey, self._pcache = key, out
        return out

    def fk(self, q=None):
        return self.points(q)["T"]

    # ================================================== 动力学
    # ---------------- 料座（托叉）几何 ----------------
    def rail_segments(self):
        """两根导轨的轴线（线段）与半径。"""
        st = self.stage
        if not st.get("on"):
            return []
        key = (st["x"], st["y"], st["z_rail"], st["rail_y"], st["rail_len"], st["rail_r"])
        if getattr(self, "_rs_key", None) == key:
            return self._rs_cache
        x, y, z = st["x"], st["y"], st["z_rail"]
        L = st["rail_len"] * 0.5
        out = []
        for sy in (-1.0, 1.0):
            out.append(((x - L, y + sy * st["rail_y"], z),
                        (x + L, y + sy * st["rail_y"], z), st["rail_r"]))
        self._rs_key, self._rs_cache = key, out
        return out

    def stage_capsules(self):
        """料座碰撞体：立柱 + 两根导轨（线段+半径）。"""
        st = self.stage
        if not st.get("on"):
            return []
        key = (st["x"], st["y"], st["post_top"], st["post_r"],
               st["z_rail"], st["rail_y"], st["rail_len"], st["rail_r"])
        if getattr(self, "_sc_key", None) == key:
            return self._sc_cache
        caps = [((st["x"], st["y"], 0.0), (st["x"], st["y"], st["post_top"]),
                 st["post_r"])]
        caps.extend(self.rail_segments())
        self._sc_key, self._sc_cache = key, caps
        return caps

    def _rail_hit(self, o, a, b, rr, c):
        """物体中心在 c 时与一段导轨的 (接触点, 推物体法向, 穿透)；无接触返回 None。
        球/柱用支撑函数（精确解）；方盒用 OBB 点采样（支撑函数会把角点当支撑，
        盒会"骑"在导轨上，实际应当坐在底面）。"""
        if o.shape != "box":
            p, dist = self._pt_seg(a, b, c)
            if dist < 1e-9:
                return None
            n = [(c[i] - p[i]) / dist for i in range(3)]
            pen = o.support(n) + rr - dist
            return (p, n, pen) if pen > 0 else None
        hw, hd, hh = o.w * 0.5, o.d * 0.5, o.h * 0.5
        best = None
        N = 16
        for k in range(N + 1):
            t = k / N
            px = a[0] + (b[0] - a[0]) * t
            py = a[1] + (b[1] - a[1]) * t
            pz = a[2] + (b[2] - a[2]) * t
            dx, dy, dz = px - c[0], py - c[1], pz - c[2]
            ex = dx - max(-hw, min(hw, dx))
            ey = dy - max(-hd, min(hd, dy))
            ez = dz - max(-hh, min(hh, dz))
            d = math.sqrt(ex * ex + ey * ey + ez * ez)
            if d > 1e-9:
                if d >= rr:
                    continue
                n = (-ex / d, -ey / d, -ez / d)
                pen = rr - d
            else:                                   # 导轨落在盒内：沿最近面推出
                cand = [(hw - abs(dx), (1, 0, 0) if dx > 0 else (-1, 0, 0)),
                        (hd - abs(dy), (0, 1, 0) if dy > 0 else (0, -1, 0)),
                        (hh - abs(dz), (0, 0, 1) if dz > 0 else (0, 0, -1))]
                dd, n = max(cand, key=lambda z: z[0])
                pen = dd + rr
            if best is None or pen > best[2]:
                best = ((px, py, pz), n, pen)
        return best

    def rail_contacts(self, c):
        """物体中心 c 与两根导轨的接触：[(接触点, 推物体法向, 穿透)]"""
        out = []
        for (a, b, rr) in self.rail_segments():
            hit = self._rail_hit(self.obj, a, b, rr, c)
            if hit:
                out.append(hit)
        return out

    def nest_z(self, o=None):
        """物体坐在托叉上的中心高度（二分求最低不穿透位置）。"""
        o = o or self.obj
        st = self.stage
        if not st.get("on"):
            return o.floor()
        lo, hi = st["z_rail"], st["z_rail"] + 0.08
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            c = (st["x"], st["y"], mid)
            pen = 0.0
            for (a, b, rr) in self.rail_segments():
                hit = self._rail_hit(o, a, b, rr, c)
                if hit:
                    pen = max(pen, hit[2])
            if pen > 0.0:
                lo = mid
            else:
                hi = mid
        return hi

    def stage_top(self, x, y):
        """物体在料座处的支撑高度（仅用于投影/阴影）。"""
        st = self.stage
        if not st.get("on"):
            return 0.0
        if math.hypot(x - st["x"], y - st["y"]) <= st["rail_y"] + st["rail_r"]:
            return st["z_rail"]
        return 0.0

    def mass_matrix(self, q=None):
        q = self.q if q is None else q
        t2, t3 = q[1], q[2]
        a2, a3 = t2, t2 + t3
        c3 = math.cos(t3)
        r1 = self.a1 * math.cos(a2)
        r2 = self.L1 * math.cos(a2) + self.a2 * math.cos(a3)
        Iyaw = self.m1 * r1 * r1 + self.m2 * r2 * r2 + self.I1 * 0.3 + self.I2 * 0.3
        j0 = J_ROTOR * self.joints[0].ratio ** 2
        j1 = J_ROTOR * self.joints[1].ratio ** 2
        j2 = J_ROTOR * self.joints[2].ratio ** 2
        M = [[0.0] * 4 for _ in range(4)]
        M[0][0] = Iyaw + j0 + 1e-7
        M[1][1] = self.A + 2 * self.B * c3 + j1
        M[1][2] = self.Cc + self.B * c3
        M[2][1] = M[1][2]
        M[2][2] = self.Cc + j2
        M[3][3] = 0.005          # 齿条+夹指等效质量 5 g
        return M

    def gravity_vector(self, q=None):
        q = self.q if q is None else q
        a2, a3 = q[1], q[1] + q[2]
        g = G * self.g_scale
        g2 = g * (self.m1 * self.a1 * math.cos(a2)
                  + self.m2 * (self.L1 * math.cos(a2) + self.a2 * math.cos(a3)))
        g3 = g * self.m2 * self.a2 * math.cos(a3)
        return [0.0, g2, g3, 0.0]

    def coriolis_vector(self, q, qd):
        s3 = math.sin(q[2])
        d2, d3 = qd[1], qd[2]
        B = self.B
        return [0.0,
                -B * s3 * (2 * d2 * d3 + d3 * d3),
                B * s3 * d2 * d2,
                0.0]

    # ================================================== 弹簧
    def spring_torque(self, q=None):
        q = self.q if q is None else q
        tau = 0.0
        info = dict(torsion=0.0, ext=0.0, ext_len=0.0, ext_stretch=0.0, ext_force=0.0)
        if self.spring_on:
            k_si = self.spring_k * 9.80665e-5 * (180.0 / math.pi)
            t = k_si * (math.radians(self.spring_pre) - q[1])
            tau += t
            info["torsion"] = t
        if self.ext_on:
            P = self.points(q)
            f = 0.6
            bx = P["S"][0] + (P["E"][0] - P["S"][0]) * f
            by = P["S"][1] + (P["E"][1] - P["S"][1]) * f
            bz = P["S"][2] + (P["E"][2] - P["S"][2]) * f
            dx, dy, dz = bx, by, bz - self.ext_anchor
            L = math.sqrt(dx * dx + dy * dy + dz * dz) or 1e-9
            stretch = max(0.0, L - self.ext_rest)
            F = self.ext_k * 9.80665e-3 * stretch
            ux, uy, uz = dx / L, dy / L, dz / L
            Fx, Fy, Fz = -ux * F, -uy * F, -uz * F
            rx, ry, rz = bx, by, bz - P["S"][2]
            cx = ry * Fz - rz * Fy
            cy = rz * Fx - rx * Fz
            nx, ny = -math.sin(P["t1"]), math.cos(P["t1"])
            t = nx * cx + ny * cy
            tau += t
            info.update(ext=t, ext_len=L, ext_stretch=stretch, ext_force=F)
        return tau, info

    # ================================================== 执行器
    def servo_torques(self, q, qd, q_cmd):
        out = []
        for i, jt in enumerate(self.joints):
            r = jt.ratio
            e = q_cmd[i] - q[i]
            w = qd[i]
            tau = jt.kp * e - jt.kd * w
            if i == 3:
                # 齿条夹爪：直线出力，堵转 25 N，空载速度 80 mm/s
                avail = F_GRIP * max(0.0, 1.0 - abs(w) / 0.08)
            else:
                avail = TAU_STALL * max(0.0, 1.0 - abs(w * r) / W_NO_LOAD) * r * jt.g["eff"]
            tau = max(-avail, min(avail, tau))
            self.tau_motor[i] = tau
            out.append(tau)
        return out

    # ================================================== 碰撞
    @staticmethod
    def _seg_seg(p1, q1, p2, q2):
        d1x, d1y, d1z = q1[0] - p1[0], q1[1] - p1[1], q1[2] - p1[2]
        d2x, d2y, d2z = q2[0] - p2[0], q2[1] - p2[1], q2[2] - p2[2]
        rx, ry, rz = p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]
        a = d1x * d1x + d1y * d1y + d1z * d1z
        e = d2x * d2x + d2y * d2y + d2z * d2z
        f = d2x * rx + d2y * ry + d2z * rz
        eps = 1e-12
        if a < eps and e < eps:
            s = t = 0.0
        elif a < eps:
            s = 0.0
            t = f / e
            t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        else:
            c = d1x * rx + d1y * ry + d1z * rz
            if e < eps:
                t = 0.0
                s = -c / a
                s = 0.0 if s < 0.0 else (1.0 if s > 1.0 else s)
            else:
                b = d1x * d2x + d1y * d2y + d1z * d2z
                den = a * e - b * b
                s = (b * f - c * e) / den if den > eps else 0.0
                s = 0.0 if s < 0.0 else (1.0 if s > 1.0 else s)
                t = (b * s + f) / e
                if t < 0.0:
                    t = 0.0
                    s = -c / a
                    s = 0.0 if s < 0.0 else (1.0 if s > 1.0 else s)
                elif t > 1.0:
                    t = 1.0
                    s = (b - c) / a
                    s = 0.0 if s < 0.0 else (1.0 if s > 1.0 else s)
        ax, ay, az = p1[0] + d1x * s, p1[1] + d1y * s, p1[2] + d1z * s
        bx, by, bz = p2[0] + d2x * t, p2[1] + d2y * t, p2[2] + d2z * t
        ex, ey, ez = ax - bx, ay - by, az - bz
        return (ax, ay, az), (bx, by, bz), (ex * ex + ey * ey + ez * ez) ** 0.5

    def segments(self, q=None):
        # 一步之内 obj_contacts / detect_contacts 会重复调用十几次，按关节角缓存
        kk = tuple(self.q) if q is None else tuple(q)
        if getattr(self, "_seg_key", None) == kk:
            return self._seg_cache
        P = self.points(q)
        u = P["u"]
        # 末段止于腕部前 8 mm，避免与夹爪里的物体发生“假接触”
        Tt = [P["T"][i] - u[i] * 0.008 for i in range(3)]
        k1 = [P["E"][i] + (P["W"][i] - P["E"][i]) * 0.58 for i in range(3)]
        # 半径按真实结构渐变：大臂 6.2 → 小臂 4.2 → 腕 3.0 mm。
        # 早先全段 6.2 mm 比可视模型胖，导致合法姿态被误判碰撞（也会蹭到细料座）。
        out = [(P["S"], P["E"], 0.0062, 0),
               (P["E"], k1, 0.0056, 1),
               (k1, P["W"], 0.0042, 1),
               (P["W"], Tt, 0.0030, 1)]
        self._seg_key, self._seg_cache = kk, out
        return out

    @staticmethod
    def _trim(a, b, d0, d1):
        """把线段 a→b 两端各缩进 d0 / d1（米），返回新的端点或 None。"""
        dx = [b[i] - a[i] for i in range(3)]
        L = math.sqrt(sum(x * x for x in dx)) or 1e-12
        if d0 + d1 >= L:
            return None
        p = [a[i] + dx[i] / L * d0 for i in range(3)]
        qq = [b[i] - dx[i] / L * d1 for i in range(3)]
        return p, qq

    def stage_bbox(self):
        """料座（立柱+两导轨）的轴对齐包围盒，用于接触粗筛。"""
        st = self.stage
        if not st.get("on"):
            return None
        key = (st["x"], st["y"], st["z_rail"], st["rail_y"], st["rail_r"],
               st["rail_len"], st["post_r"], st["post_top"])
        if getattr(self, "_sb_key", None) != key:
            L = st["rail_len"] * 0.5
            self._sb = (st["x"] - L, st["x"] + L,
                        st["y"] - st["rail_y"] - st["rail_r"], st["y"] + st["rail_y"] + st["rail_r"],
                        min(0.0, st["z_rail"] - st["rail_r"]), max(st["post_top"], st["z_rail"] + st["rail_r"]))
            self._sb_key = key
        return self._sb

    def detect_contacts(self, q=None):
        q = self.q if q is None else q
        P = self.points(q)
        out = []
        segs = self.segments(q)
        # --- 连杆互撞：两端各缩进 13 mm，避开共用肘点 ---
        s0, s1 = segs[0], segs[1]
        t0 = self._trim(s0[0], s0[1], 0.0, 0.013)
        t1 = self._trim(s1[0], s1[1], 0.013, 0.0)
        if t0 and t1:
            pa, pb, d = self._seg_seg(t0[0], t0[1], t1[0], t1[1])
            pen = s0[2] + s1[2] - d
            if pen > 0:
                n = [pa[i] - pb[i] for i in range(3)]
                ln = math.sqrt(sum(x * x for x in n)) or 1e-9
                out.append(([(pa[i] + pb[i]) / 2 for i in range(3)],
                            [x / ln for x in n], pen, ("self", 0, 1)))
        # --- 底座立柱：真圆柱测试（只看肩以下，且在柱高范围内）---
        zlim = self.h0 - 0.008
        for a, b, r, li in segs:
            if a[2] - r > zlim and b[2] - r > zlim:
                continue                     # 整段都在柱高之上，免去 8 点采样
            for k in range(1, 9):
                t = k / 8.0
                p = [a[i] + (b[i] - a[i]) * t for i in range(3)]
                if not (0.0 <= p[2] <= zlim):
                    continue
                rad = math.hypot(p[0], p[1])
                pen = self.base_r + r - rad
                if pen > 0 and rad > 1e-9:
                    out.append((p, [p[0] / rad, p[1] / rad, 0.0], pen, ("base", li)))
        # --- 料座（细立柱+托叉导轨）：真碰撞，避免连杆穿过料座 ---
        # 先用包围盒粗筛：绝大多数姿态下臂离料座很远，直接跳过 3 个胶囊 × 4 段的距离解
        sb = self.stage_bbox()
        if sb:
            cand = []
            for a, b, r, li in segs:
                if (max(a[0], b[0]) + r < sb[0] or min(a[0], b[0]) - r > sb[1]
                        or max(a[1], b[1]) + r < sb[2] or min(a[1], b[1]) - r > sb[3]
                        or max(a[2], b[2]) + r < sb[4] or min(a[2], b[2]) - r > sb[5]):
                    continue
                cand.append((a, b, r, li))
            for (fa, fb, fr) in self.stage_capsules():
                for a, b, r, li in cand:
                    pa, pb, d = self._seg_seg(a, b, fa, fb)
                    pen = fr + r - d
                    if pen > 0:
                        n = [pa[i] - pb[i] for i in range(3)]
                        ln = math.sqrt(sum(x * x for x in n)) or 1e-9
                        out.append(([(pa[i] + pb[i]) / 2 for i in range(3)],
                                    [x / ln for x in n], pen, ("stage", li)))
        # --- 桌面 ---
        for a, b, r, li in segs:
            for p in (a, b, [(a[i] + b[i]) / 2 for i in range(3)]):
                if p[2] - r < 0.0:
                    out.append((p, (0.0, 0.0, 1.0), r - p[2], ("table", li)))
        for p in (P["FL"], P["FR"], P["T"]):
            if p[2] < 0.0018:
                out.append((p, (0.0, 0.0, 1.0), 0.0018 - p[2], ("table", 1)))
        return out

    def _point_jac(self, name, pt):
        q = self.q
        h = 1e-5
        J = [[0.0] * 4 for _ in range(3)]
        P0 = self.points(q)
        cand = {"E": P0["E"], "W": P0["W"], "T": P0["T"],
                "FL": P0["FL"], "FR": P0["FR"]}
        key = min(cand, key=lambda k: sum((cand[k][i] - pt[i]) ** 2 for i in range(3)))
        for j in range(3):
            qp = list(q); qp[j] += h
            qm = list(q); qm[j] -= h
            pp = self.points(qp)[key]
            pm = self.points(qm)[key]
            for r in range(3):
                J[r][j] = (pp[r] - pm[r]) / (2 * h)
        return J

    def contact_forces(self, q, qd):
        self.contacts = []
        self.collision_flag = [False, False]
        if not self.contact_on:
            return [0.0] * 4
        cs = self.detect_contacts(q)
        self.contacts = cs
        tq = [0.0] * 4
        for (pt, n, pen, kind) in cs:
            if kind[0] == "self":
                self.collision_flag = [True, True]
            else:
                self.collision_flag[kind[1]] = True
            J = self._point_jac(kind, pt)
            v = [sum(J[r][k] * qd[k] for k in range(4)) for r in range(3)]
            vn = sum(v[i] * n[i] for i in range(3))
            fn = self.k_contact * pen - self.c_contact * vn
            if fn <= 0:
                continue
            F = [fn * n[i] for i in range(3)]
            vt = [v[i] - vn * n[i] for i in range(3)]
            vtl = math.sqrt(sum(x * x for x in vt))
            if vtl > 1e-6:
                ft = min(self.mu * fn, 2.0 * vtl)
                for i in range(3):
                    F[i] -= ft * vt[i] / vtl
            for j in range(4):
                tq[j] += sum(J[r][j] * F[r] for r in range(3))
        # --- 目标物体对臂的反力 ---
        if self.obj.on and not self.obj.grasped:
            Ff = [0.0, 0.0, 0.0]     # 夹指合力：夹指力在夹爪本体内部自相抵消，
            nf = 0                   # 只把"合力"传给腕部；否则对称夹持会被算成力偶，
            for (pt, n, pen, tag, li) in self.obj_contacts(q):   # 把整条臂拧下去（数值假下沉）
                if li < 0:
                    continue
                k = self.k_contact * 8.0 if tag.startswith("finger") else self.k_contact
                J = self._jac_link(pt)
                vl = [sum(J[r][c] * qd[c] for c in range(4)) for r in range(3)]
                vr = [self.obj.vel[i] - vl[i] for i in range(3)]
                vn = sum(vr[i] * n[i] for i in range(3))
                fn = max(0.0, k * pen - self.c_contact * 2.0 * vn)
                if fn <= 0.0:
                    continue
                F = [-fn * n[i] for i in range(3)]
                vt = [vr[i] - vn * n[i] for i in range(3)]
                vtl = math.sqrt(sum(x * x for x in vt))
                if vtl > 1e-7:
                    ft = min(self.obj.mu * fn, 3.0 * vtl)
                    for i in range(3):
                        F[i] += ft * vt[i] / vtl
                if tag.startswith("finger"):
                    for i in range(3):
                        Ff[i] += F[i]
                    nf += 1
                    continue
                for j in range(4):
                    tq[j] += sum(J[r][j] * F[r] for r in range(3))
            if nf:
                J = self._jac_link(self.jaw_center(q))
                for j in range(4):
                    tq[j] += sum(J[r][j] * Ff[r] for r in range(3))
        return tq

    # ================================================== 夹持 / 目标物体
    def finger_segments(self, q=None):
        P = self.points(q)
        r = self.finger_w * 0.5
        return [(P["FBL"], P["FL"], r, 3), (P["FBR"], P["FR"], r, 4)]

    def jaw_frame(self, q=None):
        P = self.points(q)
        mid = [(P["FBL"][i] + P["FL"][i] + P["FBR"][i] + P["FR"][i]) * 0.25
               for i in range(3)]
        return mid, P["u"], P["n"], P["hx"]

    @staticmethod
    def _pt_seg(a, b, c):
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        L2 = dx * dx + dy * dy + dz * dz or 1e-12
        t = ((c[0] - a[0]) * dx + (c[1] - a[1]) * dy + (c[2] - a[2]) * dz) / L2
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        ex = c[0] - (a[0] + dx * t)
        ey = c[1] - (a[1] + dy * t)
        ez = c[2] - (a[2] + dz * t)
        return (a[0] + dx * t, a[1] + dy * t, a[2] + dz * t), (ex * ex + ey * ey + ez * ez) ** 0.5

    def obj_contacts(self, q=None):
        """物体与环境的接触：[(接触点, 推物体的法向, 穿透, 标签, 连杆索引)]"""
        o = self.obj
        # 一步之内 contact_forces / _free_obj / project_obj_fingers 会重复调用 10+ 次，
        # 而这几处 q 与物体位置完全相同 → 按 (q, 物体位姿, 形状) 缓存。
        kk = ((tuple(self.q) if q is None else tuple(q)),
              o.pos[0], o.pos[1], o.pos[2], o.shape, o.r, o.w, o.d, o.h)
        if getattr(self, "_oc_key", None) == kk:
            return self._oc_cache
        out = []
        if not o.on:
            return out
        c = o.pos
        bbr = o.bb_r
        # --- 桌面 ---
        # 加 8 µm 预压：静止接触也能产生法向力，否则摩擦消失、物体会"永动滑行"
        pen = o.support((0.0, 0.0, -1.0)) - c[2] + 8e-6
        if pen > 0:
            out.append(([c[0], c[1], 0.0], (0.0, 0.0, 1.0), pen, "table", -1))
        # --- 料座托叉（两根导轨）---
        sb = self.stage_bbox()
        if sb and not (c[0] + bbr < sb[0] or c[0] - bbr > sb[1]
                       or c[1] + bbr < sb[2] or c[1] - bbr > sb[3]
                       or c[2] + bbr < sb[4] or c[2] - bbr > sb[5]):
            for (p, n, pen) in self.rail_contacts(c):
                out.append((p, n, pen, "stage", -1))
        # --- 底座圆柱 ---
        rad = math.hypot(c[0], c[1])
        if 1e-6 < rad and c[2] < self.h0 + o.h * 0.5:
            u = (-c[0] / rad, -c[1] / rad, 0.0)
            pen = self.base_r + o.support(u) - rad
            if pen > 0:
                pt = [c[0] + u[0] * o.support(u), c[1] + u[1] * o.support(u), c[2]]
                out.append((pt, (-u[0], -u[1], 0.0), pen, "base", -1))
        # --- 连杆（胶囊近似）---
        for (a, b, rs, li) in self.segments(q):
            p, dist = self._pt_seg(a, b, c)
            if dist < 1e-9 or dist > rs + bbr:   # 连贴边都不可能：省掉支撑函数
                continue
            u = [(c[i] - p[i]) / dist for i in range(3)]
            pen = rs + o.support((-u[0], -u[1], -u[2])) - dist
            if pen > 0:
                out.append((p, u, pen, "link", li))
        # --- 夹指（真 OBB，平面接触）---
        for (cc, axes, half, li) in self.finger_boxes(q):
            p, n, pen = self._obb_contact(cc, axes, half, c, o.support)
            if pen > 0:
                out.append((p, n, pen, "finger%d" % (li - 3), li))
        self._oc_key, self._oc_cache = kk, out
        return out

    def finger_boxes(self, q=None):
        kk = tuple(self.q) if q is None else tuple(q)
        if getattr(self, "_fb_key", None) == kk:
            return self._fb_cache
        P = self.points(q)
        u, n, hx = P["u"], P["n"], P["hx"]
        half = (self.jaw_len * 0.5, self.finger_w * 0.5, self.finger_t * 0.5)
        out = []
        for li, (B, Tt) in ((3, (P["FBL"], P["FL"])), (4, (P["FBR"], P["FR"]))):
            cc = [(B[i] + Tt[i]) * 0.5 for i in range(3)]
            out.append((cc, (u, n, hx), half, li))
        self._fb_key, self._fb_cache = kk, out
        return out

    @staticmethod
    def _obb_contact(cc, axes, half, center, support):
        """物体中心 center 对 OBB：返回(盒面点, 从盒指向物体的法向, 穿透深度)。
        全展开写法 + 包围球早退：一步内这个函数会被调 30 次，是最大的单点开销。"""
        ax, ay, az = axes
        dx, dy, dz = center[0] - cc[0], center[1] - cc[1], center[2] - cc[2]
        # 早退：中心到盒心 > 盒半径 + 物体包围半径 → 不可能接触
        rr = half[0] * half[0] + half[1] * half[1] + half[2] * half[2]
        d2 = dx * dx + dy * dy + dz * dz
        if d2 > rr * 4.0 + 4.0 * support((0.0, 0.0, 1.0)) ** 2:
            return None, None, -1.0
        l0 = dx * ax[0] + dy * ax[1] + dz * ax[2]
        l1 = dx * ay[0] + dy * ay[1] + dz * ay[2]
        l2 = dx * az[0] + dy * az[1] + dz * az[2]
        h0, h1, h2 = half
        c0 = -h0 if l0 < -h0 else (h0 if l0 > h0 else l0)
        c1 = -h1 if l1 < -h1 else (h1 if l1 > h1 else l1)
        c2 = -h2 if l2 < -h2 else (h2 if l2 > h2 else l2)
        px = cc[0] + ax[0] * c0 + ay[0] * c1 + az[0] * c2
        py = cc[1] + ax[1] * c0 + ay[1] * c1 + az[1] * c2
        pz = cc[2] + ax[2] * c0 + ay[2] * c1 + az[2] * c2
        vx, vy, vz = center[0] - px, center[1] - py, center[2] - pz
        dist = math.sqrt(vx * vx + vy * vy + vz * vz)
        if dist < 1e-9:                       # 中心在盒内：沿最小穿透面推出
            p0, p1, p2 = h0 - abs(l0), h1 - abs(l1), h2 - abs(l2)
            if p0 <= p1 and p0 <= p2:
                k, hk, lk = 0, h0, l0
            elif p1 <= p2:
                k, hk, lk = 1, h1, l1
            else:
                k, hk, lk = 2, h2, l2
            sg = 1.0 if (l0 if k == 0 else (l1 if k == 1 else l2)) >= 0 else -1.0
            ak = ax if k == 0 else (ay if k == 1 else az)
            n = (sg * ak[0], sg * ak[1], sg * ak[2])
            pen = (hk - abs(lk)) + support((-n[0], -n[1], -n[2]))
            return (px, py, pz), n, pen
        n = (vx / dist, vy / dist, vz / dist)
        pen = support((-n[0], -n[1], -n[2])) - dist
        return (px, py, pz), n, pen

    # -------- 物体一步积分 --------
    def step_obj(self, dt, q_cmd=None):
        o = self.obj
        if not o.on:
            o.grasped = False
            return
        if o.grasped:
            # 被夹住的物体挡住夹爪：q3 不得小于物体宽度（否则会把物体“夹穿”）
            w = 2.0 * o.r if o.shape != "box" else o.d
            if self.q[3] < w - 0.0002:
                self.q[3] = w - 0.0002
            self._carry_obj(dt)
        else:
            self._free_obj(dt)
            self.project_obj_fingers()
        o.clamp_floor()
        self._update_grasp()

    def _carry_obj(self, dt):
        """已夹住：物体随夹爪刚性运动（摩擦远大于重力，等价于锁定）。"""
        o = self.obj
        P = self.points()
        mid, u, n, hx = self.jaw_frame()
        s, t, w = self._grip_local or (0.0, 0.0, 0.0)
        new = [mid[i] + u[i] * s + n[i] * t + hx[i] * w for i in range(3)]
        if dt > 0:
            o.vel = [(new[i] - o.pos[i]) / dt for i in range(3)]
        o.pos = new

    def _free_obj(self, dt):
        o = self.obj
        n_sub = 3                       # 3×dt 子步 + k_obj=12000：ωh≈1.29，仍稳定但少一次全量接触
        h = dt / n_sub
        for _ in range(n_sub):
            m = o.mass
            F = [0.0, 0.0, -m * G * self.g_scale]
            self._obj_contact_forces = []
            for (pt, n, pen, tag, li) in self.obj_contacts():
                if tag.startswith("finger"):
                    continue                      # 手指由 project_fingers + 夹持逻辑处理
                if li >= 0:
                    kk = self.k_contact          # 与臂（软体）接触：保持软
                else:
                    kk = self.k_obj              # 与桌面/料座接触：可硬，避免"陷进去"
                if li >= 0:
                    J = self._jac_link(pt)
                    vl = [sum(J[r][c] * self.qd[c] for c in range(4)) for r in range(3)]
                else:
                    vl = (0.0, 0.0, 0.0)
                vr = [o.vel[i] - vl[i] for i in range(3)]
                vn = sum(vr[i] * n[i] for i in range(3))
                fn = max(0.0, kk * pen - self.c_contact * 2.0 * vn)
                if fn <= 0.0:
                    continue
                if vn < 0.0:      # 完全非弹性：本步最多把法向速度降到 0，不反弹
                    fn = min(fn, abs(vn) * m / h + m * G)
                self._obj_contact_forces.append((pt, n, fn, li))
                for i in range(3):
                    F[i] += fn * n[i]
                vt = [vr[i] - vn * n[i] for i in range(3)]
                vtl = math.sqrt(sum(x * x for x in vt))
                if vtl > 1e-7:
                    ft = min(o.mu * fn, 3.0 * vtl)
                    for i in range(3):
                        F[i] -= ft * vt[i] / vtl
            # 夹持（未锁定）：法向力 + 滑动摩擦，吊住或滑落
            touch_l = touch_r = False
            for (pt, n, pen, tag, li) in self.obj_contacts():
                if tag == "finger0":
                    touch_l = touch_l or pen > 0
                elif tag == "finger1":
                    touch_r = touch_r or pen > 0
            if touch_l and touch_r:
                Fn = abs(self.tau_motor[3])
                vt = (o.vel[0], o.vel[1], o.vel[2])
                vtl = math.sqrt(sum(x * x for x in vt))
                if vtl > 1e-9:
                    ft = min(2.0 * o.mu * Fn, vtl * m / h * 0.5)
                    for i in range(3):
                        F[i] -= ft * vt[i] / vtl
            for i in range(3):
                o.vel[i] += F[i] / m * h
                o.vel[i] = max(-2.0, min(2.0, o.vel[i]))
            for i in range(3):
                o.pos[i] += o.vel[i] * h
            o.clamp_floor()
        # 位置投影：推出连杆/底座
        for _ in range(2):
            for (pt, n, pen, tag, li) in self.obj_contacts():
                if tag == "table":
                    if o.pos[2] < o.floor():
                        o.pos[2] = o.floor()
                        if o.vel[2] < 0:
                            o.vel[2] = 0.0
                elif pen > 1e-6 and not tag.startswith("finger"):
                    for i in range(3):
                        o.pos[i] += n[i] * pen * 0.8

    def _jac_link(self, pt):
        """铰接在小臂上的任意点的雅可比：先把点写成小臂局部坐标，再对各 q 求导。"""
        P = self.points()
        W, u, n, hx = P["W"], P["u"], P["n"], P["hx"]
        r = [pt[i] - W[i] for i in range(3)]
        s_al = sum(r[i] * u[i] for i in range(3))
        s_be = sum(r[i] * n[i] for i in range(3))
        s_hx = sum(r[i] * hx[i] for i in range(3))

        def pt_at(QQ):
            Pp = self.points(QQ)
            return [Pp["W"][i] + Pp["u"][i] * s_al + Pp["n"][i] * s_be
                    + Pp["hx"][i] * s_hx for i in range(3)]

        h = 1e-5
        J = [[0.0] * 4 for _ in range(3)]
        for c in range(4):
            qp = list(self.q); qp[c] += h
            qm = list(self.q); qm[c] -= h
            a, b = pt_at(qp), pt_at(qm)
            for rr in range(3):
                J[rr][c] = (a[rr] - b[rr]) / (2 * h)
        return J

    def grip_cmd(self, back=0.0006):
        """抓住当前物体所需的夹爪指令：物体宽度 − back（产生适度夹紧力）。"""
        o = self.obj
        w = 2.0 * o.support((0.0, 0.0, 0.0)) if False else None
        if o.shape == "sphere":
            width = 2.0 * o.r
        elif o.shape == "box":
            width = o.d
        else:
            width = 2.0 * o.r
        return max(0.0, min(self.grip_max, width - back))

    def _update_grasp(self):
        o = self.obj
        if not o.on:
            o.grasped = False
            o.grip_force = 0.0
            return
        pens = []
        for (cc, axes, half, li) in self.finger_boxes():
            pt, nn, pen = self._obb_contact(cc, axes, half, o.pos, o.support)
            pens.append(pen)
        jt4 = self.joints[3]
        f4 = jt4.kp * (self.q_cmd[3] - self.q[3]) - jt4.kd * self.qd[3]
        f4 = max(-F_GRIP, min(F_GRIP, f4))
        both = pens[0] > -1.5e-4 and pens[1] > -1.5e-4
        o.grip_force = 2.0 * abs(f4) if both else 0.0
        need = o.mass * G * self.g_scale
        o.slip = bool(both and (o.mu * o.grip_force) < need * 1.02)
        was = o.grasped
        o.grasped = bool(both and not o.slip and f4 < -0.15)   # f4>0 = 张开 → 释放
        if o.grasped and not was:
            mid, u, n, hx = self.jaw_frame()
            r = [o.pos[i] - mid[i] for i in range(3)]
            self._grip_local = (sum(r[i] * u[i] for i in range(3)),
                                sum(r[i] * n[i] for i in range(3)),
                                sum(r[i] * hx[i] for i in range(3)))
        if not o.grasped:
            self._grip_local = None

    # ================================================== 位置级投影
    def project_fingers(self):
        """位置级约束：夹指不得穿入物体（把 q3 顶回去），保证“夹住”而非“夹穿”。"""
        o = self.obj
        if not o.on or o.grasped:
            return
        for _ in range(2):
            best = 0.0
            for (pt, n, pen, tag, li) in self.obj_contacts():
                if tag.startswith("finger") and pen > best:
                    best = pen
            if best < 6e-5:          # 亚微米级数值噪声，不算穿透
                break
            self.q[3] = min(self.joints[3].qmax, self.q[3] + 2.0 * best * 0.95)
            if self.q[3] >= self.joints[3].qmax - 1e-9:
                break

    def project_obj_fingers(self, iters=1):
        """位置级：自由物体不得陷进夹指——按接触法向把物体顶回表面。"""
        o = self.obj
        if not o.on or o.grasped:
            return
        for _ in range(iters):
            moved = False
            for (pt, n, pen, tag, li) in self.obj_contacts():
                if tag.startswith("finger") and pen > 3e-5:
                    for i in range(3):
                        o.pos[i] += n[i] * pen * 0.95
                    moved = True
                    break
            if not moved:
                return

    def project_contacts(self, iters=2):
        """把穿透点沿法向推回表面（最小二乘），保证渲染上永远不穿模。"""
        if not self.contact_on:
            return
        for _ in range(iters):
            cs = [c for c in self.detect_contacts(self.q) if c[2] > 2e-5]
            if not cs:
                return
            for (pt, n, pen, kind) in cs[:4]:
                J = self._point_jac(kind, pt)
                A = [[sum(J[r][k] * J[s][k] for k in range(4)) for s in range(3)]
                     for r in range(3)]
                for r in range(3):
                    A[r][r] += 1e-7
                b = [n[r] * pen for r in range(3)]
                lam = self._solve3(A, b)
                if lam is None:
                    continue
                for j in range(4):
                    self.q[j] += 0.8 * sum(J[r][j] * lam[r] for r in range(3))
        for i, jt in enumerate(self.joints):
            self.q[i] = max(jt.qmin, min(jt.qmax, self.q[i]))

    @staticmethod
    def _solve3(A, b):
        a, b1, c = A[0]
        d, e, f = A[1]
        g, h, i = A[2]
        det = a * (e * i - f * h) - b1 * (d * i - f * g) + c * (d * h - e * g)
        if abs(det) < 1e-12:
            return None
        inv = [[(e * i - f * h) / det, (c * h - b1 * i) / det, (b1 * f - c * e) / det],
               [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
               [(d * h - e * g) / det, (b1 * g - a * h) / det, (a * e - b1 * d) / det]]
        return [sum(inv[r][k] * b[k] for k in range(3)) for r in range(3)]

    # ================================================== 限位
    def limit_torque(self, q, qd):
        tq = [0.0] * 4
        k, c = 3.0e3, 4.0
        for i, jt in enumerate(self.joints):
            if i == 3:
                k, c = 2.0e5, 60.0
            if q[i] < jt.qmin:
                tq[i] += k * (jt.qmin - q[i]) - c * qd[i]
            elif q[i] > jt.qmax:
                tq[i] -= k * (q[i] - jt.qmax) + c * qd[i]
        return tq

    # ================================================== 积分
    def generalized_force(self, q, qd, q_cmd):
        """伺服 + 弹簧 + 接触 + 限位 − 科氏 − 重力 = 广义力（不含关节摩擦）。"""
        C = self.coriolis_vector(q, qd)
        Gv = self.gravity_vector(q)
        tau = self.servo_torques(q, qd, q_cmd)
        ts, _ = self.spring_torque(q)
        tau[1] += ts
        tc = self.contact_forces(q, qd)
        tl = self.limit_torque(q, qd)
        out = [tau[i] + tc[i] + tl[i] - C[i] - Gv[i] for i in range(4)]
        if self.obj.on and self.obj.grasped:
            J = self._jac_link(self.obj.pos)
            Fz = -self.obj.mass * G * self.g_scale
            for j in range(4):
                out[j] += J[2][j] * Fz
        return out

    def acceleration(self, q, qd, q_cmd, free=(True, True)):
        """在 free 指定的自由度子集上求解 M qdd = T。free[0] 对应 J2，free[1] 对应 J3。"""
        M = self.mass_matrix(q)
        T = self.generalized_force(q, qd, q_cmd)
        self.last_torque = T
        qdd = [0.0] * 4
        a11, a12 = M[1][1], M[1][2]
        a21, a22 = M[2][1], M[2][2]
        f2, f3 = free
        if f2 and f3:
            det = a11 * a22 - a12 * a21
            if abs(det) < 1e-20:
                det = 1e-20
            qdd[1] = (a22 * T[1] - a12 * T[2]) / det
            qdd[2] = (-a21 * T[1] + a11 * T[2]) / det
        elif f2:
            qdd[1] = T[1] / a11
        elif f3:
            qdd[2] = T[2] / a22
        qdd[0] = T[0] / M[0][0]
        qdd[3] = T[3] / M[3][3] * 0.15
        return qdd, T

    # ================================================== 步进（含静摩擦状态机）
    def step(self, dt, q_cmd):
        self.q_cmd = list(q_cmd)
        # --- 1. 判定 J2/J3：自由 还是 被静摩擦锁死 ---
        T0 = self.generalized_force(self.q, self.qd, q_cmd)
        free = [not (abs(self.qd[1]) < 0.02 and abs(T0[1]) < self.joints[1].tau_s),
                not (abs(self.qd[2]) < 0.02 and abs(T0[2]) < self.joints[2].tau_s)]
        M = self.mass_matrix(self.q)

        # --- 2. 自由子集积分 + 动摩擦脉冲 ---
        qdd, _ = self.acceleration(self.q, self.qd, q_cmd, free=tuple(free))
        for i in range(4):
            if i in (1, 2) and not free[i - 1]:
                self.qd[i] = 0.0
                continue
            self.qd[i] += qdd[i] * dt
            if i < 3:
                jt = self.joints[i]
                w = self.qd[i]
                fr = (jt.tau_c * math.tanh(w / 0.02) + jt.b * w) * jt.ratio
                dw = min(abs(fr) * dt / max(M[i][i], 1e-9), abs(w))
                self.qd[i] = w - math.copysign(dw, w)
            # 真实舵机有「空载转速」上限：超过就带不动，这里做硬限速
            jt = self.joints[i]
            lim = 1.15 * W_NO_LOAD / jt.ratio if i < 3 else 1.1 * 0.08
            self.qd[i] = max(-lim, min(lim, self.qd[i]))
            self.q[i] += self.qd[i] * dt

        # --- 3. 回差 ---
        for i in range(3):
            beta = self.joints[i].g["backlash"] * math.pi / 180.0
            if beta <= 0:
                self.lash[i] = 0.0
                continue
            s = self.tau_motor[i]
            target = (beta / 2) if s > 1e-5 else (-beta / 2 if s < -1e-5 else self.lash[i])
            self.lash[i] += (target - self.lash[i]) * min(1.0, dt / 0.008)

        # --- 4. 位置级投影：彻底消除可见穿模 ---
        self.project_contacts()
        self.project_fingers()

        # --- 5. 目标物体：接触 / 夹持 / 积分 ---
        self.step_obj(dt, q_cmd)

        if not all(math.isfinite(x) for x in self.q):
            self.reset()
        self.energy = self.total_energy()

    def total_energy(self):
        M = self.mass_matrix(self.q)
        qd = self.qd
        T = 0.5 * sum(qd[i] * M[i][j] * qd[j] for i in range(4) for j in range(4))
        P = self.points(self.q)
        a2, a3 = P["a2"], P["a3"]
        z1 = self.h0 + self.a1 * math.sin(a2)
        z2 = self.h0 + self.L1 * math.sin(a2) + self.a2 * math.sin(a3)
        V = G * self.g_scale * (self.m1 * z1 + self.m2 * z2)
        return T + V

    def reset(self):
        self.q = [0.0, math.radians(40), math.radians(45), 0.0045]
        self.qd = [0.0, 0.0, 0.0, 0.0]
        self.lash = [0.0, 0.0, 0.0, 0.0]
        o = self.obj
        o.pos = [self.stage["x"], self.stage["y"], self.nest_z(o)]
        o.vel = [0.0, 0.0, 0.0]
        o.grasped = False
        o.grip_force = 0.0
        self._grip_local = None

    # ================================================== 逆解
    def ik_grasp(self, obj=None, lift=None, d=None):
        """指间中点对准物体中心：2R 逆解给初值 + 正解不动点迭代。
        lift 默认为 grasp_lift：舵机在夹持载荷下会下垂 ~2 mm，
        预置位同量抬高，真正夹住时指间中点才正对物体中心。"""
        o = obj or self.obj
        lift = self.grasp_lift if lift is None else lift
        ox, oy, oz = o.pos[0], o.pos[1], o.pos[2] + lift
        d = self.jaw_len * 0.55 if d is None else d
        best = None
        for sign in (1.0, -1.0):
            Tx, Ty, Tz = ox - d, oy, oz
            q = None
            for _ in range(10):
                q = self._ik_branch(Tx, Ty, Tz, sign=sign, grip=self.grip_cmd())
                if q is None:
                    break
                P = self.points(q)
                u = P["u"]
                Tx, Ty, Tz = ox - u[0] * d, oy - u[1] * d, oz - u[2] * d
            if q is None:
                continue
            c = self.jaw_center(q)
            err = math.dist(c, (ox, oy, oz))
            if err > 1.2e-3:
                continue
            save = (self.q, self.qd)
            self.q, self.qd = q[:], [0.0] * 4
            cs = self.detect_contacts(q)
            self.q, self.qd = save
            cost = (100.0 if cs else 0.0) + err * 1000.0 + \
                   0.3 * sum(abs(q[i] - save[0][i]) for i in range(3))
            if best is None or cost < best[0]:
                best = (cost, q)
        return None if best is None else best[1]

    def jaw_center(self, q=None):
        P = self.points(q if q is not None else self.q)
        d = self.jaw_len * 0.55
        return [P["T"][i] + P["u"][i] * d for i in range(3)]

    def _ik_branch(self, x, y, z, sign=1.0, grip=None):
        """单分支 2R 逆解（sign=+1 肘上 / -1 肘下），只做几何，不查碰撞。"""
        t1 = math.atan2(y, x)
        R = math.hypot(x, y)
        zz = z - self.h0
        L1, L2e = self.L1, self.L2 + self.L3
        if R > L1 + L2e or R < max(0.0, abs(L1 - L2e)):
            return None
        c3 = (R * R + zz * zz - L1 * L1 - L2e * L2e) / (2 * L1 * L2e)
        if c3 > 1.0 or c3 < -1.0:
            return None
        a3 = sign * math.acos(c3)
        a2 = math.atan2(zz, R) - math.atan2(L2e * math.sin(a3), L1 + L2e * math.cos(a3))
        q = [t1, a2, a3, grip if grip is not None else self.q[3]]
        for i, jt in enumerate(self.joints):
            if i < 3 and not (jt.qmin <= q[i] <= jt.qmax):
                return None
        return q

    def ik(self, x, y, z, grip=None, check_collision=True, near=None):
        """x,y,z 单位 m。返回 4 维 q 或 None。

        near: 给定时按"离 near 最近"选分支（肘上/肘下）。伺服/路径规划必须传上一拍
        的指令角，否则分支会按物理角（有下垂滞后）来回翻，表现为腕点跳动振荡。
        """
        t1 = math.atan2(y, x)
        R = math.hypot(x, y)
        zz = z - self.h0
        L1, L2e = self.L1, self.L2 + self.L3
        if R > L1 + L2e or R < max(0.0, abs(L1 - L2e)):
            return None
        c3 = (R * R + zz * zz - L1 * L1 - L2e * L2e) / (2 * L1 * L2e)
        if c3 > 1.0 or c3 < -1.0:
            return None
        t3 = math.acos(c3)
        cand = []
        for sg in (1.0, -1.0):          # 肘上 / 肘下两个分支都要试
            a3 = sg * t3
            a2 = math.atan2(zz, R) - math.atan2(L2e * math.sin(a3), L1 + L2e * math.cos(a3))
            q = [t1, a2, a3, grip if grip is not None else self.q[3]]
            ok = True
            for i, jt in enumerate(self.joints):
                if i < 3 and not (jt.qmin <= q[i] <= jt.qmax):
                    ok = False
            if ok:
                cand.append(q)
        if not cand:
            return None
        ref = near if near is not None else self.q
        if not check_collision:
            # 取离参考姿态最近的解，路径连续、动画自然
            cand.sort(key=lambda q: sum(abs(q[i] - ref[i]) for i in range(3)))
            return cand[0]
        save = (self.q, self.qd)
        good = []
        for q in cand:
            self.q = q[:]
            self.qd = [0.0] * 4
            if not self.detect_contacts(q):
                good.append(q)
        self.q, self.qd = save
        if not good:
            return None
        good.sort(key=lambda q: sum(abs(q[i] - ref[i]) for i in range(3)))
        return good[0]
