"""sim_env.py — 机械臂仿真台的「训练接口」：图像观测 + 动作指令

把已有的刚体动力学仿真包装成标准的强化学习 / 模仿学习环境，两种用法：

1. 进程内（Python 训练程序直接 import）：
       from sim_env import ArmEnv
       env = ArmEnv()
       obs, info = env.reset(seed=0)
       obs, r, done, trunc, info = env.step([0.0, 0.0, 0.0, 1.0])
       img = obs["image"]        # uint8 (H, W, 3) RGB，或 obs["image_bytes"]

2. 跨进程 / 跨语言（训练程序在别的机器、别的语言）：
       python sim_env.py --serve --port 57312
   TCP 上按行收发 JSON（协议见 README 第 8 节），图像可用 png(base64) 或 raw(base64)。

动作约定（4 维，归一化到 [-1, 1]）：
    a[0], a[1], a[2]   J1 腰转 / J2 肩 / J3 肘
    a[3]               夹爪：-1 = 全开(9 mm)，+1 = 全闭(0 mm)
  action_mode="delta"（默认）：a 是"指令增量"，q_cmd += a * rate * control_dt
  action_mode="abs"          ：a 是"绝对目标"，q_cmd = qmin + (a+1)/2*(qmax-qmin)

为什么 delta 是默认：真机/真实手眼任务里动作几乎都是增量（速度指令），
绝对位置动作在仿真里学到的策略迁到实机时对零点误差极敏感。

观测：
  obs["image"]   uint8 (H,W,3) RGB          —— 有 Pillow 时才有
  obs["vec"]     float32 (N,)               —— 拼好的状态向量（MLP 直接吃）
  obs["state"]   dict                       —— 可读版本（带单位注释）
  info           dict                       —— success/lift/dist/contacts/episode 统计
"""

import argparse
import base64
import io
import json
import math
import random
import socketserver
import sys
import time

from arm_core import Arm

# ------------------------------------------------------------------ 常量
OBS_VEC_KEYS = (
    "q1", "q2", "q3", "grip",            # 关节角 (rad) / 指间开度 (m)
    "qd1", "qd2", "qd3", "grip_v",       # 关节速度 (rad/s) / 开合速度 (m/s)
    "tool_x", "tool_y", "tool_z",        # 指间中点 (m)
    "jaw_x", "jaw_y", "jaw_z",           # 腕部点 (m)
    "obj_x", "obj_y", "obj_z",           # 物体中心 (m)
    "obj_vx", "obj_vy", "obj_vz",        # 物体速度 (m/s)
    "grasped", "grip_force",             # 夹持状态 / 法向力 (N)
    "dist", "lift",                      # 指-物距离 (m) / 抬升高度 (m)
    "t",                                 # 回合内时间 (s)
)


class ArmEnv:
    """机械臂抓取环境。零第三方依赖也能跑（没有 Pillow 就只有状态观测）。"""

    def __init__(self,
                 control_hz=50.0,
                 physics_dt=5e-4,
                 action_mode="delta",
                 joint_rate=90.0,          # deg/s，delta 模式的关节指令速率
                 grip_rate=0.030,          # m/s，夹爪开合速率
                 image=True,
                 image_size=(320, 240),
                 image_quality=0.7,
                 zoom=1.0,
                 max_steps=500,            # 回合上限（控制步）
                 randomize=False,          # 每次 reset 随机化物体形状/尺寸/位置
                 reward="reach_grasp",
                 success_lift=0.030,       # 抬升 30 mm 算成功
                 hover_clear=0.030,        # 起步悬停高度：抓取位正上方多少 mm
                 seed=None):
        self.arm = Arm()
        self.control_hz = float(control_hz)
        self.dt = 1.0 / self.control_hz
        n = max(1, int(round(self.dt / physics_dt)))
        self.substeps = n
        self.physics_dt = self.dt / n          # 让子步数整除，避免时间漂移
        self.action_mode = action_mode
        self.joint_rate = math.radians(joint_rate)
        self.grip_rate = grip_rate
        self.max_steps = int(max_steps)
        self.randomize = randomize
        self.reward_name = reward
        self.success_lift = success_lift
        self.hover_clear = hover_clear
        self.rng = random.Random(seed)

        self.use_image = bool(image)
        self.renderer = None
        if self.use_image:
            try:
                from obs_render import OffscreenRenderer
                self.renderer = OffscreenRenderer(size=image_size, quality=image_quality,
                                                  zoom=zoom)
            except Exception as e:                       # 没装 Pillow / 没字体
                print("[sim_env] 图像观测不可用：%s" % e, file=sys.stderr)
                self.use_image = False

        self.q_cmd = list(self.arm.q)
        self.t = 0.0
        self.steps = 0
        self.episode = 0
        self.ep_return = 0.0
        self._prev_grasped = False
        self._img = None

    # ---------------------------------------------------------------- 空间
    @property
    def action_dim(self):
        return 4

    def action_space(self):
        return dict(kind="Box", shape=[4], low=[-1.0] * 4, high=[1.0] * 4,
                    note="归一化；a[3]: -1 全开 / +1 全闭")

    def observation_space(self):
        d = dict(vec=len(OBS_VEC_KEYS), vec_keys=list(OBS_VEC_KEYS))
        if self.use_image:
            d["image"] = [self.renderer.h, self.renderer.w, 3]
        return d

    # ---------------------------------------------------------------- 回合
    def _hover_pose(self, a):
        """物体正上方、肘下分支的悬停位（夹爪张开），抓不到东西时退回折叠位。"""
        q_g = a.ik_grasp()
        if q_g is not None:
            T = a.points(list(q_g[:3]) + [a.grip_max])["T"]
            # near 给一个肘下参考，避免 ik 选回肘上镜像解（两者是"垂直下探"的死穴）
            near = [q_g[0], q_g[1], q_g[2] + math.radians(25)]
            q_h = a.ik(T[0], T[1], T[2] + self.hover_clear, grip=a.grip_max,
                       check_collision=False, near=near)
            if q_h is not None:
                return q_h
        return [0.0, 0.0, math.radians(69), a.grip_max]

    def teleport(self, q):
        """调试/示范用：把臂直接"搬"到指定关节角（等价于手动摆臂、示教）。

        训练时不要用——它会绕过伺服动力学。存在的意义是复现 GUI 里的"预置位"，
        用来单独验证夹爪接触力学和整条观测/奖励链路。
        """
        a = self.arm
        q = [max(jt.qmin, min(jt.qmax, q[i])) for i, jt in enumerate(a.joints)]
        a.q = list(q)
        a.qd = [0.0] * 4
        a.lash = [0.0] * 4
        a._grip_local = None
        self.q_cmd = list(q)
        a.step(self.physics_dt, a.q)
        return self._obs()

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = random.Random(seed)
        a = self.arm
        o = a.obj

        if self.randomize or (options or {}).get("randomize"):
            self._randomize_object()

        a.reset()
        # 起步位：物体正上方"悬停位"（肘下分支），夹爪张开。
        # 不能用固定的折叠位——折叠位是肘上分支，从它垂直下探会跨分支，
        # IK 解会在两个镜像构型之间跳，臂要么顶住、要么扫过去把物体撞飞。
        q_h = self._hover_pose(a)
        a.q = q_h
        a.qd = [0.0] * 4
        a.lash = [0.0] * 4
        a._grip_local = None
        a.step(self.physics_dt, a.q)          # 一步让内部缓存/接触表同步

        self.q_cmd = list(a.q)
        self.t = 0.0
        self.steps = 0
        self.ep_return = 0.0
        self._prev_grasped = False
        self.episode += 1
        if self.renderer is not None:
            self.renderer.fit(a)              # 每个回合按初始位姿定一次视角
        obs = self._obs()
        return obs, self._info()

    def step(self, action):
        a = self.arm
        act = self._clip_action(action)
        if self.action_mode == "delta":
            for i in range(3):
                self.q_cmd[i] += act[i] * self.joint_rate * self.dt
            # 夹爪：a[3]=+1 收拢（gap→0），-1 张开
            self.q_cmd[3] -= act[3] * self.grip_rate * self.dt
        else:
            for i, jt in enumerate(a.joints):
                self.q_cmd[i] = jt.qmin + (act[i] + 1.0) * 0.5 * (jt.qmax - jt.qmin)
        for i, jt in enumerate(a.joints):
            self.q_cmd[i] = max(jt.qmin, min(jt.qmax, self.q_cmd[i]))

        for _ in range(self.substeps):
            a.step(self.physics_dt, self.q_cmd)

        self.t += self.dt
        self.steps += 1

        rew = self._reward()
        self.ep_return += rew
        info = self._info()
        terminated = bool(info["success"] or info["dropped"])
        truncated = self.steps >= self.max_steps
        self._prev_grasped = a.obj.grasped
        return self._obs(), rew, terminated, truncated, info

    # ---------------------------------------------------------------- 观测
    def _obs(self):
        a = self.arm
        P = a.points()
        tool = a.jaw_center()
        o = a.obj
        dist = math.dist(tool, tuple(o.pos))
        lift = o.pos[2] - a.nest_z(o)
        st = dict(
            q1=a.q[0], q2=a.q[1], q3=a.q[2], grip=a.q[3],
            qd1=a.qd[0], qd2=a.qd[1], qd3=a.qd[2], grip_v=a.qd[3],
            tool_x=tool[0], tool_y=tool[1], tool_z=tool[2],
            jaw_x=P["T"][0], jaw_y=P["T"][1], jaw_z=P["T"][2],
            obj_x=o.pos[0], obj_y=o.pos[1], obj_z=o.pos[2],
            obj_vx=o.vel[0], obj_vy=o.vel[1], obj_vz=o.vel[2],
            grasped=1.0 if o.grasped else 0.0, grip_force=o.grip_force,
            dist=dist, lift=lift, t=self.t,
        )
        obs = {"state": st}
        try:
            import numpy as np
            obs["vec"] = np.array([st[k] for k in OBS_VEC_KEYS], dtype=np.float32)
        except ImportError:
            obs["vec"] = [st[k] for k in OBS_VEC_KEYS]
        if self.renderer is not None:
            from obs_render import to_array
            self._img = self.renderer.frame(a)
            arr = to_array(self._img)
            if isinstance(arr, tuple):
                obs["image_bytes"], obs["image_shape"] = arr
                obs["image"] = None
            else:
                obs["image"] = arr
        return obs

    def _info(self):
        a = self.arm
        o = a.obj
        lift = o.pos[2] - a.nest_z(o)
        success = bool(o.grasped and lift > self.success_lift)
        dropped = bool((not o.on) or (not o.grasped and lift < -0.002)
                       or math.hypot(o.pos[0], o.pos[1]) > 0.20)
        return dict(success=success, dropped=dropped, lift=lift,
                    grasped=bool(o.grasped), grip_force=o.grip_force,
                    dist=math.dist(a.jaw_center(), tuple(o.pos)),
                    contacts=len(a.contacts) if hasattr(a, "contacts") else 0,
                    t=self.t, steps=self.steps,
                    episode=self.episode, ep_return=self.ep_return)

    # ---------------------------------------------------------------- 奖励
    def _reward(self):
        a = self.arm
        o = a.obj
        tool = a.jaw_center()
        d = math.dist(tool, tuple(o.pos))
        lift = o.pos[2] - a.nest_z(o)
        if self.reward_name == "sparse":
            r = 10.0 if (o.grasped and lift > self.success_lift) else 0.0
            return r - 0.01
        # dense：接近 + 夹住 + 抬升，撞台/自碰扣分
        r = -min(1.0, d / 0.05) * 0.5
        if o.grasped:
            r += 1.0
            if not self._prev_grasped:
                r += 5.0                       # 首次夹住的一次性奖励
            r += 3.0 * max(0.0, min(1.0, lift / self.success_lift))
        else:
            r -= 0.1 * min(1.0, abs(a.q[3] - self.q_cmd[3]) / max(1e-6, self.arm.grip_max))
        n_self = sum(1 for c in getattr(a, "contacts", []) if c[3][0] in ("self", "stage", "base"))
        r -= 0.05 * n_self
        return r - 0.002

    # ---------------------------------------------------------------- 工具
    def _clip_action(self, action):
        out = []
        for i in range(4):
            v = float(action[i]) if i < len(action) else 0.0
            if v != v:                              # NaN 兜底，避免污染物理状态
                v = 0.0
            out.append(max(-1.0, min(1.0, v)))
        return out

    def _randomize_object(self):
        """域随机化：形状 / 尺寸 / 密度 / 落点。范围都留在可达且能夹住的区间内。"""
        rng = self.rng
        o = self.arm.obj
        o.shape = rng.choice(["sphere", "box", "cyl"])
        if o.shape == "sphere":
            o.r = rng.uniform(0.0035, 0.0048)
            o.h = 0.0
        elif o.shape == "box":
            o.w = rng.uniform(0.006, 0.0095)
            o.d = rng.uniform(0.006, 0.0095)
            o.h = rng.uniform(0.006, 0.010)
        else:
            o.r = rng.uniform(0.0025, 0.0038)
            o.h = rng.uniform(0.008, 0.012)
        o.rho = rng.uniform(400.0, 1400.0)
        o.mu = rng.uniform(0.5, 0.9)
        st = self.arm.stage
        o.pos = [st["x"] + rng.uniform(-0.002, 0.002),
                 st["y"] + rng.uniform(-0.0008, 0.0008),
                 0.0]
        o.pos[2] = self.arm.nest_z(o)
        o.vel = [0.0, 0.0, 0.0]

    def set_object(self, shape=None, size=None, pos=None, rho=None):
        """手工设物体（训练开始前定型用）。size: 球=r / 盒=(w,d,h) / 柱=(r,h)。"""
        o = self.arm.obj
        if shape:
            o.shape = shape
        if size is not None:
            if o.shape == "sphere":
                o.r = float(size)
            elif o.shape == "box":
                o.w, o.d, o.h = [float(x) for x in size]
            else:
                o.r, o.h = float(size[0]), float(size[1])
        if rho is not None:
            o.rho = float(rho)
        if pos is not None:
            o.pos = [float(pos[0]), float(pos[1]), float(pos[2])]
        else:
            o.pos[2] = self.arm.nest_z(o)
        o.vel = [0.0, 0.0, 0.0]
        o.grasped = False

    def render(self, size=None):
        """取当前帧（PIL Image）。size 不给就用构造时的尺寸。"""
        if self.renderer is None:
            return None
        return self.renderer.frame(self.arm)

    def close(self):
        self.renderer = None


# ------------------------------------------------------------------ Gymnasium 适配
try:                                          # 装了 gymnasium 就自动兼容
    import gymnasium as _gym
    from gymnasium import spaces as _sp

    class GymArmEnv(_gym.Env):
        """`import gymnasium as gym; gym.make("ArmGrasp-v0")` 之外的直接用法：

            env = GymArmEnv(); obs, info = env.reset(seed=0)
        观测用 Dict（image + vec），动作用 Box(-1,1,(4,))。
        """

        metadata = {"render_modes": ["rgb_array"]}

        def __init__(self, **kw):
            super().__init__()
            self.env = ArmEnv(**kw)
            h, w = (self.env.renderer.h, self.env.renderer.w) if self.env.renderer else (0, 0)
            nvec = len(OBS_VEC_KEYS)
            self.observation_space = _sp.Dict({
                "vec": _sp.Box(-1e9, 1e9, (nvec,), dtype="float32"),
                "image": _sp.Box(0, 255, (h, w, 3), dtype="uint8"),
            })
            self.action_space = _sp.Box(-1.0, 1.0, (4,), dtype="float32")

        def reset(self, *, seed=None, options=None):
            obs, info = self.env.reset(seed=seed, options=options)
            return {"vec": obs["vec"], "image": obs.get("image")}, info

        def step(self, action):
            obs, r, term, trunc, info = self.env.step(action)
            return {"vec": obs["vec"], "image": obs.get("image")}, r, term, trunc, info

        def render(self):
            return self.env.render()

        def close(self):
            self.env.close()

except ImportError:                            # 没装 gymnasium：不提供适配类
    GymArmEnv = None


# ------------------------------------------------------------------ JSON 行协议服务
class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        env = self.server.env
        for raw in self.rfile:
            line = raw.decode("utf-8", "ignore").strip()
            if not line:
                continue
            t0 = time.perf_counter()
            try:
                req = json.loads(line)
            except Exception as e:
                self._send(dict(ok=False, error="bad json: %s" % e))
                continue
            try:
                resp = self._dispatch(env, req)
            except Exception as e:
                resp = dict(ok=False, error="%s: %s" % (type(e).__name__, e))
            resp["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            self._send(resp)
            if resp.get("bye"):
                break

    def _send(self, obj):
        self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        self.wfile.flush()

    @staticmethod
    def _pack_obs(env, obs, img_enc="png", want_img=True):
        """观测打包。图像默认 png(base64)（小、慢一点）；img_enc="raw" 更快。"""
        out = dict(obs_state=obs["state"])
        vec = obs.get("vec")
        if vec is not None:
            out["vec"] = vec.tolist() if hasattr(vec, "tolist") else list(vec)
        img = obs.get("image")
        if want_img and env.renderer is not None and img is not None:
            from obs_render import to_array
            pil = env._img
            buf = io.BytesIO()
            if img_enc == "raw":
                arr = to_array(pil)
                out["img"] = base64.b64encode(arr.tobytes()).decode("ascii")
                out["img_enc"] = "raw"
                out["img_shape"] = list(arr.shape)
            else:
                pil.save(buf, format="PNG", compress_level=1)
                out["img"] = base64.b64encode(buf.getvalue()).decode("ascii")
                out["img_enc"] = "png"
                out["img_shape"] = [env.renderer.h, env.renderer.w, 3]
        return out

    def _dispatch(self, env, req):
        cmd = str(req.get("cmd", "")).lower()
        if cmd == "ping":
            return dict(ok=True, pong=True, action_space=env.action_space(),
                        observation_space=env.observation_space())
        if cmd == "reset":
            obs, info = env.reset(seed=req.get("seed"))
            d = self._pack_obs(env, obs, req.get("img_enc", "png"), req.get("img", True))
            d.update(ok=True, info=info)
            return d
        if cmd == "step":
            a = req.get("a") or req.get("action") or [0.0, 0.0, 0.0, 0.0]
            obs, rew, term, trunc, info = env.step(a)
            d = self._pack_obs(env, obs, req.get("img_enc", "png"), req.get("img", True))
            d.update(ok=True, reward=rew, terminated=term, truncated=trunc, info=info)
            return d
        if cmd == "state":
            obs, info = env._obs(), env._info()
            d = self._pack_obs(env, obs, req.get("img_enc", "png"), req.get("img", True))
            d.update(ok=True, info=info)
            return d
        if cmd == "configure":
            for k, v in (req.get("set") or {}).items():
                if k == "object":
                    env.set_object(**v)
                elif hasattr(env, k):
                    setattr(env, k, v)
            env.q_cmd = list(env.arm.q)
            return dict(ok=True, action_space=env.action_space())
        if cmd == "close":
            return dict(ok=True, bye=True)
        return dict(ok=False, error="unknown cmd: %s" % cmd)


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def serve(port=57312, host="127.0.0.1", **kw):
    env = ArmEnv(**kw)
    srv = _Server((host, port), _Handler)
    srv.env = env
    print(f"[sim_env] 训练接口就绪：{host}:{port}  动作 {env.action_dim} 维，"
          f"子步 {env.substeps}×{env.physics_dt * 1000:.2f} ms，"
          f"图像 {'开' if env.renderer else '关'}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


# ------------------------------------------------------------------ 命令行
def _selftest():
    env = ArmEnv(max_steps=40, randomize=True)
    obs, info = env.reset(seed=0)
    print("obs keys:", sorted(obs.keys()))
    if obs.get("image") is not None:
        print("image:", obs["image"].shape, obs["image"].dtype, "均值", obs["image"].mean())
    print("vec:", len(obs["vec"]), OBS_VEC_KEYS[:4], "...")
    t0 = time.perf_counter()
    ep_r, n = 0.0, 0
    for i in range(40):
        a = [0.0, 0.0, 0.0, 1.0]
        obs, r, term, trunc, info = env.step(a)
        ep_r += r
        n += 1
        if term or trunc:
            print(f"  step{i}: 结束 term={term} trunc={trunc} lift={info['lift'] * 1000:.1f} mm")
            break
    dt = time.perf_counter() - t0
    print(f"40 步用时 {dt:.2f} s → {n / dt:.1f} 步/s（含图像）  累计奖励 {ep_r:.2f}")
    print("最后 info:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in info.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="机械臂仿真训练接口")
    ap.add_argument("--serve", action="store_true", help="起 JSON 行协议服务")
    ap.add_argument("--port", type=int, default=57312)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--selftest", action="store_true", help="自检（跑 40 步打印吞吐）")
    ap.add_argument("--hz", type=float, default=50.0, help="控制频率")
    ap.add_argument("--no-image", action="store_true", help="关闭图像观测（纯状态，快很多）")
    ap.add_argument("--img", type=int, nargs=2, default=[320, 240], metavar=("W", "H"))
    ap.add_argument("--randomize", action="store_true", help="每次 reset 域随机化")
    args = ap.parse_args()

    kw = dict(control_hz=args.hz, image=not args.no_image,
              image_size=tuple(args.img), randomize=args.randomize)
    if args.selftest:
        _selftest()
    elif args.serve:
        serve(port=args.port, host=args.host, **kw)
    else:
        ap.print_help()
