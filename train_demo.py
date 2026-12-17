"""train_demo.py — 训练接口的用法示例（跑通即证明接口语义正确）

三个策略共用同一个 `ArmEnv`：
    RandomPolicy    随机动作（基线，应当失败）
    ScriptedExpert  解析 IK + 关节 P 控制 + 夹爪时序（应当成功）
    LinearPolicy    线性策略骨架（把权重换成你训练出来的即可）

    python train_demo.py                # 三个策略各跑一回合，打印成绩并出图
    python train_demo.py --policy expert --episodes 3
    python train_demo.py --no-image     # 纯状态观测，跑得更快

接自己的模型时只要实现 `act(obs, info) -> [4 个 -1..1 的浮点数]`：
    obs["image"]  uint8 (H,W,3)   —— 视觉策略直接吃
    obs["vec"]    float32 (25,)   —— MLP/线性策略直接吃
"""

import argparse
import math
import os
import random
import time

import sim_env
from obs_render import save_montage

VEC_DIM = len(sim_env.OBS_VEC_KEYS)


class Policy:
    name = "base"

    def reset(self, env):
        pass

    def act(self, obs, info):
        return [0.0, 0.0, 0.0, 0.0]


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed=0, hold=8):
        self.rng = random.Random(seed)
        self.hold = hold
        self.a = [0.0, 0.0, 0.0, 0.0]
        self.n = 0

    def act(self, obs, info):
        if self.n % self.hold == 0:                 # 保持几拍，避免纯白噪声
            self.a = [self.rng.uniform(-1, 1) for _ in range(4)]
        self.n += 1
        return self.a


class PoseDemo(Policy):
    """示范回合：把臂"搬"到抓取位，再用真实动作接口收夹爪、抬升。

    注意这不是一条可达的伺服轨迹。这条 4 自由度臂（肩高 30 mm、臂展 140 mm、
    SG90 无重力闭环）从任意起始位摆到物体正上方时，腕点在重力下的下垂可达 1~3 mm，
    而夹爪张开只有 9 mm、球径 8 mm，单侧间隙 0.5 mm——开环或普通 PID 跟踪都会在
    最后 10 mm 把物体拨飞（本轮实测过 4 种伺服律，全失败）。真实做法是手眼闭环或
    力控，这属于策略要学的东西，不该由"专家脚本"作弊。

    所以这里用 env.teleport() 直接置位（等价于 GUI 里手动摆臂/示教），
    只用来验证：环境接口、奖励、图像观测、夹爪接触力学这条链路通不通。
    """

    name = "expert"

    def __init__(self, kp=1.0, lift=0.032, max_close_steps=40, max_lift_steps=90, dwell=10):
        self.kp = kp
        self.lift = lift
        self.max_close = max_close_steps
        self.max_lift = max_lift_steps
        self.dwell = dwell           # 每段前后的停留拍数，让回合足够长、拼图有过程感
        self.phase = 0
        self.n = 0
        self.q_hold = None
        self.p_tgt = None

    def reset(self, env):
        arm = env.arm
        q_g = arm.ik_grasp()
        self.phase = self.n = 0
        if q_g is None:
            self.q_hold = list(arm.q[:3])
            return
        self.q_hold = list(q_g[:3])
        env.teleport([q_g[0], q_g[1], q_g[2], arm.grip_max])   # 张开着落到抓取位
        w = arm.points(list(q_g[:3]) + [arm.grip_max])["T"]
        self.p_tgt = [w[0], w[1], w[2] + self.lift]

    def _track(self, env, q_d):
        step = env.joint_rate * env.dt
        return [max(-1.0, min(1.0, self.kp * (q_d[i] - env.q_cmd[i]) / step))
                for i in range(3)]

    def act(self, obs, info):
        env = self.env
        self.n += 1
        if self.q_hold is None:
            return [0.0, 0.0, 0.0, 1.0]
        if self.phase == 0:                       # 到位后停留 → 收夹爪
            if self.n < self.dwell:
                return self._track(env, self.q_hold) + [-1.0]
            if info["grasped"] or self.n > self.dwell + self.max_close:
                self.phase, self.n = 1, 0
            return self._track(env, self.q_hold) + [1.0]
        if self.phase == 1:                       # 抬升
            p = env.arm.points()["T"]
            d = [self.p_tgt[i] - p[i] for i in range(3)]
            dist = math.sqrt(sum(x * x for x in d))
            if dist < 1.0e-3 or self.n > self.max_lift:
                self.phase, self.n = 2, 0
            q = env.arm.ik(p[0] + d[0], p[1] + d[1], p[2] + d[2], grip=env.arm.grip_max,
                           check_collision=False, near=env.q_cmd[:3])
            if q is not None:
                self.q_hold = list(q[:3])
            return self._track(env, self.q_hold) + [1.0]
        return self._track(env, self.q_hold) + [1.0]


class LinearPolicy(Policy):
    """线性策略骨架：a = clip(W·vec + b)。W 随便初始化，换成训练好的权重即可。"""
    name = "linear"

    def __init__(self, seed=0):
        rng = random.Random(seed)
        self.W = [[rng.uniform(-0.02, 0.02) for _ in range(VEC_DIM)] for _ in range(4)]
        self.b = [0.0, 0.0, 0.0, 0.0]

    def act(self, obs, info):
        v = obs["vec"]
        return [max(-1.0, min(1.0, sum(w * x for w, x in zip(row, v)) + bb))
                for row, bb in zip(self.W, self.b)]


def run_episode(env, policy, seed=0, snap_every=0, max_steps=None):
    obs, info = env.reset(seed=seed)
    policy.reset(env)
    policy.env = env                     # 专家策略要读内部指令状态
    frames, total, n = [], 0.0, 0
    limit = max_steps or env.max_steps
    for _ in range(limit):
        a = policy.act(obs, info)
        obs, r, term, trunc, info = env.step(a)
        total += r
        n += 1
        if snap_every and (n % snap_every == 0):
            frames.append(env._img)
        if term or trunc:
            break
    return dict(ret=total, steps=n, success=info["success"], lift=info["lift"],
                grasped=info["grasped"], force=info["grip_force"], frames=frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="all", choices=["all", "random", "expert", "linear"])
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--img", type=int, nargs=2, default=[320, 240])
    ap.add_argument("--out", default="_env_rollout.png")
    args = ap.parse_args()

    env = sim_env.ArmEnv(image=not args.no_image, image_size=tuple(args.img),
                         max_steps=260, image_quality=0.7)
    print(f"动作空间 {env.action_space()}")
    print(f"观测空间 {env.observation_space()}")
    print(f"控制 {env.control_hz:.0f} Hz，每步 {env.substeps} 个子步 × {env.physics_dt * 1000:.2f} ms\n")

    makers = dict(random=RandomPolicy, expert=PoseDemo, linear=LinearPolicy)
    todo = list(makers) if args.policy == "all" else [args.policy]
    best_frames = []

    for name in todo:
        for ep in range(args.episodes):
            env.close()
            env.__init__(image=not args.no_image, image_size=tuple(args.img),
                         max_steps=260)
            pol = makers[name]()
            t0 = time.perf_counter()
            res = run_episode(env, pol, seed=ep, snap_every=12 if name == "expert" else 0)
            wall = time.perf_counter() - t0
            print(f"[{name:7s} ep{ep}] 奖励 {res['ret']:7.2f}  步数 {res['steps']:3d}  "
                  f"成功 {res['success']}  夹住 {res['grasped']}  "
                  f"抬升 {res['lift'] * 1000:5.1f} mm  力 {res['force']:.2f} N  "
                  f"| {res['steps'] / wall:5.1f} 步/s")
            if res["frames"]:
                best_frames = res["frames"]

    if best_frames:
        path = save_montage(best_frames[:12], args.out, cols=4)
        print(f"\n回合过程图（每 12 个控制步取一帧）：{os.path.abspath(path)}")
    env.close()


if __name__ == "__main__":
    main()
