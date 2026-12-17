# ARBS · 开源机械臂刚体动力学仿真台

**Arm Rigid-Body Simulator** — a physics-first playtest bench for manipulation policies.

[![Python](https://img.shields.io/badge/python-3.8%2B-3776ab?logo=python&logoColor=white)](#快速开始)
[![Dependencies](https://img.shields.io/badge/runtime-zero%20third--party-brightgreen)](#依赖)
[![Renderer](https://img.shields.io/badge/3D%20renderer-hand--written-blueviolet)](#为什么不是又一个运动学动画)
[![LOC](https://img.shields.io/badge/python-3.9k%20lines-informational)](#目录结构)
[![Platform](https://img.shields.io/badge/Windows%20%26%20Linux-tested-success)](#快速开始)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

ARBS 是开源机械臂动力学仿真前端，可以通过简单的接口操作接入神经网络、类器官平台等的训练与测试场景。

它是一套纯 Python 的 4 自由度桌面机械臂刚体动力学仿真台：解析式动力学内核 + 自写 3D 渲染器 + 可视化调试工作台 + 机器可读的观测/动作接口。整机模型对着一台用雪糕棒、3D 打印件和 SG90 舵机搭出来的真机建，尺寸、质量、传动比、回差、摩擦都能改，改完立刻在物理里看后果。

![ARBS 工作台](docs/img/hero.png)
*四自由度桌面臂 + 托叉式料座 + 木球。画面由 ARBS 自己的画家算法渲染器生成——没有 OpenGL，也没有 matplotlib。*

> **定位说明（请先读这一段）**
> 现阶段，大多数模型的物理交互与规划能力尚不足以接受如此高信息量的训练。本项目更多是为以后的具身智能训练探索方案——把「真机上的物理事实」先固化成可复现、可观测、可被证伪的训练环境，而不是宣称现在就能训出能用的策略。如果你要找的是「开箱即用的抓取 SOTA」，这里没有；如果你要找的是「一个愿意把穿透量、下垂量、失败案例都打印出来的试验台」，这里是。

---

## 目录

- [它解决什么问题](#它解决什么问题)
- [为什么不是又一个运动学动画](#为什么不是又一个运动学动画)
- [硬件模型](#硬件模型)
- [物理规则（全部可调）](#物理规则全部可调)
- [可视化工作台](#可视化工作台)
- [训练接口](#训练接口) ← 核心
- [快速开始](#快速开始)
- [自检与基准](#自检与基准)
- [目录结构](#目录结构)
- [已知边界](#已知边界)
- [English](#english)

---

## 它解决什么问题

在真机上训一个抓取策略，贵、慢、还会摔件；而只做运动学动画的仿真器又会骗人——它不穿模是因为没做过碰撞检测，它不抖是因为连杆没有质量。ARBS 想做的是中间那层：**足够便宜能跑上千个回合，足够真能暴露真机上会翻车的地方。**

四件事被做实：

1. **解析式刚体动力学**，不是关键帧插值。质量矩阵 `M(q)`、重力项 `G(q)`、科氏/离心项 `C(q,q̇)` 全部由连杆几何与材料密度现算。
2. **真碰撞与接触力学**，不是画家算法的排序效果。连杆是胶囊体、夹指是 OBB、目标是球/盒/圆柱，穿透量按刚度换成法向力，再用位置级投影把残余穿透顶回去。
3. **执行器的不完美**：舵机的扭矩-转速下降特性、静摩擦锁死、库仑摩擦、每级传动的回差、材料的热伸缩误差——这些才是仿真里真正卡住策略的东西。
4. **机器可读的接口**：25 维状态 + 320×240 图像 + 4 维动作，进程内 `import` 或跨进程 JSON/TCP 两种接法。

## 为什么不是又一个运动学动画

| 常见做法 | ARBS 的做法 |
|---|---|
| 用 `matplotlib` 画 3D，靠 z-order 排序 | 自写渲染器：相机标架、透视投影、背面剔除、按深度排序的画家算法（`render3d.py`，415 行） |
| 关节角插值当作"物理" | 力矩驱动：`M(q)q̈ + C(q,q̇) + G(q) = τ_servo − τ_friction − τ_spring`，5e-4 s 步长积分 |
| 连杆互相穿过但看不出来 | 胶囊-胶囊、胶囊-OBB、OBB-支撑函数，全部真检测，穿透表进自检输出 |
| 夹爪当理想点 | 齿条夹爪 0–9 mm 行程、10.5 mm 长夹指、法向力求和后作用于合力点（否则会在腕部凭空造出力偶） |
| 舵机当理想位置伺服 | SG90 堵转 0.176 N·m、空载 10.47 rad/s，扭矩随转速线性下降，超载即饱和 |

## 硬件模型

模型不是凭空捏的，它对应一台真实存在的桌面机械臂（新购标准件约 27 元，整机预算 ≤ 40 元）：

| 项 | 参数 |
|---|---|
| 自由度 | J1 腰转 ±150°，J2 肩 −40°~100°，J3 肘 −95°~140°，J4 夹爪 0–9 mm |
| 连杆 | 大臂 L1 = 70 mm，小臂 L2 = 70 mm，腕伸 L3 = 20 mm，肩高 h0 = 30 mm |
| 杆件 | 雪糕棒截面 10 × 2 mm（杆宽 4–20 mm 可调，质量与惯量随之重算） |
| 夹爪 | 齿条+齿轮直线夹爪，夹指 10.5 × 4.8 × 1.6 mm，单指堵转 25 N（合计 50 N） |
| 舵机 | SG90 ×4：堵转 0.176 N·m，空载 10.47 rad/s，转子惯量 2e-7 kg·m² |
| 承载 | 水平伸展 140 mm 处，堵转扭矩只撑得住 ≈1.26 N（≈128 g，不含杆件自重） |
| 工作台 | 桌面 z = 0，托叉式料座（两根 φ1 mm 导轨 + 立柱），取料口高 90 mm |

## 物理规则（全部可调）

所有参数都在 `arm_core.py` 顶部，工作台里对应滑块，改完下一帧就生效。

**环境与执行器**

| 规则 | 默认 | 说明 |
|---|---|---|
| 重力 | 9.81 m/s²，沿 −Z | 可乘 0–3 倍（低重力/超重试验） |
| 接触刚度 | 2500 N/m（夹指 ×8） | 软接触 + 8 N·s/m 阻尼 |
| 对象接触刚度 | 12000 N/m | 物体子步更细，可以更硬 |
| 摩擦 | 库仑 `τc` + 静摩擦 `τs` + 黏性 `b` | 静摩擦用状态机锁死，静止时不抖 |
| 回差 | 每级传动独立 | 换向时先走空程，输出不跟输入 |
| 热伸缩 | 材料线膨胀系数 × ΔT | 改 L1/L2/L3，末端误差直接进曲线 |
| 逼近限流 | 每帧物理预算 10 ms | 算不过来就降帧，不积压 |

**材料库**（密度 / 弹性模量 / 线膨胀系数）

| 材料 | ρ (kg/m³) | E (GPa) | α (1/K) |
|---|---|---|---|
| 桦木雪糕棒 | 650 | 10 | 5.0e-5 |
| PLA 3D 打印 | 1240 | 3.5 | 7.0e-5 |
| 铝合金 6061 | 2700 | 69 | 2.3e-5 |
| 碳纤维板 | 1600 | 150 | −0.5e-5 |

**传动 / 回差**（每个关节可独立选）

| 传动 | 减速比 | 回差 | 效率 |
|---|---|---|---|
| 直驱 1:1 | 1.0 | 0.0° | 0.92 |
| 皮带 2:1 | 2.0 | 0.5° | 0.88 |
| 齿轮 3:1 | 3.0 | 1.0° | 0.85 |
| 蜗杆 5:1 | 5.0 | 0.3° | 0.60 |

**重力补偿**：两种弹簧都在物理里真算，不是视觉装饰。
扭簧（`k` g·cm/° + 预紧角）挂在肩关节，拉簧（`k` g/mm + 原长 + 锚点高）在臂与底座之间——工作台实时显示当前张力与长度，调对了能把 J2 的静差压到 1 mm 内。

## 可视化工作台

![抓取并抬升](docs/img/grasp.png)
*同一个回合的后半段：球被夹住并抬升 30 mm，料座空出。*

```bash
python sim_gui.py        # 单实例：端口 57311 被占会直接退出，避免遗留进程吃满 CPU
```

| 操作 | 效果 |
|---|---|
| 左键拖物体 | 直接搬目标物体 |
| 左键拖空白 | 旋转视角 |
| 滚轮 | 缩放 |
| Shift + 拖 | 升降视角 |
| `直立 / 水平 / 折叠 / 拾取` | 四个预置位；`拾取` 会解算抓取位姿后**直接置位**（无轨迹规划，见[已知边界](#已知边界)） |
| `抓取 / 释放 / 放到前方` | 夹爪动作与搬运 |
| `↺ 复位` | 回到初始状态 |

左侧面板九段：`工况/目标` → `目标物体`（形状/尺寸/密度/位置/摩擦）→ `关节指令`（J1–J4）→ `臂形/材料/构造`（L1/L2/L3/h0/杆宽/材料）→ `传动/回差`（逐关节）→ `物理规则`（重力倍数/温升/接触摩擦/碰撞开关）→ `重力补偿·扭簧` → `重力补偿·拉簧` → `运行`（时间倍率/描边/网格精度三档）。

底部两条曲线：上为 J2/J3 扭矩（虚线是堵转 0.176 N·m），下为末端误差——调参时看这两条比看画面有用。

## 训练接口

### 依赖

- 必需：Python 3.8+（在 3.12 上实测）、`tkinter`（标准发行版自带）
- 可选：`Pillow` — 只有需要**图像观测**时才装；`numpy` — 有则 `obs["vec"]` 返回 `float32` 数组，没有则返回等长 list
- 不需要：torch、gym、OpenGL、matplotlib。GUI、物理、渲染全部零第三方依赖

### 方式一：进程内（最快）

```python
import sim_env

env = sim_env.ArmEnv(
    image=True, image_size=(320, 240),   # 关掉图像可快约 1.7 倍
    control_hz=50.0,
    action_mode="delta",                 # 或 "abs"（绝对关节角）
    randomize=False,                     # True：每次 reset 随机形状/尺寸/密度/摩擦/落点
    reward="reach_grasp",                # 或 "sparse"
    max_steps=500,
)
obs, info = env.reset(seed=0)

done = False
while not done:
    action = policy(obs)                 # 4 维，各分量 [-1, 1]
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

`obs` 是 dict：`obs["vec"]`（25 维）、`obs["image"]`（uint8 `(240, 320, 3)`）、`obs["state"]`（同 25 项带名字的 dict，打日志用）。
装了 `gymnasium` 时可直接包一层：`gym_env = sim_env.GymArmEnv(env)`，得到 Dict 观测 + `Box(-1, 1, (4,))` 动作。

### 方式二：跨进程（训练程序不在 Python 里，或要放另一台机器）

```bash
python sim_env.py --serve --port 57312 [--hz 50] [--no-image] [--img 320 240] [--randomize]
```

TCP 上一行一个 JSON，请求/应答严格一一对应：

| 请求 | 应答字段 |
|---|---|
| `{"cmd":"ping"}` | `ok, pong, action_space, observation_space`（含 `vec_keys`，用它对齐列序，别硬编码） |
| `{"cmd":"reset","seed":7}` | `obs_state, vec, img, img_enc, img_shape, info` |
| `{"cmd":"step","a":[0,0.3,0,1]}` | 同上 + `reward, terminated, truncated` |
| `{"cmd":"state"}` | 只读观测，不推进物理 |
| `{"cmd":"configure","set":{"reward":"sparse","max_steps":200}}` | `ok` |
| `{"cmd":"close"}` | `ok, bye` |

每条应答都带 `ms`，可以直接进训练日志。图像默认 `img_enc="png"`（base64，320×240 约 7–10 KB），要更快就传 `"img_enc":"raw"`（原始字节 + `img_shape`），或请求里写 `"img":false` 单步跳过。

最小客户端：

```python
import json, socket

s = socket.create_connection(("127.0.0.1", 57312))
f = s.makefile("rwb")

def call(obj):
    f.write((json.dumps(obj) + "\n").encode()); f.flush()
    return json.loads(f.readline().decode())

call({"cmd": "reset", "seed": 0})
while True:
    r = call({"cmd": "step", "a": [0.0, 0.3, 0.0, 1.0]})
    if r["terminated"] or r["truncated"]:
        break
call({"cmd": "close"})
```

### 观测（25 维，顺序固定）

| # | 键 | 单位 | 含义 |
|---|---|---|---|
| 1–4 | `q1 q2 q3 grip` | rad / m | 三个关节角 + 指间开度 |
| 5–8 | `qd1 qd2 qd3 grip_v` | rad/s / m/s | 对应速度 |
| 9–11 | `tool_x tool_y tool_z` | m | 指间中点（工具的 TCP） |
| 12–14 | `jaw_x jaw_y jaw_z` | m | 腕点 |
| 15–17 | `obj_x obj_y obj_z` | m | 物体中心 |
| 18–20 | `obj_vx obj_vy obj_vz` | m/s | 物体速度 |
| 21 | `grasped` | 0/1 | 是否夹住 |
| 22 | `grip_force` | N | 夹持法向力合计 |
| 23 | `dist` | m | 指间中点 ↔ 物体中心距离 |
| 24 | `lift` | m | 相对料座高度的抬升量 |
| 25 | `t` | s | 回合内时间 |

图像用固定相机：回合开始时按初始位姿取一次景（`renderer.fit()`），之后相机不动。这是刻意的——相机跟着臂走会让观测分布随策略漂移，学出来的东西迁不到真机。

![观测帧](docs/img/observation.png)
*三张真实的 320×240 观测帧：悬停 → 夹住（球变绿）→ 抬升 30 mm。策略看到的就是这个。*

### 动作

| 维度 | 含义 |
|---|---|
| `a[0..2]` | J1/J2/J3 的**指令增量**：`q_cmd += a · 90°/s · dt` |
| `a[3]` | 夹爪：`-1` 全开（9 mm），`+1` 全闭（0 mm），中间值为速度 |

默认给增量而不是绝对位置，是因为真机上位置指令对零点误差极其敏感，增量（速度）指令才是实际下发的东西。`action_mode="abs"` 时 `a` 被映射到各关节的 `[qmin, qmax]`。

### 奖励与终止

密集奖励（`reward="reach_grasp"`）：

$$
r = -0.5\min\!\left(1, \frac{d}{50\,\text{mm}}\right) + \mathbf{1}[\text{grasped}]\left(1 + 5\mathbf{1}[\text{first}] + 3\min\!\left(1, \frac{\text{lift}}{30\,\text{mm}}\right)\right) - 0.1\,\mathbf{1}[\lnot\text{grasped}]\min\!\left(1, \frac{|q_4 - q_{4,\text{cmd}}|}{9\,\text{mm}}\right) - 0.05 n_{\text{self}} - 0.002
$$

- 夹爪项只在**未夹住**时生效，罚的是「指令已收、实际没跟上」的跟随差——空爪抢收会一路漏分
- 成功：`grasped` 且 `lift > 30 mm`
- 掉落：物体离台、未夹住却下沉 > 2 mm，或离底座水平距离 > 200 mm
- 终止：`success or dropped`；截断：`steps >= max_steps`
- `reward="sparse"`：成功 +10，其余 0（每步 −0.01）

### 一个回合长什么样

![回合过程](docs/img/rollout.png)
*示范回合每 5 个控制步取一帧：到位 → 收爪 → 抬升。每一帧都是策略真实收到的观测。*

### 吞吐（单进程，i5 级本机）

同机对比才有意义；换机器上下浮动 30% 很正常。`python sim_env.py --selftest` 会在你自己的机器上重测一遍。

| 场景 | 单步 | 折合 |
|---|---|---|
| 进程内，带 320×240 图像 | 15.6 ms | **64 步/s** |
| 进程内，`image=False` | 9.4 ms | **106 步/s** |
| TCP 往返，带 PNG 图像 | 20.7 ms | 48 步/s |

瓶颈在离屏渲染（一次约 6–7 ms，且大头是固定的深度排序开销，不是像素数——把观测降到 224×224 只省约 1 ms）。冲吞吐就关图像用 25 维向量；做视觉策略再开图。

## 快速开始

```bash
git clone https://github.com/sereaph/ARBS.git
cd ARBS
python test_physics.py            # 无界面自检：三种目标形状全流程 + 杆宽几何
python sim_env.py --selftest      # 训练接口自检：观测/动作/奖励形状 + 吞吐
python train_demo.py --policy all # 随机 / 线性 / 示范 三种策略各跑一回合
python sim_gui.py                 # 起可视化工作台
```

Windows 商店版 Python 自带 tkinter，可直接 `python sim_gui.py`；用虚拟环境时把解释器路径写全即可。

## 自检与基准

`test_physics.py` 会完整跑球 / 长方体 / 圆柱三种目标的「接近 → 闭合 → 搬运 → 释放」，输出夹持力与**每一阶段的真实穿透量**：

```
[sphere] 抓取力 3.74 N  夹住 True  搬运 True  z 92.9→93.0→107.3 mm  释放后 False
        最大穿透(mm): {('close','finger'): 0.18, ('carry','obj/stage'): 0.25, ('carry','finger'): 0.18, ('release','finger'): 0.18}
[box]    ...
[cyl]    ...
杆宽滑块 → 大臂实际宽度: [(4.0, 1.33), (10.0, 3.33), (20.0, 6.67)] (mm)
结果: 通过
```

穿透表是这套仿真器最该看的东西：`arm/stage`、`arm/table` 全程为 0——脚本只打印大于 1e-4 mm 的项，所以它们根本不出现在表里；`obj/stage` ≤ 0.5 mm，`finger` ≤ 1.2 mm（释放瞬间最高 4.35 mm，是夹指抽离时的瞬态）。数字不漂亮的地方都写在[已知边界](#已知边界)里，没有藏。

## 目录结构

```
ARBS/
├── arm_core.py        # 动力学内核 1320 行：M(q)/G(q)/C(q,q̇)、舵机、摩擦、回差、弹簧、碰撞、IK
├── render3d.py        # 渲染器 415 行：相机、投影、背面剔除、画家算法、二分取景
├── arm_scene.py       # 场景装配 200 行：桌面/底座/连杆/舵机/夹爪/扭簧/拉簧/料座 → 面片
├── sim_gui.py         # 工作台 1018 行：自绘 Slider/Select/Toggle，参数面板 + 3D 视口 + 曲线
├── obs_render.py      # 离屏渲染 105 行：PIL 画布 → uint8 数组（图像观测）
├── sim_env.py         # 训练接口 543 行：ArmEnv + Gym 适配 + JSON/TCP 服务
├── train_demo.py      # 策略示例 199 行：随机 / 线性骨架 / 示范回合
├── test_physics.py    # 自检 116 行
└── docs/img/          # README 用图
```

合计约 3.9k 行纯 Python，无构建步骤。

## 已知边界

写清楚比藏起来更有用：

1. **没有轨迹规划。** `拾取` 是直接置位，不是无碰路径；从任意位姿摆过去会扫到物体。策略要自己学路径。
2. **料座只有一种高度**（90 mm）。改高度会破坏可达性，托叉两轨之间是唯一取料口。
3. **物体只有 3 自由度平动**，不做完整 6 自由度翻滚；摩擦各向同性。
4. **舵机不是辨识结果**，是按数据手册搭的 PD + 扭矩饱和模型，不是真实舵机位置环的实测曲线。
5. **开环抓取极其脆弱，这是真机的物理事实。** 夹爪张开 9 mm、球径 8 mm，单侧间隙只有 0.5 mm；而这条臂没有重力闭环，腕点会下垂 1–3 mm。实测四种伺服律（关节 P、关节 PI、笛卡尔直线 + 下垂前馈、笛卡尔 PI）都会在最后 10 mm 把球拨飞——所以 `train_demo.py` 里的示范回合用 `env.teleport()` 置位后再走物理，它只用来验证"接触力学 → 奖励 → 图像"整条链路，不是可达轨迹。真要做闭环抓取，请用图像观测 + 视觉伺服或力控，这恰好是策略该学的东西。

## 参与

欢迎 issue / PR。最有价值的三类贡献：

- **新的执行器模型**：步进+同步带、无刷+行星减速、舵机总线位置环的辨识曲线
- **新的任务**：堆叠、插孔、开门、倾倒——只要给出物体几何与目标条件
- **渲染后端**：PIL 位图贴图或 OpenGL 后端的可选加速路径

## 许可

**MIT**，见 [`LICENSE`](LICENSE)。可以商用、可以改、可以闭源分发，改了也不必回馈；唯一要求是保留版权声明，且软件按「现状」提供、不附带担保。

Copyright (c) 2026 sereaph

---

# English

ARBS is an open-source rigid-body dynamics front-end for robot arms. It exposes a simple interface that plugs straight into neural-network training loops, organoid-platform test rigs, and other policy training/evaluation pipelines.

Concretely: a pure-Python, 4-DOF desktop arm simulator with an analytic dynamics core, a hand-written 3D renderer, a visual tuning workbench, and a machine-readable observation/action interface. The model is built against a real arm made of popsicle sticks, printed parts and SG90 servos — link lengths, masses, gear ratios, backlash and friction are all editable, and every edit shows its consequences in physics on the next frame.

> **Scope note — read this first.**
> At this stage, most models' physical interaction and planning abilities are not yet sufficient to absorb training at this level of information density. The project is mainly a way to explore schemes for embodied-intelligence training later on: fix the physical facts of real hardware into a reproducible, observable, falsifiable training environment, rather than claim that a usable policy can be trained today. If you are looking for out-of-the-box grasping SOTA, this is not it. If you want a test bench that is willing to print its own penetration depths, droop and failure cases, it is.

## Why another arm simulator?

Training a grasping policy on hardware is expensive, slow, and breaks things. Purely kinematic animations are worse: they don't clip because nothing is collided, and they don't wobble because links have no mass. ARBS aims at the layer in between — **cheap enough to run thousands of episodes, honest enough to expose what would fail on the bench.**

Four things are taken seriously:

1. **Analytic rigid-body dynamics**, not keyframe interpolation. `M(q)`, `G(q)`, `C(q,q̇)` are computed from link geometry and material density every substep (5e-4 s).
2. **Real collision and contact**, not a z-sorting illusion. Links are capsules, fingers are OBBs, targets are sphere/box/cylinder; penetration becomes a normal force, then a position-level projection pushes the residual out.
3. **Imperfect actuators**: servo torque-speed droop, stiction, Coulomb friction, per-stage backlash, thermal expansion of the links — the things that actually break policies.
4. **A machine-readable interface**: 25-dim state + 320×240 RGB image + 4-dim action, available in-process or over a JSON/TCP socket.

## Hardware model

| Item | Value |
|---|---|
| DOF | J1 yaw ±150°, J2 shoulder −40°–100°, J3 elbow −95°–140°, J4 gripper 0–9 mm |
| Links | upper 70 mm, forearm 70 mm, wrist 20 mm, shoulder height 30 mm |
| Stock | popsicle stick 10 × 2 mm (width adjustable 4–20 mm; mass and inertia recomputed) |
| Gripper | rack-and-pinion, jaws 10.5 × 4.8 × 1.6 mm, 25 N stall per jaw (50 N total) |
| Servos | 4 × SG90: 0.176 N·m stall, 10.47 rad/s no-load, rotor inertia 2e-7 kg·m² |
| Payload | ≈1.26 N (≈128 g) statically at 140 mm reach, excluding link self-weight |

## Physics you can turn

Everything lives at the top of `arm_core.py`, mirrored as sliders in the workbench.

| Rule | Default |
|---|---|
| Gravity | 9.81 m/s², −Z; 0–3× multiplier |
| Contact stiffness | 2500 N/m (fingers ×8), 8 N·s/m damping |
| Object contact | 12000 N/m (objects use finer substeps) |
| Friction | Coulomb + stiction state machine + viscous, per joint |
| Backlash | per gear stage: 0.0° / 0.5° / 1.0° / 0.3° |
| Thermal expansion | α per material × ΔT applied to L1/L2/L3, end-effector error plotted live |

| Material | ρ (kg/m³) | E (GPa) | α (1/K) |
|---|---|---|---|
| Birch stick | 650 | 10 | 5.0e-5 |
| PLA | 1240 | 3.5 | 7.0e-5 |
| Al 6061 | 2700 | 69 | 2.3e-5 |
| CFRP | 1600 | 150 | −0.5e-5 |

| Gearbox | Ratio | Backlash | Efficiency |
|---|---|---|---|
| Direct 1:1 | 1.0 | 0.0° | 0.92 |
| Belt 2:1 | 2.0 | 0.5° | 0.88 |
| Gear 3:1 | 3.0 | 1.0° | 0.85 |
| Worm 5:1 | 5.0 | 0.3° | 0.60 |

Gravity compensation is modelled, not decorative: a torsion spring at the shoulder (`k`, preload) and an extension spring between arm and base (`k`, rest length, anchor height), both reporting live tension and length. Tuned properly they hold J2's static error under 1 mm.

## Workbench

```bash
python sim_gui.py        # single instance: exits if port 57311 is taken
```

Mouse: left-drag the object to move it, left-drag empty space to orbit, wheel to zoom, Shift+drag to pan vertically.
Presets: `upright / level / folded / pick` — `pick` solves the grasp pose and **indexes the arm into it** (no trajectory planning; see [Limitations](#limitations)).
Actions: `grasp / release / place ahead`, plus `reset`.

The left panel has nine sections — operating condition, target object (shape/size/density/pose/friction), joint commands, arm geometry & material, per-joint gearbox, physics rules (gravity multiplier, ΔT, contact friction, collision toggle), torsion spring, extension spring, and runtime (time scale, edge outlines, three mesh-quality presets).
The bottom strip plots J2/J3 torque against the 0.176 N·m stall line, plus end-effector error — during tuning these two curves tell you more than the viewport.

## Training interface

### Dependencies

Mandatory: Python 3.8+ (tested on 3.12) with `tkinter`. Optional: `Pillow` for image observations, `numpy` so `obs["vec"]` comes back as `float32`. No torch, no gym, no OpenGL, no matplotlib — the GUI, physics and renderer are dependency-free.

### In-process

```python
import sim_env

env = sim_env.ArmEnv(image=True, image_size=(320, 240), control_hz=50.0,
                     action_mode="delta", randomize=False,
                     reward="reach_grasp", max_steps=500)
obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(policy(obs))
    done = terminated or truncated
```

`obs["vec"]` is 25-dim, `obs["image"]` is uint8 `(240, 320, 3)`, `obs["state"]` is the same 25 values with names. `sim_env.GymArmEnv(env)` wraps it as a Gymnasium env when gymnasium is installed.

### Over a socket

```bash
python sim_env.py --serve --port 57312 [--hz 50] [--no-image] [--img 320 240] [--randomize]
```

One JSON object per line, strictly request/response:

| Request | Response |
|---|---|
| `{"cmd":"ping"}` | `ok, pong, action_space, observation_space` (contains `vec_keys` — align your columns from it) |
| `{"cmd":"reset","seed":7}` | `obs_state, vec, img, img_enc, img_shape, info` |
| `{"cmd":"step","a":[0,0.3,0,1]}` | as above + `reward, terminated, truncated` |
| `{"cmd":"state"}` | observation only, no physics step |
| `{"cmd":"configure","set":{"reward":"sparse","max_steps":200}}` | `ok` |
| `{"cmd":"close"}` | `ok, bye` |

Every reply carries `ms`. Images default to base64 PNG (~7–10 KB at 320×240); pass `"img_enc":"raw"` for raw bytes plus `img_shape`, or `"img":false` to skip encoding for one step.

### Observation (25 floats, fixed order)

`q1 q2 q3 grip` (rad, m) · `qd1 qd2 qd3 grip_v` (rad/s, m/s) · `tool_xyz` (TCP = jaw centre, m) · `jaw_xyz` (wrist, m) · `obj_xyz` · `obj_vel_xyz` · `grasped` (0/1) · `grip_force` (N) · `dist` (TCP-to-object, m) · `lift` (above nest, m) · `t` (s).

The camera is fixed per episode (`renderer.fit()` at reset). That is deliberate: a camera that follows the arm makes the observation distribution drift with the policy, and policies learned on it do not transfer.

### Action

`a[0..2]` are **incremental** joint commands, `q_cmd += a · 90°/s · dt`; `a[3]` is the gripper, `-1` fully open (9 mm) to `+1` fully closed. Increments (velocity commands) are the default because absolute position commands are brutally sensitive to zero-offset error on real servos. With `action_mode="abs"`, `a` maps onto each joint's `[qmin, qmax]`.

### Reward and termination

Dense reward:

$$
r = -0.5\min\!\left(1, \frac{d}{50\,\text{mm}}\right) + \mathbf{1}[\text{grasped}]\left(1 + 5\mathbf{1}[\text{first}] + 3\min\!\left(1, \frac{\text{lift}}{30\,\text{mm}}\right)\right) - 0.1\,\mathbf{1}[\lnot\text{grasped}]\min\!\left(1, \frac{|q_4 - q_{4,\text{cmd}}|}{9\,\text{mm}}\right) - 0.05 n_{\text{self}} - 0.002
$$

The jaw term only applies while ungrasped: it taxes the tracking gap between commanded and actual opening, so snapping the jaws shut in mid-air keeps leaking reward. Success = grasped and lifted > 30 mm. Dropped = object off the nest, or ungrasped and sunk > 2 mm, or > 200 mm away horizontally. Episodes terminate on either, truncate at `max_steps`. `reward="sparse"` returns +10 on success and −0.01 per step otherwise.

### Throughput (single process, i5-class machine)

Only same-machine comparisons mean much; ±30% across machines is normal. `python sim_env.py --selftest` re-measures it on yours.

| Scenario | Per step | Rate |
|---|---|---|
| In-process, 320×240 image | 15.6 ms | **64 steps/s** |
| In-process, no image | 9.4 ms | **106 steps/s** |
| Over TCP, PNG image | 20.7 ms | 48 steps/s |

Rendering dominates (~6–7 ms/frame), and most of that is fixed depth-sorting overhead rather than pixel count — dropping to 224×224 saves about 1 ms. Train on the 25-dim vector for throughput; switch images on for vision policies.

## Quick start

```bash
git clone https://github.com/sereaph/ARBS.git && cd ARBS
python test_physics.py            # headless regression: three shapes end-to-end
python sim_env.py --selftest      # interface self-test: shapes + throughput
python train_demo.py --policy all # random / linear / scripted demo
python sim_gui.py                 # workbench
```

## Self-check

`test_physics.py` runs approach → close → carry → release for sphere, box and cylinder, and reports the grasp force plus **real penetration per phase**. Arm-vs-nest penetration is 0; object-vs-nest stays under 0.5 mm; finger penetration under 1.2 mm (a 4.35 mm transient on release, as the jaws slide out). Anything less flattering is listed under Limitations rather than hidden.

## Layout

```
arm_core.py     1320 lines   dynamics, servos, friction, backlash, springs, collision, IK
render3d.py      415 lines   camera, projection, backface culling, painter's algorithm
arm_scene.py     200 lines   assemble physics state into mesh faces
sim_gui.py      1018 lines   workbench: custom widgets, 3D viewport, torque/error plots
obs_render.py    105 lines   offscreen PIL rendering for image observations
sim_env.py       543 lines   ArmEnv + Gym adapter + JSON/TCP server
train_demo.py    199 lines   policy examples
test_physics.py  116 lines   headless regression
```

Roughly 3.9k lines of Python, no build step.

## Limitations

1. **No trajectory planning.** `pick` indexes the arm into the grasp pose; it is not a collision-free path, and sweeping from an arbitrary pose will knock the object aside. Learning the approach is the policy's job.
2. **One nest height** (90 mm). Changing it breaks reachability; the gap between the two rails is the only pick window.
3. **Objects are translation-only** (3 DOF), no tumbling; friction is isotropic.
4. **Servos are datasheet models**, not identified from hardware — PD plus torque saturation, not a measured position-loop response.
5. **Open-loop grasping is genuinely fragile, and that is the physical truth here.** The jaws open 9 mm against an 8 mm ball: 0.5 mm clearance per side, while the un-compensated wrist droops 1–3 mm under gravity. Four servo laws were tested (joint P, joint PI, Cartesian line with droop feedforward, Cartesian PI) and all of them flick the ball away in the last 10 mm. The scripted demo therefore uses `env.teleport()` to place the arm and then runs real physics — it validates the contact → reward → image chain, it is not a reachable trajectory. For actual grasping, use the image observation with visual servoing or force control. That is exactly the skill worth learning.

## Contributing

Issues and PRs welcome. Three contributions would help most: new actuator models (stepper + belt, BLDC + planetary, bus-servo position loops), new tasks (stacking, peg-in-hole, door opening), and an optional faster render backend (PIL bitmap or OpenGL) behind the same interface.

## License

**MIT** — see [`LICENSE`](LICENSE). Use it commercially, fork it, ship it closed-source, no obligation to contribute back. The only conditions: keep the copyright notice, and accept that the software comes as-is with no warranty.

Copyright (c) 2026 sereaph
