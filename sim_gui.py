"""
sim_gui.py — 机械臂刚体动力学仿真工作台 (v4.1)
==============================================
纯标准库 + tkinter：无 numpy / matplotlib 依赖，Windows / Linux 直接跑。

· 真刚体动力学：M(q)、G(q)、C(q,q̇) 解析；舵机扭矩-转速限制；静/动摩擦；回差
· 自建 3D 渲染（透视投影 + 画家算法），不存在 mplot3d 的假穿模
· 胶囊体碰撞 + 位置级投影：真实接触、可见零穿透
· 扭簧 / 拉簧重力补偿，实时张力与长度
· 臂形 / 材料 / 传动比 / 构造参数化
· 鼠标：左键拖目标、右键轨道、滚轮缩放
"""
from __future__ import annotations

import math
import time
import tkinter as tk
from collections import deque

from arm_core import Arm, MATERIALS, GEARBOX, TAU_STALL
from arm_scene import build_scene
from render3d import Camera, build_draw_ops, add, mul

# ---------------------------------------------------------------- 主题
BG      = "#0e1116"
PANEL   = "#151922"
CARD    = "#1a1f29"
CARD2   = "#232a36"
FG      = "#d9dfe9"
MUT     = "#8b97ab"
DIM     = "#5b6577"
ACC     = "#4da3ff"
OK      = "#3ddc97"
WARN    = "#ffb454"
BAD     = "#ff5c5c"
LINE    = "#2a3140"

FONT   = ("Microsoft YaHei UI", 9)
FONT_S = ("Microsoft YaHei UI", 8)
FONT_B = ("Microsoft YaHei UI", 10, "bold")
FONT_M = ("Consolas", 9)

DT = 5e-4
FPS_CAP = 60
PHYS_BUDGET = 0.010      # 一帧留给物理的时间上限（秒）


# ---------------------------------------------------------------- 自绘控件
class Section(tk.Frame):
    def __init__(self, master, title, open_=True):
        super().__init__(master, bg=CARD)
        self.on = open_
        head = tk.Frame(self, bg=CARD)
        head.pack(fill="x")
        self.arrow = tk.Label(head, text="▾" if open_ else "▸", bg=CARD, fg=DIM,
                              font=FONT_S, width=2, cursor="hand2")
        self.arrow.pack(side="left", padx=(6, 0), pady=7)
        self.title = tk.Label(head, text=title, bg=CARD, fg=FG, font=FONT_B,
                              anchor="w", cursor="hand2")
        self.title.pack(side="left", fill="x", expand=True)
        for w in (head, self.arrow, self.title):
            w.bind("<Button-1>", self.toggle)
        self.body = tk.Frame(self, bg=CARD)
        if open_:
            self.body.pack(fill="x", padx=12, pady=(0, 10))
        self.pack(fill="x", padx=10, pady=4)

    def toggle(self, _=None):
        self.on = not self.on
        if self.on:
            self.body.pack(fill="x", padx=12, pady=(0, 10))
            self.arrow.config(text="▾")
        else:
            self.body.pack_forget()
            self.arrow.config(text="▸")


class Slider(tk.Frame):
    """自绘滑块：轨道 + 填充 + 圆钮 + 右侧数值。"""

    H = 22

    def __init__(self, master, lo, hi, var, fmt="{:.1f}", cb=None):
        super().__init__(master, bg=CARD, height=self.H)
        self.lo, self.hi, self.var = lo, hi, var
        self.fmt, self.cb = fmt, cb
        self.c = tk.Canvas(self, bg=CARD, height=self.H, highlightthickness=0)
        self.c.pack(fill="x", expand=True)
        self.c.bind("<Button-1>", self._press)
        self.c.bind("<B1-Motion>", self._press)
        self.c.bind("<Configure>", lambda e: self._draw())
        self.var.trace_add("write", lambda *a: self._draw())

    def _draw(self):
        c = self.c
        c.delete("all")
        w = c.winfo_width()
        if w < 40:
            return
        pad = 8
        x0, x1 = pad, w - 74
        y = self.H / 2
        v = max(self.lo, min(self.hi, self.var.get()))
        t = (v - self.lo) / ((self.hi - self.lo) or 1)
        xk = x0 + (x1 - x0) * t
        c.create_line(x0, y, x1, y, fill="#2c3442", width=4, capstyle="round")
        if t > 0.002:
            c.create_line(x0, y, xk, y, fill=ACC, width=4, capstyle="round")
        c.create_oval(xk - 6, y - 6, xk + 6, y + 6, fill="#e9eef7",
                      outline=ACC, width=2)
        c.create_text(w - 2, y, text=self.fmt.format(v), anchor="e",
                      fill=FG, font=FONT_M)

    def _press(self, ev):
        w = self.c.winfo_width()
        pad = 8
        t = (ev.x - pad) / max(1, (w - 74 - pad))
        t = max(0.0, min(1.0, t))
        self.var.set(self.lo + t * (self.hi - self.lo))
        if self.cb:
            self.cb()


class Row(tk.Frame):
    """标签 + 可编辑数值 + 滑块。"""

    def __init__(self, master, label, var, lo, hi, fmt="{:.1f}", unit="", cb=None):
        super().__init__(master, bg=CARD)
        self.pack(fill="x", pady=(6, 0))
        head = tk.Frame(self, bg=CARD)
        head.pack(fill="x")
        tk.Label(head, text=label, bg=CARD, fg=MUT, font=FONT_S,
                 anchor="w").pack(side="left")
        self.ent = tk.Entry(head, bg=CARD2, fg=FG, font=FONT_M, width=8,
                            relief="flat", insertbackground=ACC, justify="right",
                            highlightthickness=0, bd=0)
        self.ent.pack(side="right", ipady=2, padx=(4, 0))
        self.ent.insert(0, fmt.format(var.get()))
        self.ent.bind("<Return>", self._commit)
        self.ent.bind("<FocusOut>", self._commit)
        if unit:
            tk.Label(head, text=unit, bg=CARD, fg=DIM,
                     font=FONT_S).pack(side="right", padx=(0, 2))
        self.fmt, self.unit, self.var, self.cb = fmt, unit, var, cb
        self.sl = Slider(self, lo, hi, var, fmt, self._changed)
        self.sl.pack(fill="x", pady=(1, 0))
        self.var.trace_add("write", lambda *a: self._sync_entry())

    def _changed(self):
        if self.cb:
            self.cb()

    def _sync_entry(self):
        self.ent.delete(0, "end")
        self.ent.insert(0, self.fmt.format(self.var.get()))

    def _commit(self, _=None):
        try:
            v = float(self.ent.get())
        except ValueError:
            self._sync_entry()
            return
        self.var.set(max(self.sl.lo, min(self.sl.hi, v)))
        if self.cb:
            self.cb()


class Select(tk.Frame):
    """深色下拉框。"""

    def __init__(self, master, label, values, var, cb=None):
        super().__init__(master, bg=CARD)
        self.pack(fill="x", pady=(6, 0))
        tk.Label(self, text=label, bg=CARD, fg=MUT, font=FONT_S,
                 anchor="w").pack(side="left")
        self.mb = tk.Menubutton(self, textvariable=var, bg=CARD2, fg=FG,
                                font=FONT_S, relief="flat", bd=0,
                                activebackground=CARD2, activeforeground=FG,
                                padx=8, pady=3, indicatoron=False,
                                highlightthickness=0, width=14, anchor="e")
        m = tk.Menu(self.mb, tearoff=0, bg=CARD2, fg=FG, bd=0,
                    activebackground=ACC, activeforeground="#0b0e13",
                    font=FONT_S)
        for v in values:
            m.add_command(label=v, command=lambda v=v: self._pick(v, cb))
        self.mb.config(menu=m)
        self.mb.pack(side="right")

    def _pick(self, v, cb):
        self.mb.config(text=v)
        if cb:
            cb(v)


class Toggle(tk.Frame):
    def __init__(self, master, label, var, cb=None):
        super().__init__(master, bg=CARD)
        self.pack(fill="x", pady=(6, 0))
        self.var, self.cb = var, cb
        tk.Label(self, text=label, bg=CARD, fg=MUT, font=FONT_S,
                 anchor="w").pack(side="left")
        self.b = tk.Label(self, text="", bg=CARD2, fg=MUT, font=FONT_S,
                          width=5, pady=2, cursor="hand2")
        self.b.pack(side="right")
        self.b.bind("<Button-1>", self._click)
        self.update_state()

    def _click(self, _=None):
        self.var.set(not self.var.get())
        self.update_state()
        if self.cb:
            self.cb()

    def update_state(self):
        on = bool(self.var.get())
        self.b.config(text="ON" if on else "OFF",
                      bg="#1c3d2f" if on else CARD2,
                      fg=OK if on else DIM)


class Btn(tk.Label):
    def __init__(self, master, text, cmd, bg=CARD2, fg=FG, pad=(12, 5), font=None):
        super().__init__(master, text=text, bg=bg, fg=fg, font=font or FONT_S,
                         padx=pad[0], pady=pad[1], cursor="hand2")
        self.bind("<Button-1>", lambda e: cmd())
        self.bind("<Enter>", lambda e: self.config(bg="#2c3543"))
        self.bind("<Leave>", lambda e: self.config(bg=bg))


class SegButtons(tk.Frame):
    """单行分段选择器（单选）：左标题 + 右侧若干小按钮。"""

    def __init__(self, master, label, items, cur, cb):
        super().__init__(master, bg=CARD)
        self.pack(fill="x", pady=(6, 0))
        self.cb = cb
        self.items, self.btns = items, []
        tk.Label(self, text=label, bg=CARD, fg=MUT, font=FONT_S,
                 anchor="w").pack(side="left")
        box = tk.Frame(self, bg=CARD)
        box.pack(side="right")
        for text, val in items:
            b = tk.Label(box, text=text, bg=CARD2, fg=MUT, font=FONT_S,
                         padx=7, pady=2, cursor="hand2")
            b.pack(side="left", padx=(3, 0))
            b.bind("<Button-1>", lambda e, v=val: self._pick(v))
            self.btns.append((b, val))
        self._paint(float(cur))

    def _pick(self, v):
        self._paint(v)
        self.cb(v)

    def _paint(self, cur):
        for b, val in self.btns:
            on = abs(val - cur) < 1e-6
            b.config(bg="#1c3d2f" if on else CARD2, fg=OK if on else MUT)


# ---------------------------------------------------------------- 主程序
class Sim(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("机械臂刚体动力学仿真台 · v4")
        self.geometry("1440x900")
        self.minsize(1180, 760)
        self.configure(bg=BG)
        self.arm = Arm()
        self._ready = False          # 建控件期间不响应物体回调
        self.cam = Camera()
        self.running = True
        self.speed = tk.DoubleVar(value=1.0)
        self.cmd = list(self.arm.q)
        self.t_sim = 0.0
        self.t_wall = time.time()
        self._due = time.time()
        self.hist = deque(maxlen=1200)
        self.fps = 0.0
        self._budget_hit = 0.0
        self._idle = False
        self._idle_n = 0
        self._plot_n = 0
        self._lowfx = True           # 低配：面片不描边（省 500+ 次 Tk 描边调用）
        self._quality = 0.7          # 网格精度：1.0 精细 / 0.7 标准 / 0.55 流畅
        self._items = []
        self._hud_items = []
        self._drag = None
        self._user_cam = False
        self._build_ui()
        self._ready = True
        self._on_obj()
        self.arm.reset()
        self.cmd = list(self.arm.q)
        self.after(30, self.tick)

    # ---------------- 界面骨架
    def _build_ui(self):
        top = tk.Frame(self, bg=PANEL, height=46)
        top.pack(side="top", fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="ARM", bg=PANEL, fg=ACC,
                 font=("Consolas", 13, "bold")).pack(side="left", padx=(16, 2))
        tk.Label(top, text="RIGID BODY SIM", bg=PANEL, fg=DIM,
                 font=("Consolas", 10)).pack(side="left", padx=(0, 14))
        self.lbl_state = tk.Label(top, text="● 仿真中", bg=PANEL, fg=OK, font=FONT_S)
        self.lbl_state.pack(side="left", padx=6)
        self.btn_run = Btn(top, "⏸ 暂停", self.toggle_run, pad=(14, 6))
        self.btn_run.pack(side="right", padx=(6, 14), pady=9)
        Btn(top, "◎ 取景", lambda: (setattr(self, "_user_cam", False), self.fit_view()), pad=(12, 6)).pack(side="right", padx=4, pady=9)
        Btn(top, "↺ 复位", self.do_reset, pad=(12, 6)).pack(side="right", padx=4, pady=9)

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        left = tk.Frame(body, bg=BG, width=336)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        self.pscroll = tk.Canvas(left, bg=BG, highlightthickness=0, width=336)
        vs = tk.Scrollbar(left, orient="vertical", command=self.pscroll.yview,
                          width=8, bg=CARD2, troughcolor=BG, bd=0,
                          activebackground=DIM, relief="flat")
        holder = tk.Frame(self.pscroll, bg=BG)
        holder.bind("<Configure>", lambda e: self.pscroll.configure(
            scrollregion=self.pscroll.bbox("all")))
        self.pscroll.create_window((0, 0), window=holder, anchor="nw", width=328)
        self.pscroll.configure(yscrollcommand=vs.set)
        self.pscroll.pack(side="left", fill="both", expand=True)
        vs.pack(side="right", fill="y")
        self._panel = holder
        self.bind_all("<MouseWheel>", self._wheel_panel)
        self.bind_all("<Button-4>", lambda e: self._wheel_panel(e, 1))
        self.bind_all("<Button-5>", lambda e: self._wheel_panel(e, -1))

        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        bottom = tk.Frame(right, bg=PANEL, height=170)
        bottom.pack(fill="x", side="bottom")
        bottom.pack_propagate(False)
        self.plot = tk.Canvas(bottom, bg=PANEL, highlightthickness=0, height=152)
        self.plot.pack(fill="both", expand=True, padx=10, pady=8)

        self.canvas = tk.Canvas(right, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<Button-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", lambda e: setattr(self, "_drag", None))
        self.canvas.bind("<Button-3>", self.on_rpress)
        self.canvas.bind("<B3-Motion>", self.on_rdrag)
        self.canvas.bind("<MouseWheel>", self.on_wheel)

        self.status = tk.Label(self, text="", bg=PANEL, fg=MUT,
                               font=("Consolas", 9), anchor="w", padx=14, pady=5)
        self.status.pack(side="bottom", fill="x")

        self._build_panel()

    def _wheel_panel(self, ev, direction=0):
        if not direction:
            direction = 1 if getattr(ev, "delta", 0) > 0 else -1
        self.pscroll.yview_scroll(-direction, "units")

    def _on_resize(self, ev):
        if ev.width < 240 or ev.height < 240:
            return
        if not self._user_cam:
            self.fit_view(ev.width, ev.height)
        else:
            self.render()

    # ---------------- 参数面板
    def _build_panel(self):
        p = self._panel
        a = self.arm

        sec = Section(p, "工况 / 目标")
        f = tk.Frame(sec.body, bg=CARD)
        f.pack(fill="x", pady=(2, 2))
        for txt, fn in (("直立", self.pose_up), ("水平", self.pose_level),
                        ("折叠", self.pose_fold), ("拾取", self.pose_pick)):
            Btn(f, txt, fn, pad=(10, 5)).pack(side="left", padx=(0, 5))
        tk.Label(sec.body, text="左键拖物体 / 拖空白旋转 / 滚轮缩放 / Shift 拖 = 升降",
                 bg=CARD, fg=DIM, font=FONT_S, anchor="w", wraplength=252,
                 justify="left").pack(fill="x", pady=(4, 0))

        sec = Section(p, "目标物体")
        self.vShape = tk.StringVar(value="球体")
        Select(sec.body, "形状", ["球体", "长方体", "圆柱"], self.vShape, self._on_obj)
        self.vSize = tk.DoubleVar(value=a.obj.r * 2000)
        self.vHgt = tk.DoubleVar(value=a.obj.h * 1000)
        self.vRho = tk.DoubleVar(value=a.obj.rho)
        self.vOx = tk.DoubleVar(value=a.obj.pos[0] * 1000)
        self.vOz = tk.DoubleVar(value=a.obj.pos[2] * 1000)
        self.vOmu = tk.DoubleVar(value=a.obj.mu)
        Row(sec.body, "球径 / 直径", self.vSize, 4, 30, "{:.1f}", "mm", self._on_obj)
        Row(sec.body, "高度", self.vHgt, 4, 40, "{:.1f}", "mm", self._on_obj)
        Row(sec.body, "密度", self.vRho, 300, 8000, "{:.0f}", "kg/m³", self._on_obj)
        Row(sec.body, "位置 X", self.vOx, -160, 160, "{:.0f}", "mm", self._on_obj)
        Row(sec.body, "位置 Z", self.vOz, 2, 200, "{:.0f}", "mm", self._on_obj)
        Row(sec.body, "摩擦 μ", self.vOmu, 0.10, 1.00, "{:.2f}", "", self._on_obj)
        fb = tk.Frame(sec.body, bg=CARD)
        fb.pack(fill="x", pady=(6, 0))
        Btn(fb, "抓取", self.do_grasp, pad=(11, 5)).pack(side="left", padx=(0, 5))
        Btn(fb, "释放", self.do_release, pad=(11, 5)).pack(side="left", padx=(0, 5))
        Btn(fb, "放到前方", self.do_place, pad=(11, 5)).pack(side="left")
        self.lbl_obj = tk.Label(sec.body, text="", bg=CARD, fg=DIM, font=FONT_S,
                                anchor="w", justify="left")
        self.lbl_obj.pack(fill="x", pady=(6, 0))

        sec = Section(p, "关节指令")
        self.jvars = []
        for i, (nm, lo, hi) in enumerate((("J1 腰转", -150, 150),
                                          ("J2 肩", -40, 100),
                                          ("J3 肘", -95, 140))):
            v = tk.DoubleVar(value=math.degrees(a.q[i]))
            self.jvars.append(v)
            Row(sec.body, nm, v, lo, hi, "{:.1f}", "°", self._on_joint)
        v4 = tk.DoubleVar(value=a.q[3] * 1000)
        self.jvars.append(v4)
        Row(sec.body, "J4 夹爪", v4, 0, 9, "{:.2f}", "mm", self._on_joint)

        sec = Section(p, "臂形 / 材料 / 构造")
        self.vL1 = tk.DoubleVar(value=a.L1 * 1000)
        self.vL2 = tk.DoubleVar(value=a.L2 * 1000)
        self.vL3 = tk.DoubleVar(value=a.L3 * 1000)
        self.vH0 = tk.DoubleVar(value=a.h0 * 1000)
        self.vW = tk.DoubleVar(value=a.stick_w * 1000)
        Row(sec.body, "大臂 L1", self.vL1, 40, 120, "{:.0f}", "mm", self._on_geom)
        Row(sec.body, "小臂 L2", self.vL2, 40, 120, "{:.0f}", "mm", self._on_geom)
        Row(sec.body, "腕伸 L3", self.vL3, 0, 45, "{:.0f}", "mm", self._on_geom)
        Row(sec.body, "肩高 h0", self.vH0, 15, 90, "{:.0f}", "mm", self._on_geom)
        Row(sec.body, "杆宽", self.vW, 4, 20, "{:.1f}", "mm", self._on_geom)
        self.vMat = tk.StringVar(value=a.mat_name)
        Select(sec.body, "材料", list(MATERIALS.keys()), self.vMat, self._on_mat)
        self.lbl_mass = tk.Label(sec.body, text="", bg=CARD, fg=DIM, font=FONT_S,
                                 anchor="w", justify="left")
        self.lbl_mass.pack(fill="x", pady=(6, 0))

        sec = Section(p, "传动 / 回差")
        self.vGear = []
        for i, nm in enumerate(("J1 腰转", "J2 肩", "J3 肘", "J4 夹爪")):
            v = tk.StringVar(value=a.joints[i].gear_name)
            self.vGear.append(v)
            Select(sec.body, nm, list(GEARBOX.keys()), v,
                   lambda val, i=i: self._on_gear(i))
        self.lbl_lash = tk.Label(sec.body, text="", bg=CARD, fg=DIM, font=FONT_S,
                                 anchor="w", justify="left")
        self.lbl_lash.pack(fill="x", pady=(6, 0))

        sec = Section(p, "物理规则")
        self.vG = tk.DoubleVar(value=1.0)
        self.vT = tk.DoubleVar(value=0.0)
        self.vMu = tk.DoubleVar(value=a.mu)
        Row(sec.body, "重力倍数", self.vG, 0, 3, "{:.2f}", "g", self._on_phys)
        Row(sec.body, "温升 ΔT", self.vT, -20, 80, "{:.0f}", "°C", self._on_phys)
        Row(sec.body, "接触摩擦 μ", self.vMu, 0, 0.9, "{:.2f}", "", self._on_phys)
        self.vContact = tk.BooleanVar(value=True)
        Toggle(sec.body, "碰撞检测", self.vContact, self._on_phys)
        self.lbl_phys = tk.Label(sec.body, text="", bg=CARD, fg=DIM, font=FONT_S,
                                 anchor="w", justify="left")
        self.lbl_phys.pack(fill="x", pady=(6, 0))

        sec = Section(p, "重力补偿 · 扭簧")
        self.vSpring = tk.BooleanVar(value=True)
        Toggle(sec.body, "启用扭簧", self.vSpring, self._on_spring)
        self.vK = tk.DoubleVar(value=a.spring_k)
        self.vPre = tk.DoubleVar(value=a.spring_pre)
        Row(sec.body, "刚度 k", self.vK, 0, 20, "{:.1f}", "g·cm/°", self._on_spring)
        Row(sec.body, "预紧角", self.vPre, 0, 90, "{:.0f}", "°", self._on_spring)
        self.lbl_tor = tk.Label(sec.body, text="", bg=CARD, fg=OK, font=FONT_M,
                                anchor="w", justify="left")
        self.lbl_tor.pack(fill="x", pady=(6, 0))

        sec = Section(p, "重力补偿 · 拉簧")
        self.vExt = tk.BooleanVar(value=False)
        Toggle(sec.body, "启用拉簧", self.vExt, self._on_spring)
        self.vEk = tk.DoubleVar(value=a.ext_k)
        self.vEr = tk.DoubleVar(value=a.ext_rest * 1000)
        self.vEa = tk.DoubleVar(value=a.ext_anchor * 1000)
        Row(sec.body, "刚度 k", self.vEk, 0, 20, "{:.1f}", "g/mm", self._on_spring)
        Row(sec.body, "原长", self.vEr, 10, 90, "{:.0f}", "mm", self._on_spring)
        Row(sec.body, "锚点高", self.vEa, -20, 60, "{:.0f}", "mm", self._on_spring)
        self.lbl_ext = tk.Label(sec.body, text="", bg=CARD, fg=WARN, font=FONT_M,
                                anchor="w", justify="left")
        self.lbl_ext.pack(fill="x", pady=(6, 0))

        sec = Section(p, "运行", open_=False)
        Row(sec.body, "时间倍率", self.speed, 0.05, 2.0, "{:.2f}", "×", None)
        self.vEdge = tk.BooleanVar(value=not self._lowfx)
        Toggle(sec.body, "面片描边（关=更流畅）", self.vEdge, self._on_fx)
        SegButtons(sec.body, "网格精度",
                   [("精细", 1.0), ("标准", 0.7), ("流畅", 0.55)],
                   self._quality, self._on_quality)

        self._refresh_labels()

    # ---------------- 回调
    def pose_up(self):    self.set_cmd(0, 78, -18, 4.5)
    def pose_level(self): self.set_cmd(0, 6, 12, 6.0)
    def pose_fold(self):  self.set_cmd(-25, 55, 95, 2.0)
    def pose_pick(self):
        """解算抓取位姿并直接把机械臂置到该预置位（无轨迹规划，避免扫掠撞飞物体）。"""
        q = self.arm.ik_grasp()
        if q is None:
            self.set_cmd(20, -18, 60, 7.5)
            return
        a = self.arm
        a.q = [q[0], q[1], q[2], a.grip_max]
        a.qd = [0.0, 0.0, 0.0, 0.0]
        a.lash = [0.0, 0.0, 0.0, 0.0]
        a._grip_local = None
        for i in range(3):
            self.jvars[i].set(math.degrees(q[i]))
        self.jvars[3].set(a.grip_max * 1000.0)
        self._apply_cmd()
        self._refresh_labels()

    def set_cmd(self, a1, a2, a3, g):
        for v, val in zip(self.jvars, (a1, a2, a3, g)):
            v.set(val)
        self._apply_cmd()

    def _on_fx(self):
        self._lowfx = not bool(self.vEdge.get())
        self._items = []                 # 样式全变，强制重建一次

    def _on_quality(self, v):
        self._quality = float(v)
        self._items = []                 # 面数变化 → 重建


    def _on_joint(self):
        self._apply_cmd()

    def _apply_cmd(self):
        self.cmd = [math.radians(self.jvars[0].get()),
                    math.radians(self.jvars[1].get()),
                    math.radians(self.jvars[2].get()),
                    self.jvars[3].get() / 1000.0]

    def _on_obj(self):
        if not getattr(self, "_ready", False):
            return
        a = self.arm
        o = a.obj
        o.shape = {"球体": "sphere", "长方体": "box", "圆柱": "cyl"}[self.vShape.get()]
        d = self.vSize.get() / 1000.0
        h = self.vHgt.get() / 1000.0
        o.r = max(0.002, d * 0.5)
        o.w = o.d = max(0.003, d)
        o.h = max(0.003, h)
        o.rho = self.vRho.get()
        o.mu = self.vOmu.get()
        o.pos[0] = self.vOx.get() / 1000.0
        o.pos[2] = self.vOz.get() / 1000.0
        o.vel = [0.0, 0.0, 0.0]
        o.grasped = False
        o.clamp_floor()
        self._refresh_labels()

    def do_grasp(self):
        a = self.arm
        self.jvars[3].set(a.grip_cmd() * 1000.0)
        self._apply_cmd()

    def do_release(self):
        self.jvars[3].set(self.arm.joints[3].qmax * 1000.0)
        self._apply_cmd()

    def do_place(self):
        o = self.arm.obj
        o.pos = [0.112, 0.0, o.floor()]
        o.vel = [0.0, 0.0, 0.0]
        o.grasped = False
        self.vOx.set(o.pos[0] * 1000)
        self.vOz.set(o.pos[2] * 1000)
        self._refresh_labels()

    def _on_geom(self):
        a = self.arm
        a.L1 = self.vL1.get() / 1000.0
        a.L2 = self.vL2.get() / 1000.0
        a.L3 = self.vL3.get() / 1000.0
        a.h0 = self.vH0.get() / 1000.0
        a.stick_w = self.vW.get() / 1000.0
        a._update_mass()
        self._refresh_labels()

    def _on_mat(self, val=None):
        self.arm.set_material(val or self.vMat.get())
        self._refresh_labels()

    def _on_gear(self, i):
        self.arm.joints[i].gear_name = self.vGear[i].get()
        self._refresh_labels()

    def _on_phys(self):
        a = self.arm
        a.g_scale = self.vG.get()
        a.dT_c = self.vT.get()
        a.mu = self.vMu.get()
        a.contact_on = self.vContact.get()
        self._refresh_labels()

    def _on_spring(self):
        a = self.arm
        a.spring_on = self.vSpring.get()
        a.spring_k = self.vK.get()
        a.spring_pre = self.vPre.get()
        a.ext_on = self.vExt.get()
        a.ext_k = self.vEk.get()
        a.ext_rest = self.vEr.get() / 1000.0
        a.ext_anchor = self.vEa.get() / 1000.0
        self._update_spring_labels()

    def _refresh_labels(self):
        a = self.arm
        self.lbl_mass.config(
            text=f"大臂 {a.m1*1000:.2f} g    小臂+爪 {a.m2*1000:.2f} g\n"
                 f"合计 {(a.m1+a.m2)*1000:.2f} g    ρ={a.mat['rho']:.0f} kg/m³")
        lash = "  ".join(f"{n}:{a.joints[i].g['backlash']:.1f}°"
                         for i, n in enumerate(("J1", "J2", "J3")))
        self.lbl_lash.config(text="回差  " + lash)
        self.lbl_phys.config(
            text=f"E={a.mat['E']/1e9:.0f} GPa    α={a.mat['alpha']*1e5:+.1f}e-5/K\n"
                 f"伸展 {math.hypot(a.L1, a.L2+a.L3)*1000:.0f} mm   "
                 f"温漂 {(a.L1+a.L2+a.L3)*a.mat['alpha']*self.vT.get()*1000:+.3f} mm")
        self._refresh_obj_label()
        self._update_spring_labels()

    def _refresh_obj_label(self):
        o = self.arm.obj
        gr = o.grasped
        st = "已夹持" if gr else ("落台" if o.pos[2] < o.floor() + 0.002 else "自由")
        txt = (f"m={o.mass*1000:.2f} g   ρ={o.rho:.0f}   μ={o.mu:.2f}\n"
               f"位置 ({o.pos[0]*1000:.1f}, {o.pos[1]*1000:.1f}, {o.pos[2]*1000:.1f}) mm   {st}")
        if gr:
            txt += f"   Fn={o.grip_force:.2f} N"
        self.lbl_obj.config(text=txt, fg=OK if gr else DIM)

    def _update_spring_labels(self):
        a = self.arm
        if a.spring_on:
            _, info = a.spring_torque()
            self.lbl_tor.config(
                text=f"补偿 {info['torsion']*1000:+.2f} mN·m   "
                     f"余量 {(a.spring_pre - math.degrees(a.q[1])):.1f}°")
        else:
            self.lbl_tor.config(text="已关闭")
        if a.ext_on:
            _, info = a.spring_torque()
            self.lbl_ext.config(
                text=f"长 {info['ext_len']*1000:.1f} mm   "
                     f"伸 {info['ext_stretch']*1000:.1f} mm   "
                     f"张力 {info['ext_force']*1000:.1f} mN")
        else:
            self.lbl_ext.config(text="已关闭")

    # ---------------- 交互
    def toggle_run(self):
        self.running = not self.running
        self.btn_run.config(text="⏸ 暂停" if self.running else "▶ 继续")
        self.lbl_state.config(text="● 仿真中" if self.running else "● 已暂停",
                              fg=OK if self.running else WARN)

    def do_reset(self):
        self.arm.reset()
        for i in range(3):
            self.jvars[i].set(math.degrees(self.arm.q[i]))
        self.jvars[3].set(self.arm.q[3] * 1000)
        self._apply_cmd()
        self.hist.clear()

    def fit_view(self, w=None, h=None):
        w = w or self.canvas.winfo_width()
        h = h or self.canvas.winfo_height()
        if w < 60 or h < 60:
            self.after(60, self.fit_view)
            return
        S = build_scene(self.arm, dict(labels=False, eye=self.cam.eye(), fit=True))
        self.cam.fit_points(S.fit_pts, w, h)
        self.render()

    def on_press(self, ev):
        self._pick(ev.x, ev.y, bool(ev.state & 1))

    def on_drag(self, ev):
        if not self._drag:
            return
        if len(self._drag) == 4 and self._drag[2] == "obj":
            self._drag_obj(ev.x, ev.y)
        elif len(self._drag) == 4 and self._drag[2] == "cam":
            x0, y0 = self._drag[0], self._drag[1]
            self._user_cam = True
            self.cam.az = self._drag[3] - (ev.x - x0) * 0.008
            self.cam.el = max(-0.10, min(1.35, self._drag[4] + (ev.y - y0) * 0.006))
            self._drag = (ev.x, ev.y, "cam", self.cam.az, self.cam.el)

    def on_rpress(self, ev):
        self._drag = (ev.x, ev.y, self.cam.az, self.cam.el)

    def on_rdrag(self, ev):
        if not self._drag or len(self._drag) != 4:
            return
        x0, y0, az, el = self._drag
        self._user_cam = True
        self.cam.az = az - (ev.x - x0) * 0.008
        self.cam.el = max(-0.10, min(1.35, el + (ev.y - y0) * 0.006))
        self.render()

    def on_wheel(self, ev):
        self.zoom(1.12 if ev.delta > 0 else 1 / 1.12)

    def zoom(self, k):
        self._user_cam = True
        self.cam.dist = max(0.10, min(1.2, self.cam.dist / k))
        self.render()

    def _obj_px(self):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 60 or h < 60:
            return None
        return self.cam.project(tuple(self.arm.obj.pos), w, h)

    def _pick(self, sx, sy, shift=False):
        q = self._obj_px()
        if q and math.hypot(sx - q[0], sy - q[1]) < 26:
            self._drag = (sx, sy, "obj", shift)
        else:
            self._drag = (sx, sy, "cam", self.cam.az, self.cam.el)

    def _drag_obj(self, sx, sy):
        if not self._drag or self._drag[2] != "obj":
            return
        x0, y0, shift = self._drag[0], self._drag[1], self._drag[3]
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        focal = 0.5 * h / math.tan(self.cam.fov * 0.5)
        e, f, r, u = self.cam.basis()
        k = self.cam.dist / focal
        o = self.arm.obj
        dx, dy = (sx - x0) * k, (sy - y0) * k
        if shift:
            o.pos[2] = max(0.002, o.pos[2] - dy)
        else:
            for i in range(3):
                o.pos[i] += dx * r[i] - dy * u[i]
        o.pos[0] = max(-0.16, min(0.16, o.pos[0]))
        o.pos[1] = max(-0.16, min(0.16, o.pos[1]))
        o.vel = [0.0, 0.0, 0.0]
        o.grasped = False
        o.clamp_floor()
        self._drag = (sx, sy, "obj", shift)
        self.vOx.set(o.pos[0] * 1000)
        self.vOz.set(o.pos[2] * 1000)

    # ---------------- 主循环
    def tick(self):
        now = time.time()
        dt = min(0.05, now - self.t_wall)
        self.t_wall = now
        self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(dt, 1e-3))
        if self.running:
            need = dt * self.speed.get()
            n = int(min(need / DT, 400))
            # 预算控制：物理一帧最多占 PHYS_BUDGET 秒，超了就本帧少跑几步。
            # 否则"步数不够 → 掉帧 → dt 变大 → 步数更多"会正反馈到卡死。
            arm = self.arm
            o = arm.obj
            idle = (max(abs(arm.q[i] - self.cmd[i]) for i in range(4)) < 2e-4
                    and max(abs(v) for v in arm.qd[:3]) < 1e-4
                    and (abs(o.vel[0]) + abs(o.vel[1]) + abs(o.vel[2]) < 2e-3))
            if idle and not self._drag:
                n = 0                       # 已静止平衡：不重复积分
            t0 = time.perf_counter()
            i = 0
            while i < n:
                arm.step(DT, self.cmd)
                i += 1
                if (i & 7) == 0 and time.perf_counter() - t0 > PHYS_BUDGET:
                    break
            self._budget_hit = 0.9 * self._budget_hit + 0.1 * (1.0 if i < n else 0.0)
            self.t_sim += i * DT
            self.hist.append((self.t_sim, arm.tau_motor[1], arm.tau_motor[2],
                              math.degrees(self.cmd[1] - arm.q[1]),
                              math.degrees(self.cmd[2] - arm.q[2])))
            self._idle = (i == 0)
        # 静止时只按 4 Hz 刷新（画面本来就不变），动起来才全速
        if self._idle and not self._drag:
            self._idle_n += 1
            if self._idle_n % 15:
                self.after(240, self.tick)
                return
        else:
            self._idle_n = 0
        self.render()
        self._plot_n += 1
        if self._idle_n == 0 and self._plot_n % 3 == 0:   # 趋势曲线 20 Hz 足够
            self.draw_plot()
        self.update_status()
        self._refresh_obj_label()
        self._pace()

    def _pace(self):
        """按截止时间排下一帧：Windows 上 after(16) 实际会被量化到 ~31 ms，
        所以用累积截止时间算延时，并保证延时 ≥1 ms，避免掉到半速。"""
        self._due += 1.0 / FPS_CAP
        now = time.time()
        if self._due < now - 0.05:        # 落后太多就别追了
            self._due = now
        self.after(max(1, int((self._due - now) * 1000)), self.tick)

    def update_status(self):
        a = self.arm
        P = a.points()
        x, y, z = P["T"]
        o = a.obj
        err = math.dist((x, y, z), tuple(o.pos)) * 1000
        st = "接触" if a.contacts else "自由"
        slow = "  ⏳限流" if self._budget_hit > 0.5 else ""
        self.status.config(
            fg=BAD if a.contacts else MUT,
            text=f"FPS {self.fps:3.0f} | t={self.t_sim:6.2f}s | "
                 f"末端 ({x*1000:6.1f},{y*1000:6.1f},{z*1000:6.1f}) mm | "
                 f"误差 {err:5.2f} mm | J2 {math.degrees(a.q[1]):6.1f}° "
                 f"J3 {math.degrees(a.q[2]):6.1f}° | {st}{slow}")
        self._update_spring_labels()

    # ---------------- 3D
    def render(self):
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        if w < 60 or h < 60:
            return
        # 画布对象复用：一帧 600+ 个面/线，原来每帧全删全建（每个 create_* 都要
        # 走一次 Tk 命令队列，单帧 30–50 ms）。现在同类型对象原地 coords/itemconfig，
        # 只有数量变化时才建/删，实测把画面更新压到几毫秒。
        old = self._items
        n_old = len(old)
        used = 0
        S = build_scene(self.arm, dict(target=None, labels=True, eye=self.cam.eye(),
                                      quality=self._quality))
        for depth, kind, data, c1, c2 in build_draw_ops(S, self.cam, w, h):
            it = None
            style = None
            if used < n_old and old[used][0] == kind:
                it = old[used][1]
                style = old[used][2]
            elif used < n_old:
                c.delete(old[used][1])
                old[used] = None
            # 颜色只在变化时才写：静态零件（底座/台面/网格）一帧省掉一次 Tk 调用
            if kind == "poly":
                flat = [v for p in data for v in p]
                st = (c1, c2 or "")
                if it is None:
                    it = c.create_polygon(flat, fill=c1,
                                          outline=("" if self._lowfx else st[1]),
                                          width=1, joinstyle="round")
                else:
                    c.coords(it, *flat)
                    if st != style:
                        c.itemconfig(it, fill=c1, outline=("" if self._lowfx else st[1]))
            elif kind == "line":
                wd = max(1, int(c2))
                st = (c1, wd)
                if it is None:
                    it = c.create_line(*data, fill=c1, width=wd)
                else:
                    c.coords(it, *data)
                    if st != style:
                        c.itemconfig(it, fill=c1, width=wd)
            elif kind == "dot":
                px, py, rr = data
                pxr = max(2.0, rr / self.cam.dist * 1400)
                box = (px - pxr, py - pxr, px + pxr, py + pxr)
                if it is None:
                    it = c.create_oval(*box, fill=c1, outline="")
                else:
                    c.coords(it, *box)
                    if c1 != style:
                        c.itemconfig(it, fill=c1)
                st = c1
            else:
                st = (c1, c2)
                if it is None:
                    it = c.create_text(*data, text=c1, fill=c2,
                                       font=("Consolas", 8), anchor="n")
                else:
                    c.coords(it, *data)
                    if st != style:
                        c.itemconfig(it, text=c1, fill=c2)
            if used < n_old:
                old[used] = (kind, it, st)
            else:
                old.append((kind, it, st))
            used += 1
        for item in old[used:]:
            if item:
                c.delete(item[1])
        del old[used:]
        self._items = old
        self._hud(w, h)

    def _hud(self, w, h):
        a = self.arm
        c = self.canvas
        # HUD 与场景对象分开存放：场景对象要复用，HUD 每帧重建（十几项，代价可忽略）
        for it in self._hud_items:
            c.delete(it)
        self._hud_items = []
        out = self._hud_items
        x0, y0 = w - 186, 14
        out.append(c.create_rectangle(x0 - 12, y0 - 12, w - 8, y0 + 84,
                                      fill="#12151c", outline=LINE))
        out.append(c.create_text(x0, y0 - 6, text="舵机负载", fill=DIM,
                                 font=FONT_S, anchor="nw"))
        for i in range(4):
            load = abs(a.tau_motor[i]) / TAU_STALL
            yy = y0 + 14 + i * 17
            out.append(c.create_text(x0, yy, text=f"J{i+1}", fill=MUT,
                                     font=("Consolas", 8), anchor="nw"))
            out.append(c.create_rectangle(x0 + 20, yy + 1, x0 + 128, yy + 9,
                                          fill=CARD2, outline=""))
            col = OK if load < 0.6 else (WARN if load < 0.9 else BAD)
            out.append(c.create_rectangle(x0 + 20, yy + 1,
                                          x0 + 20 + 108 * min(1, load), yy + 9,
                                          fill=col, outline=""))
            out.append(c.create_text(x0 + 133, yy - 1,
                                     text=f"{load*100:3.0f}%",
                                     fill=col, font=("Consolas", 8),
                                     anchor="nw"))
        out.append(c.create_text(14, 10, anchor="nw", fill=DIM, font=FONT_S,
                                 text="左键拖物体（Shift=升降）    左键拖空白/右键=旋转    滚轮=缩放"))

    # ---------------- 曲线
    def draw_plot(self):
        c = self.plot
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 80 or not self.hist:
            return
        # 900 条记录里抽 300 条画（趋势图看不出差别，省掉 2/3 的点）
        stp = max(1, len(self.hist) // 300)
        hist = list(self.hist)[::stp]
        L, T, B = 54, 16, 12
        mid = (h - T - B) // 2
        TAUM, ERRM = 0.20, 200.0
        y0a = T + mid                    # 扭矩零线（上半区底部）
        y0b = T + 2 * mid                # 误差零线（下半区底部）

        c.create_text(6, y0a - mid * 0.52, text="扭矩 N·m", fill=DIM, anchor="w",
                      font=("Consolas", 7))
        c.create_text(6, y0b - mid * 0.52, text="误差 °", fill=DIM, anchor="w",
                      font=("Consolas", 7))
        c.create_line(L, y0a, w - 8, y0a, fill="#2a3040")
        c.create_line(L, y0b, w - 8, y0b, fill="#2a3040")
        c.create_line(L, T, L, y0b, fill=LINE)

        t0, t1 = hist[0][0], hist[-1][0]
        span = max(0.8, t1 - t0)

        def X(t):
            return L + (t - t0) / span * (w - L - 12)

        # 堵转线
        ys = y0a - TAU_STALL / TAUM * mid
        c.create_line(L, ys, w - 8, ys, fill="#6d3a3a", dash=(3, 3))
        c.create_text(L + 4, ys + 1, text="堵转 0.176 N·m", fill="#9a5a5a",
                      anchor="nw", font=("Consolas", 7))
        # 零线标注
        c.create_text(L + 4, y0a - 2, text="0", fill="#4a5262", anchor="sw",
                      font=("Consolas", 7))

        for i, col in ((1, "#4da3ff"), (2, "#ff9f5c")):
            pts = []
            for rec in hist:
                v = max(-TAUM, min(TAUM, rec[i]))
                pts += [X(rec[0]), y0a - v / TAUM * mid]
            if len(pts) >= 4:
                c.create_line(*pts, fill=col, width=1)
        for i, col in ((3, "#3ddc97"), (4, "#c58cff")):
            pts = []
            for rec in hist:
                v = max(-ERRM, min(ERRM, rec[i]))
                pts += [X(rec[0]), y0b - v / ERRM * mid]
            if len(pts) >= 4:
                c.create_line(*pts, fill=col, width=1)
        c.create_text(L + 4, y0b - 2, text="0", fill="#4a5262", anchor="sw",
                      font=("Consolas", 7))

        # 图例（右上角，色块+文字）
        lx = w - 190
        for dx, col, txt in ((0, "#4da3ff", "J2 τ"), (46, "#ff9f5c", "J3 τ"),
                             (92, "#3ddc97", "误差")):
            c.create_line(lx + dx, T + 7, lx + dx + 10, T + 7, fill=col, width=2)
            c.create_text(lx + dx + 13, T + 7, text=txt, fill=DIM, anchor="w",
                          font=("Consolas", 7))

def _single_instance():
    """单实例守卫：仿真台是持续吃 CPU 的实时循环，同机开多份会互相抢核。
    用本地端口当锁，第二个实例提示后直接退出（端口随进程消亡自动释放）。"""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 57311))
        s.listen(1)
        return s
    except OSError:
        return None


if __name__ == "__main__":
    _lock = _single_instance()
    if _lock is None:
        print("已有一个仿真台在运行（同一时间只允许一个实例，避免多份实时循环抢算力）。")
        raise SystemExit(0)
    Sim().mainloop()
