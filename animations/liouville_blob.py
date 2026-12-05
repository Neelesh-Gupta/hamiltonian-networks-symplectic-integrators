"""Liouville blob: a square patch of 100 states pushed through the four model/integrator combinations.

Data: animation_data/liouville_blob.npz and animation_data/phase_space.npz (written by cells 2 and 7 of hamiltonian_networks_symplectic_integrators.py).
Render (from the repo root): manim render -qm --fps 20 -r 960,540 animations/liouville_blob.py LiouvilleBlob
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from manim import *

DATA = Path(__file__).resolve().parents[1] / "animation_data"
D = np.load(DATA / "liouville_blob.npz")
PS = np.load(DATA / "phase_space.npz")
N_INT = int(D["n_interior"])
COMBOS = [("MLP_Euler", "MLP + Euler", RED), ("MLP_leapfrog", "MLP + leapfrog", ORANGE),
          ("HNN_Euler", "HNN + Euler", PURPLE), ("HNN_leapfrog", "HNN + leapfrog", GREEN)]
N_FRAMES = D["MLP_Euler_pts"].shape[0]  # 41 snapshots, one every 5 steps
BG = "#0f1117"

cs = plt.contour(PS["qq"], PS["pp"], PS["HH"], levels=list(np.linspace(0.1, 4, 14)))
SEGS = [s for level in cs.allsegs for s in level if len(s) > 3]
plt.close("all")


def interp(arr: np.ndarray, k: float) -> np.ndarray:
    j = int(np.clip(np.floor(k), 0, len(arr) - 2))
    w = float(np.clip(k - j, 0, 1))
    return (1 - w) * arr[j] + w * arr[j + 1]


class LiouvilleBlob(Scene):
    def construct(self):
        self.camera.background_color = BG
        frame_k = ValueTracker(0.0)

        title = MathTex(r"\text{HNN: }\nabla\cdot\dot z = \frac{\partial^2 H_\theta}{\partial q\,\partial p}"
                        r" - \frac{\partial^2 H_\theta}{\partial p\,\partial q}", r"= 0", font_size=36)
        title[1].set_color(GREEN)
        title.to_edge(UP, buff=0.15)
        self.add(title)

        for k, (key, name, color) in enumerate(COMBOS):
            pts_all = D[f"{key}_pts"]
            area_all = D[f"{key}_area"]
            ax = Axes(x_range=[-np.pi, np.pi, np.pi], y_range=[-3, 3, 1.5], x_length=6.2, y_length=3.0,
                      axis_config={"include_tip": False, "color": GREY_D, "stroke_width": 1.5})
            row, col = divmod(k, 2)
            ax.move_to(np.array([-3.4 + 6.8 * col, 1.35 - 3.45 * row - 0.1, 0]))
            box = SurroundingRectangle(ax, buff=0.02, color=GREY_D, stroke_width=1)
            contours = VGroup(*[VMobject(stroke_color=GREY_C, stroke_width=1, stroke_opacity=0.4)
                                .set_points_as_corners([ax.c2p(x, y) for x, y in s]) for s in SEGS])
            start = Polygon(*[ax.c2p(x, y) for x, y in pts_all[0, N_INT::25]], stroke_color=WHITE,
                            stroke_width=1.5, stroke_opacity=0.5, fill_opacity=0)
            label = Text(name, font_size=20, color=color, weight=BOLD).next_to(box.get_corner(UL), DR, buff=0.1)
            label.add_background_rectangle(color=BG, opacity=0.8, buff=0.05)
            self.add(box, contours, start, label)

            def make_blob(ax=ax, pts_all=pts_all, color=color):
                def build():
                    pts = interp(pts_all, frame_k.get_value())
                    pts = np.column_stack([pts[:, 0], np.clip(pts[:, 1], -3, 3)])
                    shape = VMobject(stroke_color=color, stroke_width=2.5, fill_color=color, fill_opacity=0.8)
                    shape.set_points_as_corners([ax.c2p(x, y) for x, y in pts[N_INT::2]] + [ax.c2p(*pts[N_INT])])
                    dots = VGroup(*[Dot(ax.c2p(x, y), radius=0.009, color=BG).set_opacity(0.7)
                                    for x, y in pts[:N_INT]])
                    return VGroup(shape, dots)
                return always_redraw(build)

            def make_area(box=box, area_all=area_all, color=color):
                def build():
                    step = frame_k.get_value() * 5  # snapshots are every 5 steps; areas are per step
                    a = float(np.interp(step, np.arange(len(area_all)), area_all))
                    txt = Text(f"area = {a:.3f} x initial", font_size=18,
                               color=WHITE if abs(a - 1) < 0.005 else color)
                    txt.next_to(box.get_corner(UR), DL, buff=0.1)
                    return txt.add_background_rectangle(color=BG, opacity=0.8, buff=0.05)
                return always_redraw(build)

            self.add(make_blob(), make_area())

        self.wait(0.5)
        self.play(frame_k.animate.set_value(N_FRAMES - 1), run_time=8, rate_func=linear)
        self.wait(1.0)
        self.play(frame_k.animate.set_value(0), run_time=1.0, rate_func=smooth)
        self.wait(0.2)
