"""Orbit divergence: the 2x2 grid of {MLP, HNN} x {Euler, leapfrog} racing a ground-truth pendulum.

Data: animation_data/rollouts_2x2.npz and animation_data/phase_space.npz (written by cells 2 and 6 of hamiltonian_networks_symplectic_integrators.py).
Render (from the repo root): manim render -qm --fps 20 -r 960,540 animations/orbit_divergence.py OrbitDivergence
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from manim import *

DATA = Path(__file__).resolve().parents[1] / "animation_data"
R = np.load(DATA / "rollouts_2x2.npz")
PS = np.load(DATA / "phase_space.npz")
REF = R["ref"]
COMBOS = [("MLP_Euler", "MLP + Euler", RED), ("MLP_leapfrog", "MLP + leapfrog", ORANGE),
          ("HNN_Euler", "HNN + Euler", PURPLE), ("HNN_leapfrog", "HNN + leapfrog", GREEN)]
N_STEPS = REF.shape[0] - 1
TRAIL = 60
P_MAX = 3.0
E0 = 0.5 * REF[0, 1] ** 2 + 1 - np.cos(REF[0, 0])


def wrap(q: np.ndarray) -> np.ndarray:
    return (q + np.pi) % (2 * np.pi) - np.pi


def contour_segments(levels: list[float]) -> list[np.ndarray]:
    """Polylines of the true energy contours, extracted once with matplotlib."""
    cs = plt.contour(PS["qq"], PS["pp"], PS["HH"], levels=levels)
    segs = [s for level in cs.allsegs for s in level if len(s) > 3]
    plt.close("all")
    return segs


LEVELS = list(np.linspace(0.1, 4, 14))
SEGS = contour_segments(LEVELS)
SEPARATRIX = contour_segments([2.0])


def energy_ratio(z: np.ndarray) -> float:
    return float((0.5 * z[1] ** 2 + 1 - np.cos(z[0])) / E0)


def fmt_ratio(r: float) -> str:
    return f"{r:.0f}" if r >= 100 else f"{r:.3f}"


class OrbitDivergence(Scene):
    def construct(self):
        self.camera.background_color = "#0f1117"
        step = ValueTracker(0.0)
        show = ValueTracker(1.0)  # opacity of moving parts, used to fade them for the loop seam

        title = MathTex(r"\text{HNN: }\dot z = J\,\nabla_z H_\theta(z)\qquad \text{MLP: }\dot z = f_\theta(z)", font_size=36).to_edge(UP, buff=0.2)
        self.add(title)

        panels = []
        for k, (key, name, color) in enumerate(COMBOS):
            ax = Axes(x_range=[-np.pi, np.pi, np.pi], y_range=[-P_MAX, P_MAX, 1.5], x_length=6.2, y_length=3.15,
                      axis_config={"include_tip": False, "color": GREY_D, "stroke_width": 1.5})
            row, col = divmod(k, 2)
            ax.move_to(np.array([-3.4 + 6.8 * col, 1.45 - 3.55 * row - 0.15, 0]))
            frame = SurroundingRectangle(ax, buff=0.02, color=GREY_D, stroke_width=1)
            contours = VGroup(*[VMobject(stroke_color=GREY_C, stroke_width=1, stroke_opacity=0.45)
                                .set_points_as_corners([ax.c2p(x, y) for x, y in s]) for s in SEGS])
            sep = VGroup(*[DashedVMobject(VMobject().set_points_as_corners([ax.c2p(x, y) for x, y in s]),
                                          num_dashes=40).set_stroke(GREY_B, 1.5, 0.8) for s in SEPARATRIX])
            label = Text(name, font_size=20, color=color, weight=BOLD).next_to(frame.get_corner(UL), DR, buff=0.1)
            label.add_background_rectangle(color="#0f1117", opacity=0.8, buff=0.05)
            qlab = MathTex("q", font_size=22, color=GREY_B).next_to(frame, DOWN, buff=0.04).shift(RIGHT * 2.9)
            plab = MathTex("p", font_size=22, color=GREY_B).next_to(frame, LEFT, buff=0.06).shift(UP * 1.3)
            self.add(frame, contours, sep, label, qlab, plab)
            panels.append((ax, frame, key, color))

        def in_view(z: np.ndarray) -> bool:
            return abs(z[1]) <= P_MAX

        def make_trail(ax, traj, color):
            def build():
                n = int(step.get_value())
                pts = traj[max(0, n - TRAIL): n + 1]
                group = VGroup()
                seg = []
                for z in pts:
                    if not in_view(z):
                        if len(seg) > 1:
                            group.add(VMobject().set_points_as_corners(seg))
                        seg = []
                        continue
                    p = ax.c2p(wrap(z[0]), z[1])
                    if seg and abs(p[0] - seg[-1][0]) > 3.0:  # wrapped across q = +-pi
                        if len(seg) > 1:
                            group.add(VMobject().set_points_as_corners(seg))
                        seg = []
                    seg.append(p)
                if len(seg) > 1:
                    group.add(VMobject().set_points_as_corners(seg))
                return group.set_stroke(color, 3, 0.75 * show.get_value())
            return always_redraw(build)

        def make_dot(ax, traj, color, radius=0.075):
            def build():
                z = traj[int(step.get_value())]
                vis = show.get_value() if in_view(z) else 0.0
                return Dot(ax.c2p(wrap(z[0]), float(np.clip(z[1], -P_MAX, P_MAX))), radius=radius,
                           color=color).set_opacity(vis)
            return always_redraw(build)

        def make_readout(frame, traj, color):
            def build():
                z = traj[int(step.get_value())]
                r = energy_ratio(z)
                # Text (Pango), not MathTex: a new LaTeX compile every frame would take minutes
                txt = Text(f"E/E0 = {fmt_ratio(r)}", font_size=20,
                           color=color if abs(r - 1) > 0.05 else WHITE)
                txt.next_to(frame.get_corner(UR), DL, buff=0.1)
                txt.add_background_rectangle(color="#0f1117", opacity=0.8, buff=0.05)
                return txt
            return always_redraw(build)

        for ax, frame, key, color in panels:
            traj = R[key]
            self.add(make_trail(ax, traj, color), make_dot(ax, REF, WHITE, 0.06), make_dot(ax, traj, color),
                     make_readout(frame, traj, color))

        self.wait(0.6)
        self.play(step.animate.set_value(N_STEPS), run_time=9, rate_func=linear)
        self.wait(1.0)
        self.play(show.animate.set_value(0.0), run_time=0.5)
        step.set_value(0)
        self.play(show.animate.set_value(1.0), run_time=0.5)
