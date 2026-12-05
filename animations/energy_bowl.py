"""Energy bowl: the learned Port-Hamiltonian energy as a 3D surface; a ball circles at constant height under
J grad H, then spirals to the bottom once the dissipation R = L L^T is switched on.

Data: animation_data/energy_bowl.npz (written by cell 8 of hamiltonian_networks_symplectic_integrators.py).
Render (from the repo root): manim render -qm --fps 20 -r 960,540 animations/energy_bowl.py EnergyBowl
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from manim import *
from scipy.interpolate import RegularGridInterpolator

DATA = Path(__file__).resolve().parents[1] / "animation_data"
D = np.load(DATA / "energy_bowl.npz")
Q_AX, P_AX = D["qq"][0, :], D["pp"][:, 0]
HG = D["H_phnn"]
R = D["R"]
TRAJ = D["phnn_traj"]
Z_MAX = 3.0
H_FN = RegularGridInterpolator((P_AX, Q_AX), HG, bounds_error=False, fill_value=None)
BG = "#0f1117"


def h_at(q: float, p: float) -> float:
    return float(H_FN([[p, q]])[0])


def level_curves(levels: list[float]) -> list[tuple[float, np.ndarray]]:
    cs = plt.contour(Q_AX, P_AX, HG, levels=levels)
    out = [(lv, s) for lv, segs in zip(levels, cs.allsegs) for s in segs if len(s) > 5]
    plt.close("all")
    return out


H_START = h_at(2.0, 0.0)
_loop = max(level_curves([H_START]), key=lambda t: len(t[1]))[1]
_loop = _loop[:-1] if np.allclose(_loop[0], _loop[-1]) else _loop
_loop = np.roll(_loop, -int(np.argmin(np.linalg.norm(_loop - [2.0, 0.0], axis=1))), axis=0)
if _loop[1, 1] > 0:  # at (2, 0) the pendulum falls back: p must decrease first, as in the damped rollout
    _loop = np.concatenate([_loop[:1], _loop[1:][::-1]])
START_LOOP = np.vstack([_loop, _loop[:1]])
DHQ = np.gradient(HG, Q_AX, axis=1)
DHP = np.gradient(HG, P_AX, axis=0)


class EnergyBowl(ThreeDScene):
    def construct(self):
        self.camera.background_color = BG
        self.set_camera_orientation(phi=62 * DEGREES, theta=-55 * DEGREES, zoom=0.95)  # static camera: rotation tripled the GIF size
        ax = ThreeDAxes(x_range=[-np.pi, np.pi, np.pi], y_range=[-3, 3, 1], z_range=[0, Z_MAX, 1],
                        x_length=7.0, y_length=6.0, z_length=3.0,
                        axis_config={"include_tip": False, "color": GREY_D, "stroke_width": 1.5})
        ax.shift(DOWN * 0.4)

        surface = Surface(lambda u, v: ax.c2p(u, v, min(h_at(u, v), Z_MAX)),
                          u_range=[-np.pi, np.pi], v_range=[-3, 3], resolution=(28, 28),
                          fill_opacity=0.45, checkerboard_colors=[BLUE_E, BLUE_E], stroke_width=0.3,
                          stroke_color=BLUE_D)
        curves = VGroup(*[VMobject(stroke_color=GREY_B, stroke_width=1.6, stroke_opacity=0.8)
                          .set_points_as_corners([ax.c2p(x, y, lv + 0.01) for x, y in s])
                          for lv, s in level_curves(list(np.arange(0.25, 2.01, 0.25)))])

        def arrows(dissipative: bool, color) -> VGroup:
            grid_q = np.linspace(-2.8, 2.8, 12)
            grid_p = np.linspace(-2.6, 2.6, 12)
            group = VGroup()
            for q in grid_q:
                for p in grid_p:
                    i, j = np.abs(P_AX - p).argmin(), np.abs(Q_AX - q).argmin()
                    g = np.array([DHQ[i, j], DHP[i, j]])
                    v = np.array([g[1], -g[0]])                  # J grad H
                    if dissipative:
                        v = v - R @ g * 4.0                      # (J - R) grad H, R exaggerated 4x to be visible
                    n = np.linalg.norm(v)
                    if n < 1e-6:
                        continue
                    v = v / n * 0.32
                    group.add(Arrow(ax.c2p(q, p, 0), ax.c2p(q + v[0], p + v[1], 0), buff=0,
                                    stroke_width=2.5, max_tip_length_to_length_ratio=0.35, color=color))
            return group

        cons_arrows = arrows(False, YELLOW)
        diss_arrows = arrows(True, RED_B)

        eq_cons = MathTex(r"\dot z = J\nabla H_\theta \;\Rightarrow\; \dot H_\theta = 0", font_size=40)
        eq_diss = MathTex(r"\dot z = (J - R)\nabla H_\theta,\quad R = LL^\top \succeq 0", font_size=40)
        for eq in (eq_cons, eq_diss):
            eq.to_corner(UL, buff=0.35)
            self.add_fixed_in_frame_mobjects(eq)
        self.remove(eq_diss)

        pos = ValueTracker(0.0)   # phase 1: fraction of the lap; phase 2: index into TRAJ
        mode = {"phase": 1}

        def ball_point() -> np.ndarray:
            if mode["phase"] == 1:
                s = START_LOOP
                k = pos.get_value() * (len(s) - 1)
                j = int(np.clip(np.floor(k), 0, len(s) - 2))
                w = k - j
                q, p = (1 - w) * s[j] + w * s[j + 1]
            else:
                k = pos.get_value()
                j = int(np.clip(np.floor(k), 0, len(TRAJ) - 2))
                w = k - j
                q, p = (1 - w) * TRAJ[j] + w * TRAJ[j + 1]
            return np.array([q, p])

        ball = always_redraw(lambda: Dot3D(ax.c2p(*ball_point(), h_at(*ball_point()) + 0.05), radius=0.11, color=WHITE))

        readout = Text(f"learned H = {H_START:.3f}", font_size=28).to_corner(UR, buff=0.4)
        self.add_fixed_in_frame_mobjects(readout)

        def update_readout(m):
            q, p = ball_point()
            m.become(Text(f"learned H = {h_at(q, p):.3f}", font_size=28).to_corner(UR, buff=0.4))
        readout.add_updater(update_readout)

        self.add(ax, surface, curves, cons_arrows, ball)

        # Phase 1: one lap at constant height under J grad H.
        self.play(pos.animate.set_value(1.0), run_time=4, rate_func=linear)

        # Phase 2: switch on R and spiral down along the learned damped trajectory.
        mode["phase"] = 2
        pos.set_value(0.0)
        self.remove(eq_cons)
        self.add_fixed_in_frame_mobjects(eq_diss)
        self.play(ReplacementTransform(cons_arrows, diss_arrows), run_time=0.6)
        self.play(pos.animate.set_value(len(TRAJ) - 1), run_time=5, rate_func=lambda t: smooth(t) * 0.5 + t * 0.5)
        self.wait(0.6)

        # Back to the opening frame: ball to the rim, conservative arrows and equation.
        mode["phase"] = 1
        pos.set_value(0.0)
        self.remove(eq_diss)
        self.add_fixed_in_frame_mobjects(eq_cons)
        cons_back = arrows(False, YELLOW)
        self.play(ReplacementTransform(diss_arrows, cons_back), run_time=0.6)
