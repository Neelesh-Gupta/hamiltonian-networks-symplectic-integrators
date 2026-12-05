"""Leapfrog shears: Euler inflates a patch of states, leapfrog's kick-drift-kick only shears it.

Analytic (harmonic oscillator H = (q^2 + p^2)/2), no data file. Both integrators are linear maps here,
so a 4-vertex square is transformed exactly.
Render (from the repo root): manim render -qm --fps 20 -r 960,540 animations/leapfrog_shears.py LeapfrogShears
"""
import numpy as np
from manim import *

H = 0.3
EULER = np.array([[1.0, H], [-H, 1.0]])         # (q, p) -> (q + h p, p - h q)
KICK = np.array([[1.0, 0.0], [-H / 2, 1.0]])    # p <- p - (h/2) q   (vertical shear)
DRIFT = np.array([[1.0, H], [0.0, 1.0]])        # q <- q + h p       (horizontal shear)
SQUARE = np.array([[0.8, -0.2], [1.2, -0.2], [1.2, 0.2], [0.8, 0.2]])
N_EULER, N_LEAP = 7, 3
BG = "#0f1117"


def shoelace(v: np.ndarray) -> float:
    x, y = v[:, 0], v[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


A0 = shoelace(SQUARE)


class LeapfrogShears(Scene):
    def construct(self):
        self.camera.background_color = BG
        ax = Axes(x_range=[-2, 2, 1], y_range=[-2, 2, 1], x_length=6.6, y_length=6.6,
                  axis_config={"include_tip": False, "color": GREY_D, "stroke_width": 1.5})
        ax.to_edge(LEFT, buff=0.5)
        circle = Circle(radius=ax.c2p(1, 0)[0] - ax.c2p(0, 0)[0], color=GREY_B, stroke_width=2).move_to(ax.c2p(0, 0))
        qlab = MathTex("q", font_size=30, color=GREY_B).next_to(ax.c2p(2, 0), DOWN, buff=0.15)
        plab = MathTex("p", font_size=30, color=GREY_B).next_to(ax.c2p(0, 2), LEFT, buff=0.15)
        orbit_lab = Text("true orbit", font_size=18, color=GREY_B).next_to(ax.c2p(-0.72, 0.72), UL, buff=0.05)

        def poly(v: np.ndarray, color) -> Polygon:
            return Polygon(*[ax.c2p(x, y) for x, y in v], color=color, fill_color=color,
                           fill_opacity=0.55, stroke_width=2.5)

        patch = poly(SQUARE, BLUE)

        def area_now() -> float:
            v = np.array([ax.p2c(p)[:2] for p in patch.get_vertices()])
            return shoelace(v) / A0

        area = always_redraw(lambda: Text(f"area = {area_now():.3f} x", font_size=30,
                                          color=WHITE).move_to(RIGHT * 3.6 + UP * 0.2))

        header_e = Text("explicit Euler, h = 0.3", font_size=34, color=RED).move_to(RIGHT * 3.6 + UP * 3.1)
        formula_e = MathTex(r"z_{n+1} = z_n + h\,f(z_n)", font_size=40).move_to(RIGHT * 3.6 + UP * 2.2)
        det_e = MathTex(r"\det = 1 + h^2 = 1.09", font_size=40, color=RED).move_to(RIGHT * 3.6 + UP * 1.3)
        euler_text = VGroup(header_e, formula_e, det_e)

        header_l = Text("leapfrog, h = 0.3", font_size=34, color=GREEN).move_to(header_e)
        det_l = MathTex(r"\det\begin{bmatrix}1&0\\-\tfrac{h}{2}V''&1\end{bmatrix}"
                        r"= \det\begin{bmatrix}1&h\,T''\\0&1\end{bmatrix} = 1",
                        font_size=32, color=GREEN).move_to(RIGHT * 3.6 + UP * 1.9)
        leap_text = VGroup(header_l, det_l)
        kick_lab = Text("kick: vertical shear", font_size=28, color=YELLOW).move_to(RIGHT * 3.6 + DOWN * 1.0)
        drift_lab = Text("drift: horizontal shear", font_size=28, color=TEAL).move_to(kick_lab)

        self.add(ax, circle, qlab, plab, orbit_lab, patch, area, euler_text)
        self.wait(0.4)

        # Part 1: Euler inflates the patch and spirals off the circle.
        v = SQUARE.copy()
        centres = [ax.c2p(*v.mean(0))]
        trail = VGroup()
        self.add(trail)
        for _ in range(N_EULER):
            v = v @ EULER.T
            centres.append(ax.c2p(*v.mean(0)))
            seg = Line(centres[-2], centres[-1], color=RED, stroke_width=3)
            self.play(Transform(patch, poly(v, BLUE)), Create(seg), run_time=0.4, rate_func=smooth)
            trail.add(seg)
        self.wait(0.6)

        # Switch to leapfrog: fade the inflated patch out and a fresh square in (a morph would pass
        # through smaller shapes and make the area label dip).
        self.remove(area)
        self.play(*[FadeOut(s) for s in trail], FadeOut(patch), FadeOut(euler_text), run_time=0.4)
        patch.become(poly(SQUARE, BLUE))
        self.add(area)
        self.play(FadeIn(patch), FadeIn(leap_text), run_time=0.4)
        v = SQUARE.copy()
        for _ in range(N_LEAP):
            for mat, lab in ((KICK, kick_lab), (DRIFT, drift_lab), (KICK, kick_lab)):
                v = v @ mat.T
                self.add(lab)
                self.play(Transform(patch, poly(v, BLUE)), run_time=0.42, rate_func=smooth)
                self.remove(lab)
        self.add(kick_lab)
        self.wait(0.8)

        # Back to the opening frame: fade (a morph to the square would not preserve area either).
        self.remove(area)
        self.play(FadeOut(leap_text), FadeOut(kick_lab), FadeOut(patch), run_time=0.4)
        patch.become(poly(SQUARE, BLUE))
        self.add(area)
        self.play(FadeIn(patch), FadeIn(euler_text), run_time=0.4)
        self.wait(0.2)
