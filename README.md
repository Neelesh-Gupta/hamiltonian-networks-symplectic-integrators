# Hamiltonian neural networks and symplectic integrators: keeping a learned pendulum's energy in check

This experiment trains small neural networks to predict how a swinging pendulum moves, then runs each one forward for thousands of steps to see whether the pendulum keeps its energy. A plain neural network learns the motion almost perfectly one step at a time, yet its simulated pendulum gains energy until it spins over the top. The code shows that the energy only stays under control when two things are done together: the network predicts an energy instead of a velocity (a Hamiltonian neural network), and the simulation steps forward with a method that respects the same geometry (the leapfrog integrator).

## What the code does

1. Simulates a real, frictionless pendulum very accurately, to have a ground truth.
2. Shows that even the exact pendulum gains energy when it is stepped forward with the simple Euler method, and that the leapfrog method does not.
3. Trains two networks on the same noisy data: a plain MLP that predicts velocities, and a Hamiltonian neural network (HNN) that predicts one energy number.
4. Runs every combination of network (MLP or HNN) and stepping method (Euler or leapfrog), for up to 10,000 steps, and measures energy and phase-space area.
5. Adds friction, and trains a Port-Hamiltonian network whose energy can only go down.

## Blog post

[Why Neural Networks Break Conservation of Energy: Hamiltonian Networks and Symplectic Integrators Build It In Twice](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/hamiltonian-networks-symplectic-integrators/)

## Words used here

| Term | Meaning |
|---|---|
| q, p | The pendulum's angle and momentum. Together they are the "state". |
| Phase space | A flat plot with q on one axis and p on the other. Each state is one point; each motion is a curve. |
| H, energy | The total energy, H = p²/2 + (1 − cos q). For a frictionless pendulum it should never change. |
| Separatrix | The energy level H = 2. Below it the pendulum swings; above it, it spins over the top. |
| MLP | A plain neural network. Here it maps (q, p) straight to the velocity (dq/dt, dp/dt). |
| HNN | Hamiltonian neural network. It outputs one number, a learned energy H_θ, and gets the velocity by turning its gradient 90 degrees (J∇H_θ). |
| Port-Hamiltonian network (PHNN) | An HNN with an added learned friction matrix R = LLᵀ, so its energy can only decrease. |
| Euler | The simplest way to step forward: move along the current velocity for one time step. |
| Leapfrog | A step in three parts (kick, drift, kick). It is "symplectic": it keeps phase-space area fixed. |
| DOP853 | A very accurate SciPy solver, used only to make the ground truth. |
| h | The time step, 0.1 in most of the code. |

## How it works

![Three pipelines side by side: the MLP, the HNN and the Port-Hamiltonian network](results/mlp-vs-hnn.png)

*Diagram (illustration, not data). The MLP (top) maps a state straight to a velocity, and nothing stops that velocity from creating energy. The HNN (middle) outputs one energy value, takes its gradient and turns it 90 degrees, which keeps its learned energy constant. The Port-Hamiltonian network (bottom) adds learned friction, so its energy can only fall.*

![A pendulum next to its state as one point in phase space](results/phase-space-primer.png)

*Diagram (illustration, with energy curves computed from the formula for H). Left: the pendulum at angle q with momentum p. Right: the same state as a black dot in phase space. Blue loops are ordinary swings, the dashed orange curve is the separatrix, and green curves are spinning over the top. The violet arrow is the direction the state moves (along its energy curve); the red arrow points straight uphill in energy.*

![Four simulations of the same pendulum running side by side](results/orbit-divergence.gif)

*Animation of measured rollouts (1,000 steps). Each panel runs one network with one stepping method; the white dot is the true pendulum. Both Euler runs spiral outward and go over the top. MLP + leapfrog keeps its energy close at this stage but falls behind in timing. Only HNN + leapfrog stays on the true orbit.*

## What each part of the code does

The main code is `hamiltonian_networks_symplectic_integrators.py` (the same cells as the notebook). All printed numbers below come from `results/hamiltonian_networks_symplectic_integrators_outputs.txt`, from one run on a CPU.

### Part 1: setup

Pins package versions, fixes the random seeds and uses 64-bit floats so that rounding errors stay far below the energy errors being measured.

**Result:** `torch 2.13.0+cpu | numpy 2.3.3 | device=cpu | dtype=float64`

### Part 2: the true pendulum

Simulates three real orbits (a small swing, a swing that almost reaches the top, and a spin over the top) with the DOP853 solver.

![Three true pendulum orbits on the energy contours](results/pendulum_true_orbits_in_phase_space.png)

*Measured data. Axes: angle q (horizontal) and momentum p (vertical). The grey lines are curves of constant energy. Blue is a gentle swing, orange almost reaches the top, green spins over the top (it leaves the right edge and comes back on the left, since q = π and q = −π are the same angle). Each orbit stays on its own energy curve.*

**Result:** the largest energy drift over 20 time units is between 2.5e-10 and 4.2e-10 for the three orbits.

### Part 3: Euler versus leapfrog on the exact pendulum

Steps the exact pendulum (no network) with Euler and with leapfrog, and measures how much each step stretches phase-space area.

![Euler energy growth and leapfrog energy wobble](results/euler_energy_growth_and_leapfrog_wobble.png)

*Measured data. Left: energy divided by starting energy under Euler, on a log scale, against the step number. It climbs as a straight line, right on the predicted (1 + h²)ⁿ curve (dashed). Right: leapfrog's energy error over time. It rises and falls in a fixed band and does not drift; with half the step size (green) the band is four times narrower.*

**Result:**

| Measurement | Value |
|---|---|
| Euler, small swing, 200 steps: energy ratio | 7.242 (formula predicts 7.316) |
| Euler, 1-radian swing, 1,000 steps: energy ratio | 12.0 (past the separatrix) |
| Leapfrog, largest energy error at h = 0.1 / h = 0.05 | 2.31e-03 / 5.77e-04 (4.00 times smaller) |
| Area change per step at q = 0, 1, 2.5: Euler | 1.010000, 1.005403, 0.991989 |
| Area change per step: leapfrog | 1.000000 |

### Part 4: the plain MLP

Trains an MLP (two hidden layers of 128 units) on 1,000 random states with noisy velocity targets (noise standard deviation 0.05).

**Result:** held-out velocity error (MSE) 1.8e-04; multiplied by h², the error this adds to one step is 1.8e-06. 17,154 parameters. The training loss settles at 2.48e-03, the noise level (0.05² = 2.5e-03).

### Part 5: the Hamiltonian neural network

Trains a separable HNN, H_θ = T_θ(p) + V_θ(q), with one small network for each part, on the same data.

![The HNN's learned potential and kinetic energy](results/hnn_learned_potential_and_kinetic_energy.png)

*Measured data. Left: the learned potential energy V_θ(q) against the true 1 − cos q (dashed). Right: the learned kinetic energy T_θ(p) against the true p²/2 (dashed). The learned curves lie almost on the true ones, although the network only saw noisy velocities.*

**Result:** held-out velocity error 5.0e-05 (3.6 times lower than the MLP); 33,794 parameters. Largest gap from the true formulas: 0.021 for the potential, 0.009 for the kinetic energy.

### Part 6: every network with every stepping method

Runs all four combinations from a 1-radian swing for 1,000 steps, then runs both leapfrog versions for 10,000 steps.

![The four combinations: paths, energy and errors](results/four_model_integrator_rollouts.png)

*Measured data. Top left: the paths in phase space; the black curve is the truth. Top right: true energy over time (log scale). Bottom left: squared distance from the true trajectory. Bottom right: the two leapfrog runs over 10,000 steps (1,000 time units); the MLP's energy error creeps up, then explodes near t = 700, while the HNN's stays in one band.*

**Result (1,000 steps):**

| Network + method | Lowest energy ratio | Highest energy ratio | Mean trajectory error |
|---|---|---|---|
| MLP + Euler | 1.000 | 41954.302 | 2.27e+04 |
| MLP + leapfrog | 0.997 | 1.074 | 1.15e+00 |
| HNN + Euler | 0.005 | 4.753 | 1.73e+02 |
| HNN + leapfrog | 0.998 | 1.025 | 5.45e-02 |

Over 10,000 steps with leapfrog, the largest energy error in the last 1,000 steps is 731852.295 for the MLP and 0.025 for the HNN (the same as in its first 1,000 steps). The HNN's own learned energy stays between 0.9977 and 1.0000 of its starting value; the true energy stays between 0.9981 and 1.0253.

### Part 7: phase-space area (Liouville's theorem)

Pushes a small square of 100 states through each combination for 200 steps and measures the area of the patch. It also measures how much each network's velocity field spreads out or squeezes (its divergence).

![Patch of states after 200 steps for each combination](results/phase_space_area_by_model_and_integrator.png)

*Measured data. In each of the first four panels the faint square is where the states start and the coloured shape is where they end up; the title gives the final area divided by the starting area. The last panel shows the area over time. Only HNN + leapfrog stays at exactly 1.000.*

![Animated patch of states for the four combinations](results/liouville-blob.gif)

*Animation of the same measured runs. Under HNN + leapfrog the patch stretches into a thin curve but keeps its area; under the other three it grows.*

**Result:** area after 200 steps: 2.6223 (MLP + Euler), 1.1593 (MLP + leapfrog), 2.2453 (HNN + Euler), 1.0000 (HNN + leapfrog). Average divergence size: 2.7e-02 for the MLP (largest 2.1e-01), exactly 0 for the HNN.

### Part 8: friction and the Port-Hamiltonian network

Trains a plain HNN and a Port-Hamiltonian network on a pendulum with friction (strength 0.1), then runs both forward with RK4.

![Damped pendulum: HNN versus Port-Hamiltonian network](results/damped_pendulum_hnn_vs_port_hamiltonian.png)

*Measured data. Left: true energy over time. The plain HNN (purple) cannot lose energy and stays at its starting level; the Port-Hamiltonian network (green) follows the true decay (black). Right: the same runs in phase space; the true and Port-Hamiltonian paths spiral in to the resting point, the HNN keeps circling.*

![The learned energy as a 3D bowl with a ball moving on it](results/energy-bowl.gif)

*Animation built from the trained Port-Hamiltonian network. The ball is the state on the learned energy surface. With friction off it circles at a constant height; with friction on it spirals to the bottom. The arrows on the floor show the direction of motion, and in the friction phase their inward tilt is drawn four times larger than learned so that it is visible.*

**Result:** the plain HNN stays at a training error of 1.28e-02 (about five times the noise level) and its energy goes from 1.416 to 1.416. The Port-Hamiltonian network reaches 2.54e-03 and learns R = [[0.0000, −0.0008], [−0.0008, 0.1013]] against the true [[0, 0], [0, 0.1]]. Its energy goes from 1.416 to 0.011, like the truth, and its learned energy rose in 0 of 1,000 steps.

### Supporting animation: why leapfrog keeps area

![A square of states under Euler and under leapfrog](results/leapfrog-shears.gif)

*Illustration on a simple oscillator (step size 0.3, chosen to make the effect easy to see). Euler steps make the square grow and drift outward. Leapfrog's kick and drift only slide it up and down or sideways, so its area stays at 1.000.*

## Limits

- One system (a single pendulum), one random seed, one run on a CPU. The numbers are not averaged over repeats.
- The HNN keeps its *learned* energy constant, not the true one. Its true energy still varies by about 2.5%, and its timing drifts from the true pendulum.
- The training data are exact velocities with added noise. Real measurements usually give positions only; that case is not tested.
- The energy is learned as T(p) + V(q). Systems where angle and momentum are mixed in the energy need a slower, implicit stepping method, which is not tested here.
- Whether the HNN's advantage comes from energy conservation or from its built-in link between q and p is debated in the research literature; on a single pendulum the two cannot be separated.

## Files

| Path | What it holds |
|---|---|
| `hamiltonian_networks_symplectic_integrators.py` | All the experiment code, in 8 parts (`# %%` cells) |
| `hamiltonian_networks_symplectic_integrators.ipynb` | The same code as an executed notebook, with outputs |
| `results/hamiltonian_networks_symplectic_integrators_outputs.txt` | Everything the code printed, part by part |
| `results/*.png`, `results/*.gif` | The plots, diagrams and animations shown above |
| `animation_data/*.npz` | Arrays written by the main code that the animations read |
| `animations/*.py` | Manim scripts that draw the four animations |
| `diagrams/mlp-vs-hnn.mmd` | Mermaid source of the three-pipeline diagram |
| `diagrams/phase-space-primer.excalidraw` | Excalidraw source of the pendulum and phase-space diagram |
| `requirements.txt` | Package versions |

## Run it

Python 3.11.

```bash
pip install -r requirements.txt
MPLBACKEND=Agg python hamiltonian_networks_symplectic_integrators.py
```

The full run takes about 8 minutes on a laptop CPU, almost all of it training five small networks. It rewrites the files in `animation_data/`. `MPLBACKEND=Agg` stops the plots from opening windows; to see them, open `hamiltonian_networks_symplectic_integrators.ipynb` in Jupyter and run it cell by cell instead.

To redraw an animation (needs Manim and LaTeX), from the repo root:

```bash
manim render -qm --fps 20 -r 960,540 animations/orbit_divergence.py OrbitDivergence
```
