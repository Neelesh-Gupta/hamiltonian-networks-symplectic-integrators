# %% Setup: pinned installs, imports, seeds, CPU device
# %pip install -q "torch==2.13.0" "numpy==2.3.3" "scipy==1.16.2" "matplotlib==3.10.8"
import math
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

SEED = 0
np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_default_dtype(torch.float64)  # float64 so energy drifts of 1e-8 are measurable, not rounding noise
device = "cpu"  # every model here is tiny; CPU keeps the printed numbers identical for every reader
torch.set_num_threads(4)  # tiny matrices: more threads only add scheduling overhead
ARTIFACTS = Path("animation_data"); ARTIFACTS.mkdir(exist_ok=True)  # arrays saved here drive the animations
Field = Callable[[torch.Tensor], torch.Tensor]  # maps states z of shape (N, 2) to dz/dt of shape (N, 2)
print(f"torch {torch.__version__} | numpy {np.__version__} | device={device} | dtype=float64")

# %% Ground-truth pendulum and phase space
def pendulum_energy(q, p):
    """H(q, p) = p^2/2 + (1 - cos q) for m = l = g = 1. Accepts numpy arrays or torch tensors."""
    cos = torch.cos if isinstance(q, torch.Tensor) else np.cos
    return 0.5 * p**2 + (1 - cos(q))

def pendulum_rhs(t: float, z: np.ndarray) -> list[float]:
    """Hamilton's equations: dq/dt = dH/dp = p, dp/dt = -dH/dq = -sin q."""
    q, p = z
    return [p, -np.sin(q)]

def wrap(q: np.ndarray) -> np.ndarray:
    """Map angles into [-pi, pi) and break the line where it jumps, so rotating orbits plot cleanly."""
    w = (q + np.pi) % (2 * np.pi) - np.pi
    w[1:][np.abs(np.diff(w)) > np.pi] = np.nan
    return w

ORBITS = {"libration": (1.0, 0.0), "near separatrix": (3.0, 0.0), "rotation": (0.0, 2.2)}
t_eval = np.linspace(0, 20, 2001)
truth = {}
for name, z0 in ORBITS.items():
    sol = solve_ivp(pendulum_rhs, (0, 20), z0, method="DOP853", rtol=1e-10, atol=1e-12, t_eval=t_eval)
    E = pendulum_energy(sol.y[0], sol.y[1])
    truth[name] = sol.y
    print(f"{name:>16}: E0 = {E[0]:.4f} | max relative energy drift over t in [0, 20] = {np.abs(E / E[0] - 1).max():.1e}")

qq, pp = np.meshgrid(np.linspace(-np.pi, np.pi, 301), np.linspace(-3, 3, 301))
HH = pendulum_energy(qq, pp)
np.savez(ARTIFACTS / "phase_space.npz", qq=qq, pp=pp, HH=HH, **{k.replace(" ", "_"): v for k, v in truth.items()})

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.contour(qq, pp, HH, levels=np.linspace(0.1, 4, 14), colors="0.8", linewidths=0.8)
ax.contour(qq, pp, HH, levels=[2.0], colors="0.3", linestyles="--", linewidths=1.0)  # separatrix: E = 2
for (name, y), c in zip(truth.items(), ["C0", "C1", "C2"]):
    ax.plot(wrap(y[0].copy()), y[1], color=c, lw=2, label=f"{name} (E = {pendulum_energy(y[0, 0], y[1, 0]):.2f})")
ax.set(xlabel="angle q (rad)", ylabel="momentum p", title="Pendulum phase space: orbits run along contours of H")
ax.legend(loc="upper right", fontsize=8)
plt.tight_layout(); plt.show()

# %% Euler vs leapfrog on the true H
def true_field(z: torch.Tensor) -> torch.Tensor:
    """The exact pendulum vector field (dq/dt, dp/dt) = (p, -sin q)."""
    return torch.stack([z[:, 1], -torch.sin(z[:, 0])], dim=1)

def euler_step(field: Field, z: torch.Tensor, h: float) -> torch.Tensor:
    return z + h * field(z)

def leapfrog_step(field: Field, z: torch.Tensor, h: float) -> torch.Tensor:
    """Kick-drift-kick (Stormer-Verlet). Symplectic when dq/dt depends only on p and dp/dt only on q."""
    q, p = z[:, :1], z[:, 1:]
    p = p + 0.5 * h * field(torch.cat([q, p], 1))[:, 1:]  # kick: p moves, q fixed (vertical shear)
    q = q + h * field(torch.cat([q, p], 1))[:, :1]        # drift: q moves, p fixed (horizontal shear)
    p = p + 0.5 * h * field(torch.cat([q, p], 1))[:, 1:]  # kick again
    return torch.cat([q, p], 1)

def rollout(field: Field, step, z0: torch.Tensor, h: float, n_steps: int) -> torch.Tensor:
    """Apply `step` n_steps times; returns states of shape (n_steps + 1, N, 2)."""
    zs = [z0]
    for _ in range(n_steps):
        zs.append(step(field, zs[-1], h).detach())  # detach: no autograd graph across time steps
    return torch.stack(zs)

def rel_energy(traj: torch.Tensor) -> torch.Tensor:
    E = pendulum_energy(traj[..., 0], traj[..., 1])
    return E / E[0]

H_STEP = 0.1
small = rollout(true_field, euler_step, torch.tensor([[0.1, 0.0]]), H_STEP, 1000)
ratio_small = rel_energy(small)[:, 0]
print(f"Euler, small swing (q0 = 0.1), 200 steps: E/E0 = {ratio_small[200]:.3f} | predicted (1 + h^2)^200 = {(1 + H_STEP**2)**200:.3f}")
big_euler = rel_energy(rollout(true_field, euler_step, torch.tensor([[1.0, 0.0]]), H_STEP, 1000))[:, 0]
print(f"Euler, q0 = 1.0, 1000 steps: E/E0 = {big_euler[-1]:.1f}  (the pendulum has been pumped over the top)")

lf_err = {}
for h in (0.1, 0.05):
    n = round(100 / h)  # same physical time T = 100 for both step sizes
    lf_err[h] = (rel_energy(rollout(true_field, leapfrog_step, torch.tensor([[1.0, 0.0]]), h, n))[:, 0] - 1)
    print(f"Leapfrog, q0 = 1.0, h = {h:<4}, T = 100: max |E/E0 - 1| = {lf_err[h].abs().max():.2e} | final = {lf_err[h][-1]:+.2e}")
print(f"halving h shrinks leapfrog's energy wobble by {lf_err[0.1].abs().max() / lf_err[0.05].abs().max():.2f}x  (O(h^2) predicts 4x)")

def step_det(step, field: Field, z: torch.Tensor, h: float) -> float:
    """Determinant of the Jacobian of one integrator step: how much it scales phase-space area."""
    J = torch.autograd.functional.jacobian(lambda x: step(field, x.view(1, 2), h).view(2), z)
    return torch.linalg.det(J).item()

for q in (0.0, 1.0, 2.5):
    z = torch.tensor([q, 0.3])
    print(f"q = {q:3.1f}: Euler det = {step_det(euler_step, true_field, z, H_STEP):.6f} (1 + h^2 cos q = {1 + H_STEP**2 * math.cos(q):.6f})"
          f" | leapfrog det = {step_det(leapfrog_step, true_field, z, H_STEP):.6f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.4))
steps = np.arange(301)
ax1.semilogy(steps, ratio_small[:301], lw=2, label="explicit Euler, q0 = 0.1")
ax1.semilogy(steps, (1 + H_STEP**2) ** steps, "k--", lw=1, label="predicted (1 + h^2)^n")
ax1.set(xlabel="step n", ylabel="E_n / E_0 (log)", title="Euler pumps energy in every step")
ax1.legend(fontsize=8)
for h, c in zip(lf_err, ["C1", "C2"]):
    ax2.plot(np.arange(len(lf_err[h])) * h, lf_err[h], color=c, lw=0.8, label=f"leapfrog, h = {h}")
ax2.set(xlabel="time t", ylabel="E / E_0 - 1", title="Leapfrog's energy error wobbles but never drifts")
ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% Noisy dataset and the baseline MLP vector field
N_TRAIN, N_TEST, NOISE, TRAIN_STEPS = 1000, 1000, 0.05, 2000
gen = torch.Generator().manual_seed(SEED)

def sample_states(n: int) -> torch.Tensor:
    """States drawn uniformly from the box q in [-pi, pi], p in [-2.5, 2.5] (covers both sides of the separatrix)."""
    box = torch.tensor([math.pi, 2.5])
    return (torch.rand(n, 2, generator=gen) * 2 - 1) * box

z_train = sample_states(N_TRAIN)
dz_train = true_field(z_train) + NOISE * torch.randn(N_TRAIN, 2, generator=gen)  # noisy derivative targets
z_test = sample_states(N_TEST)
dz_test = true_field(z_test)  # clean targets for evaluation

def mlp(in_dim: int, out_dim: int, width: int = 128) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, out_dim))

class VectorFieldMLP(nn.Module):
    """Baseline: regress the velocity vector (dq/dt, dp/dt) directly from (q, p)."""
    def __init__(self) -> None:
        super().__init__()
        self.net = mlp(2, 2)

    def forward(self, z: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
        return self.net(z)

def train(model: nn.Module, z: torch.Tensor, dz: torch.Tensor, steps: int = TRAIN_STEPS, lr: float = 1e-3) -> nn.Module:
    """Full-batch Adam on the derivative MSE, cosine-decayed learning rate."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for step in range(steps + 1):
        loss = ((model(z, create_graph=True) - dz) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0:
            print(f"  step {step:4d} | train MSE (noisy targets) = {loss.item():.2e}")
    return model

def report(model: nn.Module, name: str) -> None:
    field_mse = ((model(z_test) - dz_test) ** 2).mean().item()
    print(f"{name}: held-out derivative MSE = {field_mse:.1e} | one-step next-state MSE at h = {H_STEP} = {H_STEP**2 * field_mse:.1e}")

torch.manual_seed(SEED)
mlp_model = train(VectorFieldMLP(), z_train, dz_train)
report(mlp_model, "MLP")
print(f"MLP parameters: {sum(p.numel() for p in mlp_model.parameters()):,}")

# %% The separable HNN in about 20 lines
class SeparableHNN(nn.Module):
    """Learn one scalar H_theta(q, p) = T_theta(p) + V_theta(q); the dynamics are J grad H_theta."""
    def __init__(self) -> None:
        super().__init__()
        self.T = mlp(1, 1)  # kinetic energy, a function of momentum only
        self.V = mlp(1, 1)  # potential energy, a function of position only

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        return self.T(z[:, 1:]) + self.V(z[:, :1])

    def grad_energy(self, z: torch.Tensor, create_graph: bool) -> torch.Tensor:
        with torch.enable_grad():
            z = z if z.requires_grad else z.detach().requires_grad_(True)
            # create_graph=True during training: the loss is on a gradient, so we backprop through a gradient
            return torch.autograd.grad(self.energy(z).sum(), z, create_graph=create_graph)[0]

    def forward(self, z: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
        dH = self.grad_energy(z, create_graph)
        return torch.cat([dH[:, 1:], -dH[:, :1]], dim=1)  # J grad H = (dH/dp, -dH/dq)

torch.manual_seed(SEED)
hnn = train(SeparableHNN(), z_train, dz_train)
report(hnn, "HNN")
print(f"HNN parameters: {sum(p.numel() for p in hnn.parameters()):,}")

q_grid = torch.linspace(-math.pi, math.pi, 200).unsqueeze(1)
p_grid = torch.linspace(-2.5, 2.5, 200).unsqueeze(1)
with torch.no_grad():
    V_learned = (hnn.V(q_grid) - hnn.V(torch.zeros(1, 1))).squeeze()  # energy is only defined up to a constant
    T_learned = (hnn.T(p_grid) - hnn.T(torch.zeros(1, 1))).squeeze()
V_true, T_true = (1 - torch.cos(q_grid)).squeeze(), (0.5 * p_grid**2).squeeze()
print(f"max |V_theta - (1 - cos q)| = {(V_learned - V_true).abs().max():.3f} | max |T_theta - p^2/2| = {(T_learned - T_true).abs().max():.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.2))
ax1.plot(q_grid, V_true, "k--", lw=1, label="true 1 - cos q"); ax1.plot(q_grid, V_learned, lw=2, label="learned V_theta(q)")
ax1.set(xlabel="q", ylabel="potential energy", title="Learned potential"); ax1.legend(fontsize=8)
ax2.plot(p_grid, T_true, "k--", lw=1, label="true p^2 / 2"); ax2.plot(p_grid, T_learned, lw=2, color="C1", label="learned T_theta(p)")
ax2.set(xlabel="p", ylabel="kinetic energy", title="Learned kinetic energy"); ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% The 2x2 rollout grid
N_ROLL = 1000
z0 = torch.tensor([[1.0, 0.0]])
t_roll = np.arange(N_ROLL + 1) * H_STEP
ref = solve_ivp(pendulum_rhs, (0, t_roll[-1]), z0[0].numpy(), method="DOP853", rtol=1e-10, atol=1e-12, t_eval=t_roll).y.T
ref_t = torch.from_numpy(ref)

models = {"MLP": mlp_model, "HNN": hnn}
integrators = {"Euler": euler_step, "leapfrog": leapfrog_step}
grid = {}
print(f"{'model + integrator':<18} | {'min E/E0':>8} | {'max E/E0':>9} | {'traj MSE (mean)':>15}")
for m_name, model in models.items():
    for i_name, step in integrators.items():
        traj = rollout(lambda z: model(z), step, z0, H_STEP, N_ROLL)[:, 0]
        e = rel_energy(traj)
        mse_t = ((traj - ref_t) ** 2).sum(1)
        grid[f"{m_name}+{i_name}"] = {"traj": traj, "E": e, "mse": mse_t}
        print(f"{m_name + ' + ' + i_name:<18} | {e.min():8.3f} | {e.max():9.3f} | {mse_t.mean():15.2e}")

best = grid["HNN+leapfrog"]["traj"]
with torch.no_grad():
    H_rest = hnn.energy(torch.zeros(1, 2)).item()  # H_theta has an arbitrary additive constant: measure from rest
    H_theta = hnn.energy(best).squeeze() - H_rest
E_true = pendulum_energy(best[:, 0], best[:, 1])
print(f"\nHNN + leapfrog: learned H_theta / H_theta(start) stays in [{(H_theta / H_theta[0]).min():.4f}, {(H_theta / H_theta[0]).max():.4f}]")
print(f"                true E / E0               stays in [{(E_true / E_true[0]).min():.4f}, {(E_true / E_true[0]).max():.4f}]")

N_LONG = 10_000  # 10x longer, leapfrog only: does the energy error drift or stay bounded?
long_err = {}
for m_name, model in models.items():
    e = rel_energy(rollout(lambda z: model(z), leapfrog_step, z0, H_STEP, N_LONG)[:, 0])
    long_err[m_name] = (e - 1).abs()
    print(f"{m_name} + leapfrog, {N_LONG:,} steps: max |E/E0 - 1| in steps 0-1k = {long_err[m_name][:1000].max():.3f}, "
          f"in steps 9k-10k = {long_err[m_name][-1000:].max():.3f}")
np.savez(ARTIFACTS / "rollouts_2x2.npz", t=t_roll, ref=ref, **{k.replace("+", "_"): v["traj"].numpy() for k, v in grid.items()},
         **{f"long_{k}_abs_err": v.numpy() for k, v in long_err.items()})

COLORS = {"MLP+Euler": "C3", "MLP+leapfrog": "C1", "HNN+Euler": "C4", "HNN+leapfrog": "C2"}
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
(ax_ph, ax_E), (ax_mse, ax_long) = axes
ax_ph.contour(qq, pp, HH, levels=np.linspace(0.1, 4, 14), colors="0.85", linewidths=0.7)
for name, r in grid.items():
    ax_ph.plot(wrap(r["traj"][:, 0].numpy()), r["traj"][:, 1], color=COLORS[name], lw=0.6, label=name)
    ax_E.semilogy(t_roll, r["E"], color=COLORS[name], lw=1.2, label=name)
    ax_mse.semilogy(t_roll, r["mse"] + 1e-12, color=COLORS[name], lw=1.2, label=name)
ax_ph.plot(ref[:, 0], ref[:, 1], "k--", lw=1.2, label="truth")
for m_name, err in long_err.items():
    ax_long.semilogy(np.arange(N_LONG + 1) * H_STEP, err + 1e-12, color=COLORS[f"{m_name}+leapfrog"], lw=0.6, label=f"{m_name}+leapfrog")
ax_ph.set(xlim=(-math.pi, math.pi), ylim=(-3, 3), xlabel="q", ylabel="p", title="Phase space, 1,000 steps")
ax_E.set(xlabel="time t", ylabel="true E / E0 (log)", title="True energy along each rollout")
ax_mse.set(xlabel="time t", ylabel="squared error vs truth (log)", title="Trajectory error")
ax_long.set(xlabel="time t", ylabel="|E / E0 - 1| (log)", title=f"Leapfrog only, {N_LONG:,} steps")
for ax in (ax_ph, ax_E, ax_long):
    ax.legend(fontsize=7, loc="upper right")
plt.tight_layout(); plt.show()

# %% Watching Liouville's theorem
def square_patch(center: tuple[float, float], side: float, n_grid: int = 10, n_edge: int = 250) -> tuple[torch.Tensor, torch.Tensor]:
    """100 interior states on a grid, plus a densely sampled boundary loop for measuring area."""
    c = torch.tensor(center)
    s = torch.linspace(-side / 2, side / 2, n_grid)
    interior = torch.stack(torch.meshgrid(s, s, indexing="ij"), -1).reshape(-1, 2) + c
    u = torch.linspace(-side / 2, side / 2, n_edge + 1)[:-1]
    hs = side / 2
    edges = [torch.stack([u, torch.full_like(u, -hs)], 1), torch.stack([torch.full_like(u, hs), u], 1),
             torch.stack([-u, torch.full_like(u, hs)], 1), torch.stack([torch.full_like(u, -hs), -u], 1)]
    return interior, torch.cat(edges) + c

def polygon_area(loop: torch.Tensor) -> float:
    """Shoelace formula for a closed polygon given as (M, 2) vertices in order."""
    x, y = loop[:, 0], loop[:, 1]
    return 0.5 * (x * y.roll(-1) - x.roll(-1) * y).sum().abs().item()

N_BLOB = 200
interior, boundary = square_patch(center=(1.0, 0.0), side=0.3)
A0 = polygon_area(boundary)
blob = {}
for m_name, model in models.items():
    for i_name, step in integrators.items():
        pts = rollout(lambda z: model(z), step, torch.cat([interior, boundary]), H_STEP, N_BLOB)
        areas = np.array([polygon_area(pts[k, len(interior):]) / A0 for k in range(N_BLOB + 1)])
        blob[f"{m_name}+{i_name}"] = {"pts": pts[::5].numpy(), "area": areas}
        print(f"{m_name + ' + ' + i_name:<18}: area / initial area after {N_BLOB} steps = {areas[-1]:.4f} (min {areas.min():.4f}, max {areas.max():.4f})")

def divergence(model: nn.Module, z: torch.Tensor) -> torch.Tensor:
    """d(dq/dt)/dq + d(dp/dt)/dp via autograd: the local rate at which the field expands area."""
    z = z.detach().requires_grad_(True)
    f = model(z, create_graph=True)
    dfq = torch.autograd.grad(f[:, 0].sum(), z, create_graph=True)[0][:, 0]
    dfp = torch.autograd.grad(f[:, 1].sum(), z, create_graph=True)[0][:, 1]
    return (dfq + dfp).detach()

for name, model in models.items():
    div = divergence(model, z_test)
    print(f"{name} field divergence on held-out states: mean |div| = {div.abs().mean():.1e}, max |div| = {div.abs().max():.1e}")
np.savez(ARTIFACTS / "liouville_blob.npz", n_interior=len(interior), t=np.arange(0, N_BLOB + 1, 5) * H_STEP,
         **{k.replace("+", "_") + "_pts": v["pts"] for k, v in blob.items()},
         **{k.replace("+", "_") + "_area": v["area"] for k, v in blob.items()})

fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
for ax, ((name, r), c) in zip(axes[:4], zip(blob.items(), ["C3", "C1", "C4", "C2"])):
    ax.contour(qq, pp, HH, levels=np.linspace(0.1, 4, 14), colors="0.85", linewidths=0.6)
    for k, alpha in ((0, 0.35), (-1, 1.0)):
        ax.fill(r["pts"][k, len(interior):, 0], r["pts"][k, len(interior):, 1], color=c, alpha=alpha * 0.5)
    ax.set(xlim=(-math.pi, math.pi), ylim=(-3, 3), title=f"{name}\narea x{r['area'][-1]:.3f}", xlabel="q")
    axes[4].plot(np.arange(N_BLOB + 1) * H_STEP, r["area"], color=c, label=name)
axes[0].set_ylabel("p")
axes[4].set(xlabel="time t", ylabel="area / initial area", title="Phase-space area"); axes[4].legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% Port-Hamiltonian damped pendulum
GAMMA = 0.1  # true friction coefficient: dp/dt = -sin q - GAMMA * p

def damped_field(z: torch.Tensor) -> torch.Tensor:
    return torch.stack([z[:, 1], -torch.sin(z[:, 0]) - GAMMA * z[:, 1]], dim=1)

class PortHamiltonianNN(SeparableHNN):
    """dz/dt = (J - R) grad H_theta with R = L L^T, which is positive semidefinite for any L."""
    def __init__(self) -> None:
        super().__init__()
        self.L = nn.Parameter(0.1 * torch.randn(2, 2))

    def R(self) -> torch.Tensor:
        L = torch.tril(self.L)
        return L @ L.T

    def forward(self, z: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
        dH = self.grad_energy(z, create_graph)
        return torch.cat([dH[:, 1:], -dH[:, :1]], dim=1) - dH @ self.R()  # (J - R) grad H, R symmetric

def rk4_step(field: Field, z: torch.Tensor, h: float) -> torch.Tensor:
    k1 = field(z); k2 = field(z + 0.5 * h * k1); k3 = field(z + 0.5 * h * k2); k4 = field(z + h * k3)
    return z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

dz_damped = damped_field(z_train) + NOISE * torch.randn(N_TRAIN, 2, generator=gen)
torch.manual_seed(SEED)
print("conservative HNN on damped data:"); hnn_damped = train(SeparableHNN(), z_train, dz_damped)
torch.manual_seed(SEED)
print("Port-Hamiltonian NN on damped data:"); phnn = train(PortHamiltonianNN(), z_train, dz_damped)
R = phnn.R().detach()
print(f"learned R = [[{R[0, 0]:.4f}, {R[0, 1]:.4f}], [{R[1, 0]:.4f}, {R[1, 1]:.4f}]]  (true: [[0, 0], [0, {GAMMA}]])")

N_DAMP, H_DAMP = 1000, 0.05
z0_d = torch.tensor([[2.0, 0.0]])
t_d = np.arange(N_DAMP + 1) * H_DAMP
ref_d = solve_ivp(lambda t, z: [z[1], -np.sin(z[0]) - GAMMA * z[1]], (0, t_d[-1]), z0_d[0].numpy(),
                  method="DOP853", rtol=1e-10, atol=1e-12, t_eval=t_d).y.T
damped = {"truth": torch.from_numpy(ref_d),
          "HNN": rollout(lambda z: hnn_damped(z), rk4_step, z0_d, H_DAMP, N_DAMP)[:, 0],
          "PHNN": rollout(lambda z: phnn(z), rk4_step, z0_d, H_DAMP, N_DAMP)[:, 0]}
for name, traj in damped.items():
    E = pendulum_energy(traj[:, 0], traj[:, 1])
    print(f"{name:>5}: true energy {E[0]:.3f} -> {E[-1]:.3f} after t = {t_d[-1]:.0f}")
with torch.no_grad():
    H_ph = phnn.energy(damped["PHNN"]).squeeze()
rises = torch.diff(H_ph)
print(f"PHNN learned energy H_theta: {int((rises > 0).sum())} of {N_DAMP} steps increase it; largest single-step rise = {max(rises.max().item(), 0.0):.1e}")

with torch.no_grad():
    zg = torch.from_numpy(np.stack([qq.ravel(), pp.ravel()], 1))
    H_grid_cons = (hnn.energy(zg) - hnn.energy(torch.zeros(1, 2))).reshape(qq.shape).numpy()
    H_grid_ph = (phnn.energy(zg) - phnn.energy(torch.zeros(1, 2))).reshape(qq.shape).numpy()
np.savez(ARTIFACTS / "energy_bowl.npz", qq=qq, pp=pp, H_conservative=H_grid_cons, H_phnn=H_grid_ph, t=t_d,
         phnn_traj=damped["PHNN"].numpy(), hnn_traj=damped["HNN"].numpy(), truth=ref_d, R=R.numpy())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
for (name, traj), c in zip(damped.items(), ["k", "C4", "C2"]):
    ax1.plot(t_d, pendulum_energy(traj[:, 0], traj[:, 1]), color=c, lw=2 if name == "truth" else 1.2, label=name)
    ax2.plot(traj[:, 0], traj[:, 1], color=c, lw=2 if name == "truth" else 0.8, label=name)
ax1.set(xlabel="time t", ylabel="true energy E", title="Damped pendulum: only the PHNN loses energy"); ax1.legend(fontsize=8)
ax2.contour(qq, pp, HH, levels=np.linspace(0.1, 4, 14), colors="0.85", linewidths=0.6)
ax2.set(xlim=(-math.pi, math.pi), ylim=(-3, 3), xlabel="q", ylabel="p", title="Phase space: spiral into the bottom of the bowl"); ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()
