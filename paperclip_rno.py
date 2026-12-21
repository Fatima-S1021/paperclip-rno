"""
Paperclip RNO: teach a small neural network to behave like a metal that yields.

Step 1  makes training data from a classic 1D plasticity model (the "paperclip").
Step 2  defines a tiny recurrent neural operator (RNO) in PyTorch.
Step 3  trains it.
Step 4  tests it on a loading path it has never seen and plots the result.

Install:  pip install torch numpy matplotlib
Run:      python paperclip_rno.py      (a few minutes on a laptop CPU)
"""
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(0); np.random.seed(0)

# ---------- Step 1: the "true" material (1D elastoplastic, linear isotropic hardening) ----------
E, H, SIGMA_Y = 200.0, 20.0, 1.0      # Young's modulus, hardening modulus, yield stress (scaled units)

def plasticity(strain):
    """Return the stress history for a strain history using the standard return mapping."""
    eps_p, alpha = 0.0, 0.0           # internal variables: plastic strain, accumulated plastic strain
    stress = np.zeros_like(strain)
    for n, eps in enumerate(strain):
        trial = E * (eps - eps_p)                         # elastic trial stress
        f = abs(trial) - (SIGMA_Y + H * alpha)            # yield function
        if f > 0:                                         # yielding: correct back to the yield surface
            d_gamma = f / (E + H)
            eps_p += d_gamma * np.sign(trial)
            alpha += d_gamma
        stress[n] = E * (eps - eps_p)
    return stress

def random_strain_path(steps=200, max_strain=0.03):
    """Smooth random loading, unloading and reversals: piecewise linear between random points."""
    knots = np.random.uniform(-max_strain, max_strain, size=np.random.randint(2, 7))
    knots[0] = 0.0
    x = np.linspace(0, 1, len(knots))
    return np.interp(np.linspace(0, 1, steps), x, knots)

N_TRAIN, STEPS = 400, 200
strains = np.stack([random_strain_path(STEPS) for _ in range(N_TRAIN)])
stresses = np.stack([plasticity(s) for s in strains])
eps_t = torch.tensor(strains, dtype=torch.float32) / 0.03    # scale inputs to about [-1, 1]
sig_t = torch.tensor(stresses, dtype=torch.float32)

# ---------- Step 2: the recurrent neural operator ----------
class RNO(nn.Module):
    def __init__(self, n_z=2, width=64):
        super().__init__()
        self.n_z = n_z
        # Network A: (strain, hidden variables) -> stress
        self.stress = nn.Sequential(nn.Linear(1 + n_z, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        # Network B: (strain, strain rate, hidden variables) -> how fast the hidden variables change
        self.rate = nn.Sequential(nn.Linear(2 + n_z, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, n_z))

    def forward(self, strain):                    # strain: [batch, steps]
        batch, steps = strain.shape
        z = torch.zeros(batch, self.n_z)          # the learned "memory", starts empty
        out = []
        for t in range(steps):
            e = strain[:, t:t+1]
            de = e - strain[:, t-1:t] if t > 0 else torch.zeros_like(e)
            z = z + self.rate(torch.cat([e, de, z], dim=1)) * de.abs().clamp(min=1e-6) * 10  # memory only moves when strain moves
            out.append(self.stress(torch.cat([e, z], dim=1)))
        return torch.cat(out, dim=1)

model = RNO(n_z=2)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)

# ---------- Step 3: training (predict, compare, backward, step) ----------
for epoch in range(300):
    idx = torch.randperm(N_TRAIN)[:64]           # a random mini batch of 64 paths
    pred = model(eps_t[idx])
    loss = ((pred - sig_t[idx]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if epoch % 25 == 0:
        print(f"epoch {epoch:4d}   loss {loss.item():.5f}")

# ---------- Step 4: test on a path it has never seen (a growing cyclic load) ----------
t = np.linspace(0, 1, STEPS)
test_strain = 0.025 * t * np.sin(6 * np.pi * t)
test_stress = plasticity(test_strain)
with torch.no_grad():
    pred = model(torch.tensor(test_strain[None], dtype=torch.float32) / 0.03)[0].numpy()

plt.plot(test_strain, test_stress, label="true plasticity model")
plt.plot(test_strain, pred, "--", label="RNO prediction")
plt.xlabel("strain"); plt.ylabel("stress"); plt.legend(); plt.title("Unseen cyclic loading")
plt.savefig("paperclip_rno_test.png", dpi=150); plt.show()
