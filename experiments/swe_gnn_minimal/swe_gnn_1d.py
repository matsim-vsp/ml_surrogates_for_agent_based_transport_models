"""
Minimal GNN surrogate for the 1D shallow water equations.

What the script does:
  1. A classical finite-volume (FV) solver generates training data:
     many time series ("trajectories") of the water depth h and the momentum q = h*u.
  2. A graph neural network (GNN) learns to predict the state at time n+1 from the
     state at time n (one time step of the dynamics).
  3. The GNN is then "rolled out": it only receives the initial state and is applied
     100 times to its own output. The result is compared with the FV solver.

Physical setup (deliberately simple):
  - 1D, periodic domain [0,1) (whatever leaves on the right re-enters on the left),
    N cells, flat bottom, no friction, g = 1.
  - State per cell: U = (h, q) with q = h*u.
  - Equations:  dh/dt + dq/dx = 0 ,  dq/dt + d(q^2/h + g h^2/2)/dx = 0

Notes on Python for Java programmers:
  - "a, b = f()" unpacks a tuple (several return values).
  - "for _ in range(5):" is a loop that runs 5 times; "_" means "the loop counter is
    not used".
  - f"text {x:.3f}" is a formatted string (like String.format("text %.3f", x)).

Notes on PyTorch ("torch"):
  - The central data structure is the "tensor": a multi-dimensional array of numbers,
    similar to double[][][] in Java, but with a fixed "shape" and fast operations on the
    whole array. Example: a tensor of shape (B, 2, N) corresponds to double[B][2][N]. --> Verstehe ich.
  - Arithmetic operations act element-wise on whole tensors: "a + b" adds all entries
    without writing loops. --> Verstehe ich.
  - "*" is element-wise multiplication, NOT matrix multiplication (that would be "@").
  - "Broadcasting": if two tensors have different shapes, a dimension of length 1 is
    automatically "stretched" to the matching length. Example: A of shape (B,1,N) times
    D of shape (B,2,N) gives shape (B,2,N). In Java, for all b, c, i:
        result[b][c][i] = A[b][0][i] * D[b][c][i]

    The middle index of a is always 0, i.e. the same N numbers A[b][0] (one per cell) are
    used for both state components, c = 0 (h) and c = 1 (q).  --> Verstehe ich _nicht_.  Was ist bei einem 3d Tensor die "row"?  Was sind
    "both" components?  Ist "*" eine Matrix Multiplication, oder etwas anderes?
  - Indexing with ":" means "all entries in this dimension". Omitted trailing indices also
    mean "all entries": U[:, 0] is the same as U[:, 0, :].
    A fixed number removes its dimension, ":" keeps it. So for the 3-dimensional U of
    shape (B, 2, N), U[:, 0] is 2-dimensional with shape (B, N): component 0 (i.e. h)
    for every trajectory and every cell. (U[:, 0:1] would keep it: shape (B, 1, N).) --> Im Prinzip verstehe ich das glaube ich.  Aber U[:,0] sieht für mich 2-dimensional aus, (B,2,N) dreidimensional. --?
  - Methods ending in "_" (e.g. index_add_) modify the tensor directly ("in place");
    those without "_" return a new tensor.
  - torch records for every computation how the result was obtained and can thus
    compute derivatives automatically ("autograd"). This is needed for training.
"""

import os                           # for environment variables (os.environ)
import torch                        # PyTorch: tensors, autograd
import torch.nn as nn               # building blocks for neural networks (layers, modules)
import matplotlib.pyplot as plt     # plotting

# Fixed seed of the random number generator, so that every run produces the same random
# numbers (like new Random(0) in Java).
torch.manual_seed(0)

# ---------------------------------------------------------------- Parameters
g = 1.0                 # gravitational acceleration (non-dimensional)
N = 100                 # number of cells
dx = 1.0 / N            # cell width
dt_solver = 0.004       # time step of the FV solver; CFL number ~ 0.6 at max. wave speed ~1.5
substeps = 5            # number of solver steps per model step
DT = dt_solver * substeps   # time step of the GNN (= 0.02); the GNN jumps 5 solver steps at once
T = 100                 # number of model steps per trajectory

# Strength of the input noise during training, in units of the standard deviation of the
# state. Read from the environment variable NOISE; default "0" = off.
# Example call:  NOISE=0.01 python swe_gnn_1d.py
NOISE = float(os.environ.get("NOISE", "0"))

# Cell centres: 0.005, 0.015, ..., 0.995.
# torch.arange(N) creates the tensor [0, 1, ..., N-1]; then element-wise "+0.5" and "*dx".
x = (torch.arange(N) + 0.5) * dx


# ================================================================ Reference solver (finite volume)
# This part has nothing to do with machine learning yet. torch is only used here as a
# fast array library (like numpy). All functions compute on B trajectories at once
# ("batch"), which is why the tensors have a leading dimension B.

def phys_flux(U):
    """Physical flux F(U) = (q, q^2/h + g h^2/2).

    U has shape (B, 2, N): B trajectories, 2 components (h, q), N cells.
    The return value has the same shape.
    """
    h, q = U[:, 0], U[:, 1]     # both have shape (B, N)
    # torch.stack stacks the two (B,N) tensors along a new dimension 1
    # -> shape (B, 2, N).
    return torch.stack([q, q**2 / h + 0.5 * g * h**2], dim=1)


def solver_step(U):
    """One time step of the FV scheme with Rusanov flux on a periodic grid.

    U: shape (B, 2, N). Returns the new state, same shape.

    Idea: for each cell interface i+1/2 (between cell i and i+1) a numerical flux
    F_{i+1/2} is computed. Then  U_i_new = U_i - dt/dx * (F_{i+1/2} - F_{i-1/2}).
    """
    # torch.roll(U, -1, dims=2) shifts along the cell dimension by one position to the
    # left, with wrap-around (periodic). Position i then holds the value of cell i+1.
    # Thus UL is the state left of and UR the state right of interface i+1/2.
    UL, UR = U, torch.roll(U, -1, dims=2)

    # Maximum wave speed |u| + sqrt(g h) on both sides of the interface.
    sL = (UL[:, 1] / UL[:, 0]).abs() + torch.sqrt(g * UL[:, 0])     # shape (B, N)
    sR = (UR[:, 1] / UR[:, 0]).abs() + torch.sqrt(g * UR[:, 0])
    # Element-wise maximum; unsqueeze(1) inserts a dimension of length 1:
    # (B, N) -> (B, 1, N), so that "a" can be multiplied with (B, 2, N) via broadcasting.
    a = torch.maximum(sL, sR).unsqueeze(1)

    # Rusanov flux: mean of the physical fluxes plus numerical diffusion.
    F = 0.5 * (phys_flux(UL) + phys_flux(UR)) - 0.5 * a * (UR - UL)   # flux at interface i+1/2

    # torch.roll(F, 1, dims=2) gives the flux F_{i-1/2} at position i.
    return U - dt_solver / dx * (F - torch.roll(F, 1, dims=2))


def random_initial(B):
    """Random initial states: h = 1 plus 1 to 3 Gaussian bumps, water at rest (q = 0).

    Returns shape (B, 2, N).
    """
    h = torch.ones(B, N)        # tensor of shape (B, N), all entries 1
    for b in range(B):          # loop over trajectories
        # torch.randint(1, 4, (1,)) is a random integer from {1, 2, 3} as a tensor with
        # one element; .item() turns it into a plain Python number.
        for _ in range(torch.randint(1, 4, (1,)).item()):
            A = 0.05 + 0.15 * torch.rand(1)     # amplitude in [0.05, 0.2)
            c = torch.rand(1)                   # position of the bump in [0, 1)
            w = 0.03 + 0.07 * torch.rand(1)     # width in [0.03, 0.1)
            # Periodic distance of each cell to c, values in [-0.5, 0.5)
            d = torch.remainder(x - c + 0.5, 1.0) - 0.5
            h[b] += A * torch.exp(-d**2 / (2 * w**2))   # h[b] is row b, shape (N,)
    # torch.zeros(B, N) = momentum q = 0. stack -> (B, 2, N)
    return torch.stack([h, torch.zeros(B, N)], dim=1)


def simulate(B):
    """Simulates B trajectories with the FV solver.

    Only every 'substeps'-th state is stored, i.e. at the time step of the GNN.
    Returns shape (B, T+1, N, 2)
      dimension 0: trajectory
      dimension 1: time step 0..T
      dimension 2: cell
      dimension 3: component (0 = h, 1 = q)
    """
    U = random_initial(B)
    out = [U]                   # Python list (like ArrayList), first entry: initial state
    for _ in range(T):
        for _ in range(substeps):
            U = solver_step(U)
        out.append(U)
    # torch.stack(out, dim=1): list of T+1 tensors (B, 2, N) -> one tensor (B, T+1, 2, N).
    # permute(0, 1, 3, 2) swaps the last two dimensions -> (B, T+1, N, 2).
    # For the GNN, "one feature vector per cell" (cell before component) is more convenient.
    return torch.stack(out, dim=1).permute(0, 1, 3, 2)


# ================================================================ Graph
# Each cell is a node. Each cell receives messages from its left and right neighbour;
# these are 2N directed edges "src -> dst".
# The graph is stored as two index lists (an edge list):
#   edge k goes from node src[k] to node dst[k].
idx = torch.arange(N)                                  # [0, 1, ..., N-1]

# Edges 0..N-1:   from the left neighbour  (i-1) -> i
# Edges N..2N-1:  from the right neighbour (i+1) -> i
# "% N" provides the periodic wrap-around (cell -1 = cell N-1).
src = torch.cat([(idx - 1) % N, (idx + 1) % N])        # torch.cat concatenates tensors
dst = torch.cat([idx, idx])

# Edge feature: position of the sender relative to the receiver, in cell widths:
# -1 = sender is on the left, +1 = sender is on the right. Shape (2N, 1).
edge_attr = torch.cat([-torch.ones(N), torch.ones(N)]).unsqueeze(1)


# ================================================================ Neural network

def mlp(i, o, hidden=64):
    """Small multi-layer perceptron (MLP): i inputs -> o outputs.

    nn.Linear(a, b) is an affine map y = W x + c with a learnable matrix W (b x a)
    and a learnable vector c. nn.SiLU is a smooth non-linearity (similar to ReLU).
    nn.Sequential chains the parts one after the other.
    The MLP always acts on the LAST dimension of a tensor; all leading dimensions are
    treated like a loop. A tensor of shape (B, N, i) thus becomes (B, N, o) by applying
    the same MLP to each of the B*N vectors.
    """
    return nn.Sequential(nn.Linear(i, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, o))


class GNN(nn.Module):
    """Graph neural network following the encode - process - decode scheme.

    nn.Module is the base class for everything that has learnable parameters (comparable
    to an abstract class in Java). One overrides
      - __init__ (constructor): creates the sub-networks,
      - forward: the actual computation.
    Calling model(u) internally calls model.forward(u).
    All sub-networks stored as attributes (self.xxx) are automatically registered as
    learnable parameters; model.parameters() later returns all of them.

    Notation:
      d = length of the latent vectors (internal representation of a node or an edge)
      M = number of message-passing layers (= how many neighbours far information can
          travel per model step)
    """

    def __init__(self, d=64, M=6):
        super().__init__()                      # constructor of the superclass (like super() in Java)
        self.node_enc = mlp(2, d)               # node encoder: (h, q) -> latent vector
        self.edge_enc = mlp(1, d)               # edge encoder: relative position -> latent vector

        # nn.ModuleList is a list of sub-networks (so that torch finds their parameters).
        # Each of the M layers has its own edge MLP and node MLP (own weights).
        # The list is built with a "list comprehension": [expression for _ in range(M)]
        # corresponds to a loop that calls mlp(...) M times and collects the results.
        self.edge_mlps = nn.ModuleList([mlp(3 * d, d) for _ in range(M)])
        self.node_mlps = nn.ModuleList([mlp(2 * d, d) for _ in range(M)])
        self.dec = mlp(d, 2)                    # decoder: latent vector -> (dh, dq)

    def forward(self, u):
        """u: normalised state, shape (B, N, 2). Returns normalised Delta U (B, N, 2)."""
        # --- Encode
        v = self.node_enc(u)                    # node vectors, shape (B, N, d)

        # edge_enc(edge_attr) has shape (2N, d). expand(B, -1, -1) turns it into (B, 2N, d)
        # without copying data (all B graphs have the same edges). -1 = "unchanged".
        e = self.edge_enc(edge_attr).expand(u.shape[0], -1, -1)   # edge vectors, (B, 2N, d)

        # --- Process: M rounds of message passing.
        # zip(a, b) iterates over two lists in parallel (like a loop over index k with a[k], b[k]).
        for f_e, f_v in zip(self.edge_mlps, self.node_mlps):
            # (1) Edge update.
            # v[:, src] selects for each edge the vector of the sender node:
            # shape (B, 2N, d). In Java: for k: vs[k] = v[src[k]].
            # Likewise v[:, dst] for the receiver.
            # torch.cat([...], -1) concatenates the three vectors along the last dimension:
            # (B, 2N, 3d). The MLP maps this back to (B, 2N, d).
            # "e = e + ..." is a residual connection: the layer only learns a correction.
            e = e + f_e(torch.cat([e, v[:, src], v[:, dst]], -1))

            # (2) Aggregation: for each node the sum of the incoming edge vectors.
            # torch.zeros_like(v) is a zero tensor with the shape of v, (B, N, d).
            # index_add_(1, dst, e) adds along dimension 1: agg[:, dst[k]] += e[:, k]
            # for all edges k. In Java:  for k: agg[dst[k]] += e[k].
            agg = torch.zeros_like(v).index_add_(1, dst, e)

            # (3) Node update from the old node vector and the sum of the messages.
            v = v + f_v(torch.cat([v, agg], -1))

        # --- Decode
        return self.dec(v)                      # (B, N, 2): predicted change, normalised


# ================================================================ Generate data
print("generating data ...")
train = simulate(200)       # 200 training trajectories, shape (200, T+1, N, 2)
test = simulate(20)         # 20 test trajectories that the network never sees during training

# ((I think that the "200" and the "20" later become the "B" ("Batch?") leading dimension.  All B trajectories are computed in parallel.))

# Training pairs (input, target):
#   input  X = state at time n
#   target Y = change until time n+1, i.e. U_{n+1} - U_n
# train[:, :-1] = all time steps except the last one (slicing: ":-1" = "up to before the last").
# train[:, 1:]  = all time steps except the first one.
# reshape(-1, N, 2) merges trajectory and time into one dimension:
#   (200, T, N, 2) -> (200*T, N, 2). "-1" means "compute the length automatically".
# After this, each of the 20000 pairs is an independent training example.
X = train[:, :-1].reshape(-1, N, 2)
Y = (train[:, 1:] - train[:, :-1]).reshape(-1, N, 2)

# Normalisation: mean and standard deviation per component (h and q),
# computed over all examples and all cells (dimensions 0 and 1). Each result has shape (2,).
# Neural networks learn considerably better if inputs and outputs have roughly mean 0 and
# spread 1. Without this, e.g. h ~ 1 and dh ~ 0.001 would be of very different magnitude.
x_mean, x_std = X.mean((0, 1)), X.std((0, 1))
y_mean, y_std = Y.mean((0, 1)), Y.std((0, 1))


def model_step(model, U):
    """One model step in physical units: U_n -> U_{n+1}. U: (B, N, 2)."""
    # Normalise the input, apply the network, convert the output back to physical units.
    # (x_mean has shape (2,) and is applied to all B*N cells via broadcasting.)
    dU = model((U - x_mean) / x_std) * y_std + y_mean
    return U + dU


# ================================================================ Training
model = GNN()

# Optimiser "Adam": changes the network parameters step by step so that the error
# becomes smaller (a variant of gradient descent). lr = learning rate = step size.
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# The learning rate is reduced to 0 over the 4000 iterations along a cosine curve.
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4000)

print("training ...")
for it in range(4000):
    # Random "minibatch": 64 random indices from all training pairs.
    b = torch.randint(0, X.shape[0], (64,))
    Xb, Yb = X[b], Y[b]          # indexing with an index tensor selects these 64 examples: (64, N, 2)

    if NOISE > 0:
        # Training with input noise (Sanchez-Gonzalez et al. 2020):
        # the input state is slightly perturbed, the target remains the true next state.
        # Since Y is the difference, the noise has to be subtracted there:
        #   (Xb + eps) + (Yb - eps) = Xb + Yb = true next state.
        # The network thereby learns to pull slightly wrong states back towards the true
        # solution. Without this, small errors grow without bound during the rollout.
        eps = NOISE * x_std * torch.randn_like(Xb)   # randn_like: normally distributed random numbers, shape like Xb
        Xb, Yb = Xb + eps, Yb - eps

    # Prediction of the network (normalised)
    pred = model((Xb - x_mean) / x_std)

    # Loss function: mean squared error between prediction and normalised target.
    # The result is a tensor with a single number.
    loss = ((pred - (Yb - y_mean) / y_std) ** 2).mean()

    # The three standard lines of every torch training loop:
    opt.zero_grad()     # (1) clear the gradients from the previous iteration (they would otherwise be added up)
    loss.backward()     # (2) autograd: compute the derivative of loss with respect to all network
                        #     parameters (backpropagation). Stored in the parameters.
    opt.step()          # (3) move the parameters one step against the gradient
    sched.step()        # adjust the learning rate for the next iteration

    if it % 500 == 0 or it == 3999:
        # loss.item() turns the 1-element tensor into a plain number. ":.2e" = scientific notation.
        print(f"  it {it:5d}  one-step loss (normalised) {loss.item():.2e}")


# ================================================================ Rollout and evaluation
# torch.no_grad(): inside this block no computation graph for derivatives is built
# (saves memory and time; no training happens in the test).
# ((I think that the meaning of this is: model_step is also called during training, but during training also the derivatives are
# computed since one needs them for backpropagation.))
# "with ... :" is like try-with-resources in Java: it applies only to the indented block.
with torch.no_grad():
    U = test[:, 0]              # initial states of the 20 test trajectories, (20, N, 2)
    roll = [U]
    for _ in range(T):
        # Autoregressive: the network receives its own previous output as input.
        # The FV solver is no longer used here.
        U = model_step(model, U)
        roll.append(U)
    roll = torch.stack(roll, 1)               # (20, T+1, N, 2), same shape as test

# Relative L2 error of the deviation h-1, per time step, averaged over the test trajectories.
# roll[..., 0]: "..." means "all leading dimensions", 0 selects h. Shape (20, T+1, N).
# .norm(dim=2): Euclidean norm over the cells -> (20, T+1). .mean(0): mean over trajectories -> (T+1,).
err_h = ((roll[..., 0] - test[..., 0]).norm(dim=2) / (test[..., 0] - 1).norm(dim=2)).mean(0)

# Mass drift: |total mass(t) - total mass(0)|. Mass = sum of h * dx.
# test[:, :1, :, 0] is the initial state; ":1" instead of "0" keeps the time dimension
# (length 1) for broadcasting.
mass_drift = (roll[..., 0].sum(2) - test[:, :1, :, 0].sum(2)).abs().mean(0) * dx
for t in [1, 10, 25, 50, 100]:
    print(f"  rollout step {t:3d}: rel. L2 error of (h-1) = {err_h[t]:.3f}, |mass drift| = {mass_drift[t]:.2e}")

# Figure: water depth of the first test trajectory at four points in time, solver vs. GNN.
fig, axes = plt.subplots(1, 4, figsize=(16, 3.5), sharey=True)
for ax, t in zip(axes, [0, 25, 50, 100]):
    ax.plot(x, test[0, t, :, 0], "k-", label="FV solver")      # black solid line
    ax.plot(x, roll[0, t, :, 0], "r--", label="GNN rollout")   # red dashed line
    ax.set_title(f"t = {t * DT:.2f} (step {t})")
    ax.set_xlabel("x")
axes[0].set_ylabel("h")
axes[0].legend()
plt.tight_layout()

# File name next to the script, with the noise strength in the name, e.g. swe_gnn_1d_noise0.01.png
out = __file__.replace(".py", f"_noise{NOISE:g}.png")
plt.savefig(out, dpi=120)
print("figure:", out)
