"""
Minimal learned mobsim: a graph neural network (GNN) replaces the rules of the queue model.

What the script does:
  1. The queue model in mobsim.py (the "teacher") produces training data on random networks.
  2. The GNN learns, for each vehicle and each second, the probability that the vehicle moves
     to the next link of its own route within this second.
  3. TEST A: the GNN simulates networks it has never seen, only from network, departure times
     and routes. The resulting link travel times are compared with the teacher.
  4. TEST B: the teacher gets an additional rule (backward travelling holes). The same GNN is
     trained further with data from the new teacher; not a single line of model code changes.

What is NOT learned (see State.advance in mobsim.py): the vehicle follows its route, and no
vehicle gets lost. Everything else (free speed travel time, FIFO, flow capacity, storage
capacity, spillback, merging) has to come from the data. The inputs of the network are,
however, chosen by hand such that these rules can be expressed (see features()).

Usage:   python mobsim_gnn.py          (needs numpy, torch, matplotlib)

The torch basics (tensors, nn.Module, training loop) are explained in
experiments/swe_gnn_minimal/swe_gnn_1d.py. Here only the new things are explained.
"""

import os
import time

import matplotlib
matplotlib.use("Agg")                   # draw into files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from mobsim import HIST, State, Teacher, World, run

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = 5                                 # the history of a link is given in bins of 5 seconds


# ================================================================ Graph and features

def features(state):
    """Translates a State into the input of the GNN.

    The graph has two types of nodes: the links and the vehicles. Each vehicle is connected
    with (1) the link on which it is and (2) the next link of its route. The second connection
    is how the route gets into the model.
    Returns (vehicle features, link features, current link, next link).
    """
    w = state.world
    # --- vehicles
    over = state.time - state.enterTime[state.veh] - w.freespeedTtime[state.link]         # seconds since the free speed time ended
    veh = np.stack([
        np.clip(over, -3, 3) / 3,                       # fine resolution around zero ...
        np.clip(over, -60, 60) / 60,                    # ... and coarse resolution
        np.minimum(state.ahead, 3) / 3,                     # vehicles ahead, fine ...
        state.ahead / 20,                                   # ... and coarse
        state.next < 0,                                     # the next move is the arrival
    ], 1)
    # --- links
    i = state.time + HIST
    steps = i - np.arange(0, HIST + 1, BIN)             # now, 5 s ago, 10 s ago, ...
    since = state.time - state.last_exit                           # seconds since the last exit
    space = w.storage - state.nVehsOnLinks
    link = np.concatenate([
        np.stack([
            w.length / 300, w.freespeedTtime / 30, w.cap, w.is_source,
            np.where(w.is_source, 0, state.nVehsOnLinks / w.storage),
            np.clip(space, -2, 4) / 4,                  # free space in vehicles, fine
            np.minimum(space, 40) / 40,                 # and coarse
            np.minimum(since, 10) / 10,
            np.minimum(since * w.cap, 3),               # the same, relative to the capacity
        ], 1),
        -np.diff(state.cum_in[steps], axis=0).T,            # entries in each 5 s bin of the last 80 s
        -np.diff(state.cum_out[steps], axis=0).T,           # exits in each 5 s bin
    ], 1)
    return veh.astype(np.float32), link.astype(np.float32), state.link, state.next


N_VEH_FEAT, N_LINK_FEAT = 5, 9 + 2 * HIST // BIN


# ================================================================ Neural network

def mlp(i, o, hidden=64):
    return nn.Sequential(nn.Linear(i, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, o))


class MobsimGNN(nn.Module):
    """Encode - process - decode, with message passing between vehicles and links.

    One round of message passing:
      (1) each vehicle sends a message to its current link and one to its next link,
      (2) each link sums up the messages: "who is on me, and who wants to enter?",
      (3) each vehicle reads its current link and its next link.
    After two rounds a vehicle also knows about its competitors for the next link.
    """

    def __init__(self, d=48, rounds=2):
        super().__init__()
        self.veh_enc, self.link_enc = mlp(N_VEH_FEAT, d), mlp(N_LINK_FEAT, d)
        self.msg = nn.ModuleList([mlp(2 * d, 2 * d) for _ in range(rounds)])
        self.link_upd = nn.ModuleList([mlp(3 * d, d) for _ in range(rounds)])
        self.veh_upd = nn.ModuleList([mlp(3 * d, d) for _ in range(rounds)])
        self.dec = mlp(d, 1)

    def forward(self, veh, link, cur, nxt):
        """Returns one number per vehicle (logit); sigmoid(logit) = probability of moving."""
        v = self.veh_enc(veh)
        # One extra link at the end represents "arrived". Index -1 (= last entry) points to it.
        l = torch.cat([self.link_enc(link), torch.zeros(1, v.shape[1])])
        nxt = torch.where(nxt < 0, l.shape[0] - 1, nxt)
        for f_m, f_l, f_v in zip(self.msg, self.link_upd, self.veh_upd):
            to_cur, to_next = f_m(torch.cat([v, l[cur]], 1)).chunk(2, 1)
            # index_add: for all vehicles k: sum_cur[cur[k]] += to_cur[k]
            sum_cur = torch.zeros_like(l).index_add(0, cur, to_cur)
            sum_next = torch.zeros_like(l).index_add(0, nxt, to_next)
            l = l + f_l(torch.cat([l, sum_cur, sum_next], 1))
            v = v + f_v(torch.cat([v, l[cur], l[nxt]], 1))
        return self.dec(v)[:, 0]


class Learned:
    """Uses the GNN in place of the Teacher: same interface, decide(state) -> yes/no."""

    def __init__(self, model, seed):
        self.model, self.gen = model, torch.Generator().manual_seed(seed)

    @torch.no_grad()                    # no derivatives needed when simulating
    def decide(self, s):
        p = torch.sigmoid(self.model(*map(torch.as_tensor, features(s))))
        return (torch.rand(len(p), generator=self.gen) < p).numpy()     # throw the dice


# ================================================================ Training

def make_data(seeds, holes, networks=8, every=5):
    """Runs the teacher; stores (features, decision of the teacher) at randomly chosen seconds."""
    data = []
    for seed in seeds:
        rng = np.random.default_rng(seed)

        def observer(s, leaves):
            if len(s.veh) > 0 and rng.random() < 1 / every:
                data.append([   torch.as_tensor(a) for a in (*features(s), leaves.astype(np.float32))   ])

        world = World(networks, rng)
        run(world, Teacher(world, rng, holes), observer)
    return data


def train(model, data, iterations, lr, seed=0, batch=4):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iterations)
    loss_fn = nn.BCEWithLogitsLoss()    # standard loss for yes/no decisions
    log = []
    for it in range(iterations):
        # A batch: several snapshots are combined into one large disconnected graph.
        parts, offset = [], 0
        for k in rng.integers(0, len(data), batch):
            veh, link, cur, nxt, y = data[k]
            parts.append((veh, link, cur + offset, torch.where(nxt < 0, -1, nxt + offset), y))
            offset += len(link)
        veh, link, cur, nxt, y = (torch.cat(p) for p in zip(*parts))
        loss = loss_fn(model(veh, link, cur, nxt), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        log.append(loss.item())
        if (it + 1) % 1000 == 0:
            print(f"  iteration {it + 1}: loss {np.mean(log[-500:]):.5f}", flush=True)


# ================================================================ Evaluation

def link_times(s):
    """Travel time of each vehicle on each link of its route, shape (vehicles, 5)."""
    return np.diff(s.enter_times, axis=1)


def fifo_violations(s):
    """Share of link exits where a vehicle leaves before one that entered the link earlier."""
    w, bad, total = s.world, 0, 0
    enter, leave = s.enter_times[:, :-1].ravel(), s.enter_times[:, 1:].ravel()
    links = w.routes[:, :-1].ravel()
    ok = np.isfinite(leave)
    for l in range(w.n_links):
        m = ok & (links == l)
        e, x = enter[m], leave[m]
        # vehicle a overtakes if some b has entered strictly earlier but leaves strictly later
        bad += ((e[:, None] > e[None]) & (x[:, None] < x[None])).any(1).sum()
        total += m.sum()
    return bad / total


def binned(s, world):
    """Mean travel time per (link, 5 minute entry interval); nan if fewer than 5 vehicles."""
    tt, ent = link_times(s).ravel(), s.enter_times[:, :-1].ravel()
    ok = np.isfinite(tt)
    key = world.routes[:, :-1].ravel()[ok] * 6 + np.minimum(ent[ok] // 300, 5).astype(int)
    n = np.bincount(key, minlength=world.n_links * 6)
    total = np.bincount(key, tt[ok], minlength=world.n_links * 6)
    return np.where(n >= 5, total / np.maximum(n, 1), np.nan)


def compare(name, s, ref):
    """Prints how far simulation s is from the reference simulation ref (same world)."""
    w = ref.world
    a, b = link_times(s), link_times(ref)
    ba, bb = binned(s, w), binned(ref, w)
    ok = np.isfinite(ba) & np.isfinite(bb)
    ta, tb = s.enter_times[:, -1] - w.departureTimes, ref.enter_times[:, -1] - w.departureTimes
    result = dict(
        veh_link_mae=np.nanmean(abs(a - b)),            # per vehicle and link
        bin_mae=np.mean(abs(ba - bb)[ok]),              # per link and 5 minutes
        bin_r=np.corrcoef(ba[ok], bb[ok])[0, 1],
        trip_mae=np.nanmean(abs(ta - tb)),              # per vehicle, entire trip
        trip_mean=np.nanmean(ta), trip_mean_ref=np.nanmean(tb),
        arrived=np.isfinite(ta).mean(),
        fifo=fifo_violations(s), overfull=s.overfull / np.isfinite(s.enter_times[:, 1:-1]).sum())
    print(f"{name:34s}" + "  ".join(f"{k}={v:.4g}" for k, v in result.items()), flush=True)
    return result


def free_flow(world):
    """Baseline without any congestion: each link takes its free speed travel time."""
    s = State(world)
    s.enter_times[:] = np.cumsum(np.concatenate(
        [world.departureTimes[:, None], world.freespeedTtime[world.routes[:, :-1]]], 1), 1)
    return s


def plot(filename, title, ref, sims):
    """Scatter plots (link x 5 min travel times) and number of vehicles in the network."""
    w = ref.world
    fig, ax = plt.subplots(1, len(sims) + 1, figsize=(4.4 * (len(sims) + 1), 4.2))
    x = binned(ref, w)
    top = np.nanmax([np.nanmax(binned(s, w)) for _, s in sims] + [np.nanmax(x)]) * 1.05
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    for a, (name, s), c in zip(ax, sims, colors):
        a.plot([0, top], [0, top], color="0.6", lw=1)
        a.scatter(x, binned(s, w), s=9, alpha=0.5, color=c, lw=0)
        a.set(title=name, xlabel="teacher: link travel time [s]", ylabel="model: link travel time [s]",
              xlim=(0, top), ylim=(0, top))
    grid = np.arange(0, 1800, 10)
    for (name, s), c in zip([("teacher", ref)] + sims, ["black"] + colors):
        arr = np.nan_to_num(s.enter_times[:, -1], nan=1e9)
        ax[-1].plot(grid / 60, [((w.departureTimes <= t) & (arr > t)).sum() for t in grid], color=c, label=name,
                    lw=2.5 if name == "teacher" else 1.5)
    ax[-1].set(title="vehicles under way (all test networks)", xlabel="time [min]", ylabel="vehicles")
    ax[-1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, filename), dpi=130)


# ================================================================ Main program

def main():
    torch.manual_seed(0)
    start = time.time()

    clock = lambda text: print(f"[{time.time() - start:5.0f} s] {text}", flush=True)
    # (this defines a lambda function that takes text as input, and writes that together with a time stamp)

    # Test networks: the seeds 1000.. are never used for training.
    test_world = World(16, np.random.default_rng(1000))
    print(f"test: {test_world.n_links} links, {test_world.n_veh} vehicles, 16 networks")

    def teacher_run(seed, holes):
        return run(test_world, Teacher(test_world, np.random.default_rng(seed), holes))

    # ---------------- Test A
    clock("generating data with teacher A (standard queue model)")
    data_a = make_data(range(24), holes=False)              # 24 * 8 = 192 networks
    clock(f"training on {len(data_a)} snapshots, {sum(d[4].numel() for d in data_a)} decisions")
    model = MobsimGNN()
    train(model, data_a, 8000, 2e-3)
    torch.save(model.state_dict(), os.path.join(HERE, "model_a.pt"))
    clock("TEST A: roll-out on unseen networks, compared with teacher A")
    ref_a = teacher_run(1, False)
    gnn_a = run(test_world, Learned(model, 0))
    compare("free speed (no congestion)", free_flow(test_world), ref_a)
    compare("teacher A, other random seed", teacher_run(2, False), ref_a)
    compare("GNN trained on A", gnn_a, ref_a)
    plot("test_a.png", "Test A: unseen networks, standard queue model", ref_a, [("GNN trained on A", gnn_a)])

    # ---------------- Test B
    clock("generating data with teacher B (with backward travelling holes)")
    data_b = make_data(range(100, 106), holes=True)         # 6 * 8 = 48 networks
    clock(f"continuing the training on {len(data_b)} snapshots of teacher B")
    ref_b = teacher_run(1, True)
    train(model, data_b, 3000, 1e-3)
    torch.save(model.state_dict(), os.path.join(HERE, "model_b.pt"))
    clock("TEST B: roll-out on unseen networks, compared with teacher B")
    gnn_b = run(test_world, Learned(model, 0))
    compare("free speed (no congestion)", free_flow(test_world), ref_b)
    compare("teacher B, other random seed", teacher_run(2, True), ref_b)
    compare("teacher A (old rules)", ref_a, ref_b)
    compare("GNN trained on A only", gnn_a, ref_b)
    compare("GNN after further training on B", gnn_b, ref_b)
    plot("test_b.png", "Test B: the teacher has a new rule (backward travelling holes)", ref_b,
         [("GNN trained on A only", gnn_a), ("GNN after further training on B", gnn_b)])
    clock("done")


if __name__ == "__main__":
    main()
