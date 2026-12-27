"""
Learned mobsim for MATSim car traffic, trained on the events of one MATSim run (Cottbus commuters).

What the script does:
  1. Reads the result of read_matsim.py (network, and for each car trip: departure time, route,
     and the time at which MATSim let the car enter each link of its route).
  2. REPLAY: steps through the morning peak second by second and reconstructs, from the MATSim
     events, the state of the traffic (which car is on which link, in which order, ...). For each
     second and each car the MATSim "decision" is known: did the car move to the next link of its
     route in this second, yes or no?  As a check, the replay must reproduce MATSim exactly.
  3. TRAINING: a graph neural network (GNN) learns these yes/no decisions (morning peak only).
  4. TEST: the GNN simulates the AFTERNOON peak on its own. It only gets network, departure
     times and routes. The result is written as MATSim events and compared with MATSim.

The structure is the same as in experiments/mobsim_gnn_minimal (there the teacher was a
hand-written queue model, here it is MATSim):
    leaves = decide(state)      # which cars leave their link in this second? -> yes/no per car
    state.advance(leaves)       # move them to the next link of THEIR OWN route
"advance" is fixed code: it knows the routes and guarantees that no car is lost. Everything
else (free speed, flow capacity, storage capacity, spillback, ...) has to come from the data.

Usage:   python matsim_gnn.py cottbus.car.pkl [seed]       (needs numpy, torch, matplotlib, pandas)
Notes for Java programmers: see experiments/mobsim_gnn_minimal (numpy, torch).
"""

import os
import pickle
import sys
import time

import matplotlib
matplotlib.use("Agg")                   # draw into files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = 7.5              # MATSim "effectivecellsize": metres of road per car in a jam
SCALE = 0.7             # flowCapacityFactor = storageCapacityFactor of the Cottbus run
HIST = 80               # seconds of entry/exit history per link that the GNN sees
BIN = 5                 # ... in bins of 5 seconds
MORNING = (6 * 3600, 10 * 3600)         # training window [s]; all morning trips are inside
AFTERNOON = (15 * 3600, 19 * 3600)      # test window [s]; all afternoon trips are inside


# ================================================================ Input data

class World:
    """The fixed input: network, and the car trips (departure time + route) inside a time window.

    As in mobsim_gnn_minimal, objects are stored "one array per property":
    link l has length[l], freespeed[l], ...; trip v has departureTimes[v], routes[v], ...
    """

    def __init__(self, data, window):
        links = data["net"]["links"]
        self.length = links["length"].to_numpy()
        self.freespeed = links["freespeed"].to_numpy()
        self.freespeedTtime = self.length / self.freespeed                  # seconds
        self.cap = links["capacity"].to_numpy() / 3600 * SCALE              # cars per second
        lanes = links["permlanes"].to_numpy()
        self.storage = np.maximum(self.length * lanes / CELL * SCALE, 1.0)  # cars
        self.link_id = links["link_id"].to_numpy()
        self.n_links = len(self.length)

        # all car trips that depart inside the window
        trips = [(person, k, trip) for person, person_trips in data["trips"].items()
                 for k, trip in enumerate(person_trips) if window[0] <= trip[0] < window[1]]
        self.person = [p for p, k, t in trips]
        self.departureTimes = np.array([t[0] for p, k, t in trips], int)
        longest = max(len(t[1]) for p, k, t in trips)
        # routes[v] = link indices of the route, then -1 ("arrived"), padded with -1
        self.routes = np.full((len(trips), longest + 1), -1)
        # MATSim result: matsim_times[v, k] = time when trip v entered the k-th link of its route
        # (k = 0: "vehicle enters traffic"); the column after the last link = "vehicle leaves traffic"
        self.matsim_times = np.full((len(trips), longest + 1), np.nan)
        for v, (p, k, (t_dep, seq, t_arr)) in enumerate(trips):
            self.routes[v, :len(seq)] = [l for l, t in seq]
            self.matsim_times[v, :len(seq)] = [t for l, t in seq]
            self.matsim_times[v, len(seq)] = t_arr
        self.n_veh = len(trips)
        self.window = window


# ================================================================ State of the traffic

class State:
    """Where every car is right now, and a short history of link entries and exits.

    Same as mobsim.State in mobsim_gnn_minimal, except that the history is a ring buffer of the
    last HIST seconds (the full history of a day would not fit into memory for 10,000 links).
    """

    def __init__(self, world):
        w = self.world = world
        self.time = w.window[0]
        self.posIdx = np.full(w.n_veh, -1)              # index within the route; -1 = not departed
        self.enterTime = np.zeros(w.n_veh)              # time of entering the current link
        self.seq = np.zeros(w.n_veh)                    # running number: order of link entries
        self.counter = 0
        self.nVehsOnLinks = np.zeros(w.n_links, int)
        # ring buffer: cum_in[t % (HIST+1)] = number of entries into each link before second t
        self.cum_in = np.zeros((HIST + 1, w.n_links), np.int64)
        self.cum_out = np.zeros((HIST + 1, w.n_links), np.int64)
        self.last_exit = np.full(w.n_links, -1e6)
        # RESULT, same layout as world.matsim_times
        self.enter_times = np.full(w.routes.shape, np.nan)
        self.overfull = 0                               # entries into a link that was already full
        self._put(np.where(w.departureTimes == self.time)[0])
        self._refresh()

    def history(self, seconds_ago):
        """(cum_in, cum_out) as they were 'seconds_ago' seconds ago (0 <= seconds_ago <= HIST)."""
        i = (self.time - seconds_ago) % (HIST + 1)
        return self.cum_in[i], self.cum_out[i]

    def _put(self, v):
        """Cars v enter the next link of their route (or arrive)."""
        self.posIdx[v] += 1
        links = self.world.routes[v, self.posIdx[v]]
        self.enter_times[v, self.posIdx[v]] = self.time
        self.enterTime[v] = self.time
        self.seq[v] = self.counter + np.arange(len(v))
        self.counter += len(v)
        links = links[links >= 0]                       # arrived cars are on no link
        n = np.bincount(links, minlength=self.world.n_links)
        self.overfull += np.maximum(0, np.minimum(n, self.nVehsOnLinks + n - self.world.storage)).sum()
        self.nVehsOnLinks += n
        self.cum_in[self.time % (HIST + 1)] += n

    def _refresh(self):
        """Collects the cars that are currently on links, and their order on the link."""
        w = self.world
        on = self.posIdx >= 0
        on[on] = w.routes[on, self.posIdx[on]] >= 0
        self.veh = np.where(on)[0]                      # indices of the active cars
        self.link = w.routes[self.veh, self.posIdx[self.veh]]           # current link
        self.next = w.routes[self.veh, self.posIdx[self.veh] + 1]       # next link, -1 = arrival
        # ahead = number of cars in front on the same link (sort by link, then by entry order)
        order = np.lexsort((self.seq[self.veh], self.link))
        sorted_links = self.link[order]
        self.ahead = np.empty(len(order), int)
        self.ahead[order] = np.arange(len(order)) - np.searchsorted(sorted_links, sorted_links)

    def advance(self, leaves):
        """leaves: boolean per ACTIVE car. Moves cars and goes to the next second."""
        w = self.world
        old = self.time % (HIST + 1)
        self.time += 1
        new = self.time % (HIST + 1)
        self.cum_in[new], self.cum_out[new] = self.cum_in[old], self.cum_out[old]
        n = np.bincount(self.link[leaves], minlength=w.n_links)
        self.nVehsOnLinks -= n
        self.cum_out[new] += n
        self.last_exit[n > 0] = self.time - 1
        v = self.veh[leaves]
        self._put(v[np.argsort(self.enterTime[v], kind="stable")])     # FIFO order of entry
        self._put(np.where(w.departureTimes == self.time)[0])
        self._refresh()


class Replay:
    """The MATSim "decisions", read off the events: car v leaves its link in second t
    if MATSim lets it enter the next link (or arrive) at time t + 1.

    Exception: in a few cases (56 of 33,302 morning trips in Cottbus) MATSim moves a car over
    two links within the same second. Our State moves a car at most one link per second, so
    such a car is one second late; "<=" lets it catch up as soon as possible.
    """

    def decide(self, state):
        w = state.world
        return w.matsim_times[state.veh, state.posIdx[state.veh] + 1] <= state.time + 1


def run(world, decider, observer=None):
    """Time loop over the window. observer(state, leaves) is called every second."""
    state = State(world)
    while state.time < world.window[1]:
        leaves = decider.decide(state)
        if observer is not None:
            observer(state, leaves)
        state.advance(leaves)
    return state


# ================================================================ Features (input of the GNN)

def features(state):
    """Vehicle features, link features, current link and next link of each active car.

    The graph has two types of nodes, links and cars. Each car is connected with its current
    link and with the next link of its route (this is how the route enters the model).
    """
    w = state.world
    # --- cars
    over = state.time - state.enterTime[state.veh] - w.freespeedTtime[state.link]
    veh = np.stack([
        np.clip(over, -3, 3) / 3,                       # seconds after the free speed time, fine
        np.clip(over, -60, 60) / 60,                    # ... and coarse
        np.minimum(state.ahead, 3) / 3,                 # cars ahead on the same link, fine
        np.minimum(state.ahead, 100) / 20,              # ... and coarse
        state.next < 0,                                 # the next move is the arrival
        state.posIdx[state.veh] == 0,                   # still on the departure link
    ], 1)
    # --- links
    cum_in = np.stack([state.history(s)[0] for s in range(0, HIST + 1, BIN)])
    cum_out = np.stack([state.history(s)[1] for s in range(0, HIST + 1, BIN)])
    since = state.time - state.last_exit
    space = w.storage - state.nVehsOnLinks
    link = np.concatenate([
        np.stack([
            np.log(w.length / 100), w.freespeedTtime / 60, w.cap, np.log(w.storage),
            state.nVehsOnLinks / w.storage,
            np.clip(space, -2, 4) / 4,                  # free space in cars, fine
            np.minimum(space, 40) / 40,                 # ... and coarse
            np.minimum(since, 10) / 10,                 # seconds since the last exit
            np.minimum(since * w.cap, 3),               # the same, relative to the capacity
        ], 1),
        -np.diff(cum_in, axis=0).T,                     # entries in each 5 s bin of the last 80 s
        -np.diff(cum_out, axis=0).T,                    # exits in each 5 s bin
    ], 1)
    return veh.astype(np.float32), link.astype(np.float32), state.link, state.next


N_VEH_FEAT, N_LINK_FEAT = 6, 9 + 2 * HIST // BIN


def mlp(i, o, hidden=64):
    """Small multi-layer perceptron: i inputs -> hidden -> hidden -> o outputs.
    nn.Linear(a, b) is y = W x + c with a learnable b x a matrix W and vector c; nn.SiLU is a smooth
    non-linearity. It acts on the last dimension: (V, i) -> (V, o), the same MLP for every row."""
    return nn.Sequential(nn.Linear(i, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, o))


class MobsimGNN(nn.Module):
    """Same model as in mobsim_gnn_minimal: message passing between cars and links.

    One round: (1) each car sends a message to its current and to its next link, (2) each link
    sums up the messages ("who is on me, who wants to enter?"), (3) each car reads both links.
    After two rounds a car also knows about its competitors for the next link.

    Notation in the comments below:
      V = number of active cars in the snapshot, L = number of links in the snapshot,
      dd = length of the latent vectors (48). "(V, dd)" means a tensor with V rows and dd columns,
      like double[V][d] in Java.
    """

    def __init__(self, dd=48, rounds=2):
        # Constructor. It only CREATES the sub-networks (with random weights); the computation
        # itself happens in forward(). nn.Module is the torch base class for everything that has
        # learnable parameters; all sub-networks stored as attributes (self.xxx) are found
        # automatically by model.parameters(), which the optimizer in train() needs.
        super().__init__()                                  # constructor of nn.Module (like super() in Java)

        # Encoders: translate the hand-made input features into latent vectors of length dd.
        #   veh_enc:  N_VEH_FEAT (= 6) numbers per car   -> dd numbers per car
        #   link_enc: N_LINK_FEAT (= 41) numbers per link -> dd numbers per link
        # After this, cars and links "speak the same language" (vectors of length dd), so that
        # they can be combined in the message passing below.
        self.veh_enc = mlp(N_VEH_FEAT, dd)
        self.link_enc = mlp(N_LINK_FEAT, dd)

        # Two message MLPs per round. Each computes a message of dd numbers:
        #   msg_cur[k]:  the message that the car sends to its CURRENT link ("I am on you").
        #                Input: car vector and vector of the current link, side by side (2dd).
        #   msg_next[k]: the message that the car sends to its NEXT link ("I want to enter you").
        #                Input: only the car vector (dd).
        # nn.ModuleList is a list of MLPs that torch knows about (a plain Python list
        # would hide their parameters from the optimizer).
        # [... for _ in range(rounds)] creates "rounds" (= 2) MLPs, each with its own weights.
        self.msg_cur = nn.ModuleList( [ mlp(2 * dd, dd) for _ in range(rounds) ] )
        self.msg_next = nn.ModuleList( [ mlp(dd, dd) for _ in range(rounds) ] )

        # One link-update MLP per round. Input: the link's own vector, the sum of the messages
        # from the cars ON the link, and the sum of the messages from the cars that want to
        # ENTER the link (3dd numbers). Output: a correction of the link vector (dd numbers).
        self.link_upd = nn.ModuleList([mlp(3 * dd, dd) for _ in range(rounds)])

        # One car-update MLP per round. Input: the car's own vector, the vector of its current
        # link and the vector of its next link (3dd numbers). Output: a correction of the car
        # vector (dd numbers).
        self.veh_upd = nn.ModuleList([mlp(3 * dd, dd) for _ in range(rounds)])

        # Decoder: car vector (dd numbers) -> 1 number per car, the "logit" of the decision.
        self.dec = mlp(dd, 1)

    def forward(self, vehs, links, cur_link_idx, nxt_link_idx):
        """One number per car (logit); sigmoid(logit) = probability of moving on in this second.

        vehs: (V, N_VEH_FEAT)   features of the cars, see features()
        links: (L, N_LINK_FEAT)  features of the links
        cur_link_idx: (V,)  index of the current link of each car (row in "links")
        nxt_link_idx: (V,)  index of the next link of each car on its route; -1 = the next step is the arrival
        Called as model(vehs, links, cur_link_idx, nxt_link_idx); torch then calls forward().
        """

        # torch.cat( [A,B], 0 ) puts B underneath A.  torch.cat( [A,B], 1 ) puts B to the right of A.

        # --- Encode
        vv = self.veh_enc(vehs)                               # car vectors, (V, dd)

        # Die nächsten beiden Code-Zeilen sind im Grunde ll=self.link_enc(links). Ausser dass unten noch ein
        # "Pseudo-Link" drangehängt wird, und die arrivals von -1 auf dieses neue Pseudo-Link umgepointert
        # werden.

        # Link vectors, (L, dd), plus one extra row of zeros at the end: a pseudo-link "arrived".
        # torch.cat([a, b]) stacks a on top of b (along the rows); vv.shape[1] is dd.
        ll = torch.cat([self.link_enc(links), torch.zeros(1, vv.shape[1])])  # (L + 1, dd); last row = "arrived"

        # Cars whose next step is the arrival (nxt_link_idx = -1) get the pseudo-link as their "next link".
        # torch.where(condition, a, b) is element-wise "condition ? a : b"; ll.shape[0] - 1 = L
        # is the index of the last row.
        nxt_link_idx = torch.where(nxt_link_idx < 0, ll.shape[0] - 1, nxt_link_idx)

        # --- Process: "rounds" (= 2) rounds of message passing.
        # In round k the three MLPs of that round are used. All three steps (messages, link
        # update, car update) must happen inside the same round, in this order, because round 2
        # builds on the result of round 1.
        for k in range(len(self.msg_cur)):                  # k = 0, 1
            f_m_cur = self.msg_cur[k]                       # message MLP (to current link) of round k
            f_m_next = self.msg_next[k]                     # message MLP (to next link) of round k
            f_l = self.link_upd[k]                          # link-update MLP of round k
            f_v = self.veh_upd[k]                           # car-update MLP of round k

            # (1) Messages from cars to links.
            # ll[cur_link_idx] picks for every car the vector of its current link: (V, dd).
            #   Java: for c: ll_cur[c] = ll[cur_link_idx[c]].
            # torch.cat([vv, ll[cur_link_idx]], 1) puts car vector and link vector side by side: (V, 2dd).
            #   to_cur  = message to the current link, computed from (V, 2dd), result (V, dd)
            #   to_next = message to the next link, computed from the car vector alone, (V, dd)
            to_cur = f_m_cur( torch.cat([ vv, ll[cur_link_idx] ], 1) )
            to_next = f_m_next( vv )

            # (2) Each link sums up the messages it receives.
            # torch.zeros_like(ll) is a zero tensor of the same shape as ll, (L + 1, dd).
            # .index_add(0, cur_link_idx, to_cur) adds row c of to_cur to row cur_link_idx[c]:
            #   Java: for c: sum_cur[cur_link_idx[c]] += to_cur[c].
            sum_cur = torch.zeros_like(ll).index_add(0, cur_link_idx, to_cur)     # "who is on me?"
            sum_next = torch.zeros_like(ll).index_add(0, nxt_link_idx, to_next)   # "who wants to enter me?"

            # (3) Link update. The link sees its old vector and both sums, (L + 1, 3dd), and the
            # MLP computes a correction that is ADDED to the old vector ("residual connection":
            # the layer only has to learn a change, which makes training more stable).
            ll = ll + f_l(torch.cat([ll, sum_cur, sum_next], 1))

            # (4) Car update. The car sees its old vector, its (updated) current link and its
            # (updated) next link, (V, 3dd); again a residual correction.
            # Through the next link, a car learns in round 2 about the OTHER cars that want to
            # enter the same link in round 1, i.e. about its competitors at the merge.
            vv = vv + f_v(torch.cat([vv, ll[cur_link_idx], ll[nxt_link_idx]], 1))

        # --- Decode: (V, dd) -> (V, 1); [:, 0] takes the only column -> (V,), one logit per car.
        # The logit is any real number; sigmoid(logit) = 1 / (1 + exp(-logit)) turns it into a
        # probability between 0 and 1 (done in Learned.decide and inside the loss function).
        return self.dec(vv)[:, 0]


class Learned:
    """Uses the GNN in place of MATSim: same interface as Replay."""

    def __init__(self, model, seed):
        self.model, self.gen = model, torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def decide(self, state):
        if len(state.veh) == 0:
            return np.zeros(0, bool)
        p = torch.sigmoid(self.model(*map(torch.as_tensor, features(state))))
        return (torch.rand(len(p), generator=self.gen) < p).numpy()     # throw the dice


# ================================================================ Training

def compact(veh, link, cur, nxt):
    """Keeps only the links that some car is on or wants to enter (saves memory)."""
    used, inverse = np.unique(np.concatenate([cur, nxt[nxt >= 0]]), return_inverse=True)
    new_cur = inverse[:len(cur)]
    new_nxt = np.full(len(nxt), -1)
    new_nxt[nxt >= 0] = inverse[len(cur):]
    return veh, link[used], new_cur, new_nxt


def make_data(world, every=3, seed=0):
    """Replays MATSim; stores (features, MATSim decision) at randomly chosen seconds."""
    rng, data = np.random.default_rng(seed), []

    def observer(state, leaves):
        if len(state.veh) > 0 and rng.random() < 1 / every:
            parts = compact(*features(state)) + (leaves.astype(np.float32),)
            data.append([torch.as_tensor(a) for a in parts])

    return run(world, Replay(), observer), data


def train(model, data, iterations, lr, batch=4, seed=0):
    """Trains the model on the MATSim decisions.

    data:       list of snapshots from make_data(); each snapshot is
                [veh features, link features, cur, nxt, y], with y = 1.0 if MATSim moved the car
                on in this second, else 0.0 (one entry per car).
    iterations: number of training steps (each step looks at "batch" snapshots).
    lr:         learning rate = step size of the optimizer at the beginning.
    """
    # Random number generator with a fixed seed, so that every run picks the same snapshots.
    rng = np.random.default_rng(seed)

    # Optimizer "Adam": changes the parameters (weights) of the model step by step, such that
    # the loss gets smaller. It is a variant of gradient descent that adapts the step size for
    # each parameter separately. model.parameters() = all weights of all MLPs of the model.
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # Learning-rate schedule: the step size goes from lr down to 0 along a cosine curve over
    # "iterations" steps. Large steps at the beginning, fine tuning at the end.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iterations)

    # Loss function for yes/no decisions ("binary cross-entropy"). For one car with model
    # output z (logit) and MATSim decision y (0 or 1), with p = sigmoid(z):
    #     loss = -( y * log(p) + (1 - y) * log(1 - p) )
    # i.e. small if the model gave a high probability to what MATSim actually did.
    # "WithLogits": the function applies the sigmoid itself (numerically more stable).
    # The result is the mean over all cars of the batch.
    loss_fn = nn.BCEWithLogitsLoss()

    log = []                                    # loss of every iteration, for the printout

    for it in range(iterations):                # one training step per iteration

        # --- Build a batch: "batch" (= 4) random snapshots are combined into ONE big graph.
        # The graphs do not touch each other ("disconnected"), so the result is the same as
        # computing them one by one, but torch can compute them in one go (faster).
        # For this, the link indices of the k-th snapshot are shifted by the number of links of
        # the snapshots before it ("offset"), so that they point to the right rows after
        # stacking the link tables.
        parts, offset = [], 0
        for k in rng.integers(0, len(data), batch):     # "batch" random snapshot numbers
            veh, link, cur, nxt, y = data[k]             # unpack the snapshot
            # cur + offset: shift all current-link indices.
            # nxt: shift as well, but keep -1 ("arrived") as -1 (torch.where = "?:" per element).
            # After stacking, -1 refers to the pseudo-link "arrived" that forward() appends.
            parts.append((veh, link, cur + offset, torch.where(nxt < 0, -1, nxt + offset), y))
            offset += len(link)                          # number of links in this snapshot

        # zip(*parts) regroups the list of 4 tuples into 5 groups (all veh, all link, all cur,
        # all nxt, all y); torch.cat stacks each group into one tensor.
        veh, link, cur, nxt, y = (torch.cat(p) for p in zip(*parts))

        # --- Forward pass: model output for all cars of the batch, then the loss.
        # model(...) calls MobsimGNN.forward(...). torch records every operation, so that it
        # can compute the derivatives afterwards ("autograd").
        loss = loss_fn(model(veh, link, cur, nxt), y)

        # --- Backward pass and parameter update: the three standard lines of every torch training.
        opt.zero_grad()     # set the stored derivatives of the last step to zero
        loss.backward()     # compute d(loss)/d(parameter) for every parameter (backpropagation)
        # Safety measure: if the derivatives are very large (all together longer than 1.0 as a
        # vector), scale them down to length 1.0. Prevents single bad batches from throwing
        # the parameters far off.
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()          # change the parameters a little against the derivative ("downhill")
        sched.step()        # reduce the learning rate according to the cosine schedule

        # --- Progress output
        log.append(loss.item())                 # .item() turns a 1-element tensor into a Python float
        if (it + 1) % 1000 == 0:                # every 1000 iterations: mean loss of the last 500
            print(f"  iteration {it + 1}: loss {np.mean(log[-500:]):.5f}", flush=True)


# ================================================================ Output and evaluation

def write_events(state, filename):
    """Writes the simulated car movements as a MATSim events file (only car events, sorted by time)."""
    w, rows = state.world, []
    for v in range(w.n_veh):
        times, person = state.enter_times[v], w.person[v]
        n = int((w.routes[v] >= 0).sum())
        rows.append((times[0], 0, f'type="vehicle enters traffic" person="{person}" '
                     f'link="{w.link_id[w.routes[v, 0]]}" vehicle="{person}" networkMode="car" relativePosition="1.0"'))
        for k in range(1, n):
            if np.isfinite(times[k]):
                rows.append((times[k], 1, f'type="left link" vehicle="{person}" link="{w.link_id[w.routes[v, k - 1]]}"'))
                rows.append((times[k], 2, f'type="entered link" vehicle="{person}" link="{w.link_id[w.routes[v, k]]}"'))
        if np.isfinite(times[n]):
            rows.append((times[n], 3, f'type="vehicle leaves traffic" person="{person}" '
                         f'link="{w.link_id[w.routes[v, n - 1]]}" vehicle="{person}" networkMode="car" relativePosition="1.0"'))
    rows.sort(key=lambda r: (r[0], r[1]))
    import gzip
    with gzip.open(filename, "wt") as f:
        f.write('<?xml version="1.0" encoding="utf-8"?>\n<events version="1.0">\n')
        for t, _, text in rows:
            f.write(f'\t<event time="{t:.1f}" {text}  />\n')
        f.write("</events>\n")


def link_times(times):
    """Travel time of each trip on each link of its route (shape like routes, minus one column)."""
    return np.diff(times, axis=1)


def binned(world, times, minutes=15):
    """Mean link travel time per (link, entry interval); nan where fewer than 5 cars."""
    tt, ent = link_times(times).ravel(), times[:, :-1].ravel()
    links = world.routes[:, :-1].ravel()
    ok = np.isfinite(tt) & (links >= 0)
    nbins = int((world.window[1] - world.window[0]) / 60 / minutes) + 1
    key = links[ok] * nbins + ((ent[ok] - world.window[0]) // (60 * minutes)).astype(int)
    n = np.bincount(key, minlength=world.n_links * nbins)
    total = np.bincount(key, tt[ok], minlength=world.n_links * nbins)
    return np.where(n >= 5, total / np.maximum(n, 1), np.nan)


def counts(world, times):
    """Number of cars entering each link per hour (like traffic counts)."""
    ent, links = times[:, 1:-1].ravel(), world.routes[:, 1:-1].ravel()
    ok = np.isfinite(ent) & (links >= 0)
    nh = int((world.window[1] - world.window[0]) / 3600)
    key = links[ok] * nh + np.minimum((ent[ok] - world.window[0]) // 3600, nh - 1).astype(int)
    return np.bincount(key, minlength=world.n_links * nh)


def compare(name, world, times):
    """How far the simulated times are from MATSim (world.matsim_times)."""
    ref = world.matsim_times
    a, b = binned(world, times), binned(world, ref)
    ok = np.isfinite(a) & np.isfinite(b)
    ca, cb = counts(world, times), counts(world, ref)
    busy = cb >= 50
    trip, trip_ref = np.nanmax(times, 1) - world.departureTimes, np.nanmax(ref, 1) - world.departureTimes
    # bins in which MATSim is congested: mean link time more than 1.5 times the free speed time
    nbins = len(a) // world.n_links
    congested = ok & (b > 1.5 * np.repeat(np.ceil(world.freespeedTtime), nbins) + 2)
    res = dict(
        link15_mae=np.mean(abs(a - b)[ok]), link15_r=np.corrcoef(a[ok], b[ok])[0, 1],
        congested_bins=congested.sum(), congested_mae=np.mean(abs(a - b)[congested]),
        congested_mean_matsim=np.mean(b[congested]),
        count_mae_busy=np.mean(abs(ca - cb)[busy]), count_mean_busy=np.mean(cb[busy]),
        trip_mae=np.nanmean(abs(trip - trip_ref)),
        trip_mean=np.nanmean(trip), trip_mean_matsim=np.nanmean(trip_ref),
        arrived=np.isfinite(times[np.arange(world.n_veh), (world.routes >= 0).sum(1)]).mean())
    print(f"{name:28s}" + "  ".join(f"{k}={v:.4g}" for k, v in res.items()), flush=True)
    return res


def free_flow(world):
    """Baseline without congestion: each link takes its free speed travel time (rounded up)."""
    steps = np.where(world.routes[:, :-1] >= 0, np.ceil(world.freespeedTtime[world.routes[:, :-1]]), np.nan)
    steps[:, 0] = 1                                     # from the departure link to the next one
    times = world.departureTimes[:, None] + np.concatenate([np.zeros((world.n_veh, 1)), np.nancumsum(steps, 1)], 1)
    times[np.isnan(world.matsim_times)] = np.nan
    return times


def plot(world, gnn_times, filename):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    x, y = binned(world, world.matsim_times), binned(world, gnn_times)
    top = np.nanpercentile(np.concatenate([x, y]), 99.9) * 1.05
    ax[0].plot([0, top], [0, top], color="0.6", lw=1)
    ax[0].scatter(x, y, s=6, alpha=0.4, color="#2a78d6", lw=0)
    ax[0].set(title="link travel time per 15 min (afternoon)", xlabel="MATSim [s]", ylabel="GNN [s]",
              xlim=(0, top), ylim=(0, top))
    grid = np.arange(*world.window, 60)
    for times, name, c, lw in [(world.matsim_times, "MATSim", "black", 2.5), (gnn_times, "GNN", "#2a78d6", 1.5)]:
        arr = np.nan_to_num(np.nanmax(times, 1), nan=1e9)
        ax[1].plot(grid / 3600, [((world.departureTimes <= t) & (arr > t)).sum() for t in grid],
                   color=c, lw=lw, label=name)
    ax[1].set(title="cars under way", xlabel="time [h]", ylabel="cars")
    ax[1].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(filename, dpi=130)


# ================================================================ Main program

def main():
    # Optional second argument: random seed for torch (weight initialisation, training order).
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    torch.manual_seed(seed)
    start = time.time()
    clock = lambda text: print(f"[{time.time() - start:5.0f} s] {text}", flush=True)
    data = pickle.load(open(sys.argv[1], "rb"))
    morning, afternoon = World(data, MORNING), World(data, AFTERNOON)
    clock(f"{morning.n_links} links; {morning.n_veh} trips in the morning, {afternoon.n_veh} in the afternoon")
    replay, snapshots = make_data(morning)

    # --- 1. Replay: must reproduce MATSim exactly
    same = np.mean(np.all((replay.enter_times == morning.matsim_times) |
                          (np.isnan(replay.enter_times) & np.isnan(morning.matsim_times)), 1))
    clock(f"replay of the morning: {same:.2%} of the trips are reproduced exactly; "
          f"{replay.overfull} entries into full links (MATSim allows them after stuckTime)")

    # --- 2. Training on the morning
    clock(f"{len(snapshots)} training snapshots, {sum(len(s[4]) for s in snapshots)} decisions")
    model = MobsimGNN()
    train(model, snapshots, 6000, 2e-3)
    torch.save(model.state_dict(), os.path.join(HERE, "model_cottbus.pt"))
    clock("trained")

    # --- 3. Test: simulate the afternoon from departures and routes only
    gnn = run(afternoon, Learned(model, 0))
    clock("afternoon simulated by the GNN")
    compare("free speed (no congestion)", afternoon, free_flow(afternoon))
    compare("GNN", afternoon, gnn.enter_times)
    print(f"entries into full links: GNN {gnn.overfull}, MATSim replay of the afternoon "
          f"{run(afternoon, Replay()).overfull}")
    write_events(gnn, os.path.join(HERE, "gnn_afternoon.output_events.xml.gz"))
    plot(afternoon, gnn.enter_times, os.path.join(HERE, "cottbus_afternoon.png"))
    clock("done")


if __name__ == "__main__":
    main()
