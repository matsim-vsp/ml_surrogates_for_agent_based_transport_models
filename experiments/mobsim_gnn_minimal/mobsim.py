"""
Small MATSim-like queue simulation ("mobsim"). It is the TEACHER for mobsim_gnn.py.

Everything that both the teacher and the learned model need lives here:
  - World : the fixed input (network, vehicles, departure times, routes)
  - State : where every vehicle is right now, plus the bookkeeping of moving it
  - Teacher : the hand-written rules that decide which vehicles leave their link
  - run() : the time loop

The central idea: ONE time step (1 second) consists of
    leaves = decide(state)      # which vehicles leave their link now?  -> yes/no per vehicle
    state.advance(leaves)       # move them to the next link of THEIR OWN route
The teacher and the neural network differ only in "decide". "advance" knows the routes and
guarantees that no vehicle is lost, duplicated, or turns into a wrong link.

Rules of the teacher (simplified from the MATSim queue model):
  1. A vehicle needs at least the free speed travel time on a link.
  2. FIFO: only the vehicle at the head of the queue can leave.
  3. Flow capacity limits how many vehicles per second leave a link.
  4. Storage capacity: a vehicle can only enter a link that has space (-> spillback).
  5. If several links compete for the same space, the order is random.
  6. OPTIONAL (holes=True): space freed at the downstream end of a link travels backwards with
     15 km/h and only then becomes available at the upstream end.
Differences from MATSim: at most one vehicle leaves a link per second (all flow capacities
here are below 1 veh/s), there is no buffer at the link end, no traffic lights, one vehicle type.

Notes for Java programmers (numpy):
  - A numpy array is like double[] or double[][], but operations work on the whole array:
    "a + b" adds all entries, "a > 3" returns a boolean array.
  - a[idx] with an integer array idx is a lookup for all entries of idx at once:
    Java: for i: result[i] = a[idx[i]].
  - a[mask] with a boolean array keeps the entries where mask is true.
  - np.bincount(idx, minlength=n) counts how often each of 0..n-1 occurs in idx.
"""

import numpy as np

CELL = 7.5              # metres of road that one vehicle occupies in a jam
HOLE_SPEED = 15 / 3.6   # m/s, speed of the backward travelling holes
HIST = 80               # seconds of entry/exit history that a State remembers per link
T_END = 1800            # simulated seconds
PEAK = 600              # vehicles depart during the first PEAK seconds


class World:
    """Several independent random networks, stored as one big disconnected network.

    Putting many networks into one set of arrays lets us simulate them simultaneously.

    Each network has five columns of nodes, and links only go from one column to the next. So
    there are diverges and merges, but no cycles (and thus no gridlock).
    The first link of each route is a "source link" with practically unlimited storage, where
    vehicles wait if they cannot get into the network.
    """

    def __init__(self, n_networks, rng):
        # we encode objects in the fortran way ... one array per property; properties at same position belong to same link:
        length, speed, cap, storage, is_source, net_of_link = [], [], [], [], [], []

        # same with vehicles ... one array per property; properties at same position belong to same vehicle:
        departureTimes, routes, net_of_veh = [], [], []

        def add_link(L, source):
            # we encode objects in the fortran way ... one array per property; properties at same position belong to same link:
            length.append(L)
            speed.append(rng.uniform(30, 60) / 3.6)
            cap.append(rng.uniform(0.35, 0.6) if source else rng.uniform(0.2, 0.6))  # veh/s
            storage.append(10_000 if source else int(L / CELL))
            is_source.append(source)
            net_of_link.append(net)      # "net" is known where this here is called
            return len(length) - 1                  # index of the new link

        for net in range(n_networks):

            # the following generates a somewhat random network:
            sizes = [rng.integers(2, 4) for _ in range(5)]         # nodes per column (2 or 3)
            out = {}                                # (column, node) -> list of (link, next node)
            sources = [add_link(75.0, True) for _ in range(sizes[0])]
            for c in range(4):
                conn = rng.random((sizes[c], sizes[c + 1])) < 0.6  # random connections
                for i in range(sizes[c]):           # every node needs an outgoing link ...
                    if not conn[i].any(): conn[i, rng.integers(sizes[c + 1])] = True
                for j in range(sizes[c + 1]):       # ... and an incoming link
                    if not conn[:, j].any(): conn[rng.integers(sizes[c]), j] = True
                for i in range(sizes[c]):
                    out[c, i] = []
                    for j in range(sizes[c + 1]):
                        if conn[i, j]:
                            link1 = add_link(rng.uniform(75, 300), False)   # one new link per connection
                            out[c, i].append((link1, j))

            # there are n_networks in parallel, as explained earlier.  Each of these has demand:

            # Demand: each source has its own departure rate; routes are random walks. Each
            # node has its own random preferences, so that some links get more demand.
            pref = {k: rng.dirichlet(np.ones(len(v))) for k, v in out.items()}
            for s, src in enumerate(sources):
                n = rng.poisson(rng.uniform(0.1, 0.4) * PEAK)
                for t in np.sort(rng.integers(0, PEAK, n)):
                    route, node = [src], s
                    for c in range(4):
                        link, node_next = out[c, node][rng.choice(len(pref[c, node]), p=pref[c, node])]
                        route.append(link)
                        node = node_next
                    departureTimes.append(t); routes.append(route); net_of_veh.append(net)

        # I think that the following just converts the regular arrays into numpy arrays:
        self.length, self.speed = np.array(length), np.array(speed)
        self.cap, self.storage = np.array(cap), np.array(storage)
        self.is_source = np.array(is_source)
        self.net_of_link, self.net_of_veh = np.array(net_of_link), np.array(net_of_veh)
        self.freespeedTtime = np.ceil(self.length / self.speed)    # free speed travel time, full seconds
        self.departureTimes = np.array(departureTimes)                        # departure time per vehicle

        # Routes as link indices, shape (vehicles, 5). The extra column -1 means "arrived".
        self.routes = np.concatenate([np.array(routes), -np.ones((len(routes), 1), int)], 1)

        self.n_links, self.n_veh = len(length), len(departureTimes)

class State:
    """Current position of all vehicles, and the history of link entries and exits."""

    def __init__(self, world):
        self.world = world
        self.time = 0

        # state of vehicles:
        self.posIdx = np.full(world.n_veh, -1)                 # index within the route; -1 = not departed
        self.enterTime = np.zeros(world.n_veh)                  # time of entering the current link
        self.seq = np.zeros(world.n_veh)                    # running number: order of link entries

        self.counter = 0

        # state of links:
        self.nVehsOnLinks = np.zeros(world.n_links, int)             # number of vehicles on each link

        # cumulative number of entries/exits per link at the start of each second
        self.cum_in = np.zeros((T_END + HIST + 2, world.n_links), np.int32)
        self.cum_out = np.zeros((T_END + HIST + 2, world.n_links), np.int32)
        self.last_exit = np.full(world.n_links, -1000.0)

        # RESULT: enter_times[v, k] = time when v enters the k-th link of its route
        # (the last column is the arrival time); nan = did not happen.
        self.enter_times = np.full((world.n_veh, world.routes.shape[1]), np.nan)
        self.overfull = 0                               # entries into a link that was already full
        self._put( np.where(world.departureTimes == 0)[0] )
        self._refresh()

    def _put(self, v):
        """Vehicles v enter the next link of their route (or arrive)."""
        # Presumably, v is an array, i.e. all vehicles of that time step at once

        # increase route index by one:
        self.posIdx[v] += 1

        # link id of next link in route
        links = self.world.routes[v, self.posIdx[v]]

        # memorize link enter time globally ...
        self.enter_times[v, self.posIdx[v]] = self.time

        # ... and for vehicle:
        self.enterTime[v] = self.time

        # sequence of intersection crossings. arange is 0,1,2,3,...
        self.seq[v] = self.counter + np.arange(len(v))
        self.counter += len(v)

        links = links[links >= 0]
        # (links>-0 returns something like [True,False,True]; in consequence, this is links[[True,False,True]],
        # and array[[..]] has a special meaning)

        n = np.bincount(links, minlength=self.world.n_links)
        # array that contains for each link the number of entering vehicles

        self.overfull += np.maximum(0, np.minimum(n, self.nVehsOnLinks + n - self.world.storage)).sum()
        self.nVehsOnLinks += n
        self.cum_in[self.time + HIST] += n

    def _refresh(self):
        """Collects the vehicles that are currently on links, and their order on the link."""
        w = self.world
        on = self.posIdx >= 0
        on[on] = w.routes[on, self.posIdx[on]] >= 0
        self.veh = np.where(on)[0]                      # indices of the active vehicles
        self.link = w.routes[self.veh, self.posIdx[self.veh]]          # current link
        self.next = w.routes[self.veh, self.posIdx[self.veh] + 1]      # next link, -1 = arrival
        # ahead = number of vehicles in front on the same link: sort by (link, seq), then
        # subtract the position at which the block of each link starts.
        order = np.lexsort((self.seq[self.veh], self.link))
        sorted_links = self.link[order]
        self.ahead = np.empty(len(order), int)
        self.ahead[order] = np.arange(len(order)) - np.searchsorted(sorted_links, sorted_links)

    def advance(self, leavingVehicles):
        """leaves: boolean per ACTIVE vehicle. Moves vehicles and goes to the next second."""
        w = self.world
        i = self.time + HIST
        self.time += 1
        self.cum_in[i + 1], self.cum_out[i + 1] = self.cum_in[i], self.cum_out[i]
        n = np.bincount(self.link[leavingVehicles], minlength=w.n_links)
        self.nVehsOnLinks -= n
        self.cum_out[i + 1] += n
        self.last_exit[n > 0] = self.time - 1
        # Move in FIFO order of the previous links; random order between the links.
        v = self.veh[leavingVehicles]
        self._put(v[np.argsort(self.enterTime[v], kind="stable")])
        self._put(np.where(w.departureTimes == self.time)[0])
        self._refresh()


class Teacher:
    """The handwritten rules. This is the part the neural network has to learn."""
    # (this is the pre-existing mobsim!!)

    def __init__(self, world, rng, holes=False):
        self.rng, self.holes = rng, holes
        self.acc = np.ones(world.n_links)               # accumulated flow capacity
        self.hole_time = np.ceil(world.length / HOLE_SPEED).astype(int)
        self.links = np.arange(world.n_links)

    def decide(self, state):
        world = state.world
        # Rule 3: capacity accumulates until one full vehicle is allowed.
        self.acc = np.where(self.acc < 1, self.acc + world.cap, self.acc)
        # Rule 4: free space per link; rule 6: exits of the last hole_time seconds still block.
        space = world.storage - state.nVehsOnLinks

        # falls wir holes verwenden (machen wir erstmal nicht):
        if self.holes:
            i = state.time + HIST
            recent = state.cum_out[i] - state.cum_out[np.maximum(i - self.hole_time, 0), self.links]
            space = np.where(world.is_source, space, space - recent)

        # Rules 1, 2, 3
        ready = (state.ahead == 0) & (state.time >= state.enterTime[state.veh] + world.freespeedTtime[state.link]) & (self.acc[state.link] >= 1 - 1e-9)

        # Rule 5: random order among the candidates for the same next link. A candidate may go
        # if fewer than "space" candidates come before it.
        cand = self.rng.permutation(np.where(ready)[0])
        nxt = state.next[cand]
        order = np.argsort(nxt, kind="stable")
        rank = np.empty(len(cand), int)
        rank[order] = np.arange(len(cand)) - np.searchsorted(nxt[order], nxt[order])
        ok = (nxt < 0) | (rank < space[nxt])            # arrivals never need space
        leaves = np.zeros(len(state.veh), bool)
        leaves[cand[ok]] = True
        self.acc[state.link[leaves]] -= 1
        return leaves


def run(world, teacher, observer=None):

    state = State(world)
    while state.time < T_END:
        leavingVehicles = teacher.decide(state)
        if observer is not None:
            observer(state, leavingVehicles)
        state.advance(leavingVehicles)
    return state


# ================================================================ Self-test
# Run with:  python mobsim.py
# The test runs a small fixed scenario and compares the result with numbers that were recorded
# from a version known to be correct. If you change the rules of the teacher ON PURPOSE, the
# numbers change too; then check the new behaviour and replace the reference numbers.

def self_test():
    rng = np.random.default_rng(1000)                   # fixed seeds -> always the same scenario
    world = World(4, rng)
    state = run(world, Teacher(world, np.random.default_rng(1)))
    arrived = np.isfinite(state.enter_times[:, -1])

    # Checks that must hold for any correct version:
    assert arrived.all(), f"{(~arrived).sum()} vehicles did not arrive"
    assert state.overfull == 0, f"{state.overfull} entries into full links"
    # Checks against the recorded reference (they catch changes that give no error message):
    assert world.n_links == 75, f"network changed: {world.n_links} links instead of 75"
    assert world.n_veh == 1503, f"demand changed: {world.n_veh} vehicles instead of 1503"
    total = np.nansum(state.enter_times)                # sum of all link entry times
    assert total == 3294401.0, f"dynamics changed: sum of entry times {total} instead of 3294401"
    print("self-test passed")


if __name__ == "__main__":         # true only when this file is started directly, not when imported
    self_test()
