import sys, pickle, numpy as np
d = pickle.load(open(sys.argv[1], "rb")); net, legs, trips = d["net"], d["legs"], d["trips"]
same_route = same_n = 0; dep_diff = []; tt = []; nlinks = []; first_mismatch = None
used = set()
for person, n, dep, route in legs:
    tr = trips[person][n]
    ev_links = np.array([l for l, t in tr[1]])
    used.update(ev_links.tolist())
    same_n += 1
    if len(ev_links) == len(route) and (ev_links == route).all(): same_route += 1
    elif first_mismatch is None: first_mismatch = (person, n, route[:8], ev_links[:8], len(route), len(ev_links))
    dep_diff.append(tr[0] - dep if dep is not None else np.nan); tt.append(tr[2] - tr[0]); nlinks.append(len(route))
dep_diff = np.array(dep_diff)
print("legs", same_n, "same link sequence", same_route, same_route / same_n)
print("first mismatch", first_mismatch)
print("enters traffic - plan dep_time: quantiles", np.nanpercentile(dep_diff, [0, 1, 50, 99, 100]) if np.isfinite(dep_diff).any() else "no planned dep_time in plans")
print("links per route median/max", np.median(nlinks), max(nlinks), "travel time median h", np.median(tt) / 3600)
print("distinct links used by cars", len(used))
deps = np.array([t[0] for v in trips.values() for t in v])
print("departures per hour", np.bincount((deps // 3600).astype(int)))
