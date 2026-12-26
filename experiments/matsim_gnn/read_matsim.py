"""
Reads the output of one MATSim run with matsim-tools and keeps only what the learned mobsim needs,
for CAR traffic.

Input  (MATSim output files; .zst, .gz or plain XML all work):
  output_network.xml.zst   links with length, freespeed, capacity, lanes
  output_plans.xml.zst     selected plan of every person: car legs with departure time and route
  output_events.xml.zst    what really happened: when each car entered each link
Output: "<run>.car.pkl" with three parts (see the end of the file):
  net    the links as a pandas table, plus link_index: link id -> row number
  legs   one entry per car leg: (person, number of the car leg, planned dep_time, route)
  trips  per person with car legs: list of (enters-traffic time, [(link, enter time), ...], leaves-traffic time)

matsim-tools (pip install matsim-tools; import matsim) reads the files as a stream, so even the
events file (several GB uncompressed) does not have to fit into memory.

Notes for Java programmers:
  - dict is HashMap; list is ArrayList; "x in d" is d.containsKey(x).
  - A pandas DataFrame is a table; net.links["length"] is one column (like a double[]).
  - A "generator" (a function with "yield", e.g. matsim.event_reader) is like an Iterator: the
    for loop asks it for one element at a time.
"""

import glob
import sys
import time
import pickle

import numpy as np
import matsim


def hms(text):
    """'07:33:06' -> 27186.0 seconds."""
    h, m, s = text.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def read_network(path):
    """Links as a pandas table; link_index maps a MATSim link id to its row number."""
    net = matsim.read_network(path, skip_attributes=True)
    links = net.links.reset_index(drop=True)
    # Note: matsim-tools does not read "capperiod" from <links>. In the Dresden runs it is 01:00:00,
    # so "capacity" is in vehicles per hour.
    link_index = {link_id: i for i, link_id in enumerate(links["link_id"])}
    return dict(links=links, nodes=net.nodes, link_index=link_index)


def read_car_legs(path, link_index):
    """Car legs of the selected plans, in the order of the plan.

    Returns a list of (person, number of the car leg within the person's plan, planned departure
    time, route as an array of link indices). The route starts with the departure link and ends
    with the arrival link, as in MATSim.
    """
    legs = []
    # plan_reader yields (person element, plan element) as XML elements (xml.etree.ElementTree)
    for person, plan in matsim.plan_reader(path, selected_plans_only=True):
        if plan is None:
            continue
        n = 0
        for leg in plan.iter("leg"):            # all <leg> elements of the plan, in order
            if leg.attrib["mode"] != "car":
                continue
            route = leg.find("route")           # <route type="links" ...>id1 id2 id3</route>
            links = np.array([link_index[l] for l in route.text.split()])
            # Newer MATSim versions write the planned departure time into the leg; older ones do not.
            dep = hms(leg.attrib["dep_time"]) if "dep_time" in leg.attrib else None
            legs.append((person.attrib["id"], n, dep, links))
            n += 1
    return legs


CAR_EVENT_TYPES = ["vehicle enters traffic", "entered link", "vehicle leaves traffic"]


def car_owner(vehicle, car_persons):
    """Person who drives this vehicle by car, or None if it is not a car.

    Newer MATSim scenarios give each person one vehicle per mode, e.g. "100_car", "100_bike".
    Older ones (e.g. Cottbus 2016) use the person id as vehicle id.
    """
    if vehicle.endswith("_car"):
        return vehicle[:-len("_car")]
    return vehicle if vehicle in car_persons else None


def read_car_events(path, link_index, car_persons):
    """For each person with car legs: list of car trips;
    a trip = [enters-traffic time, [(link, enter time)...], leaves-traffic time].

    car_persons: ids of persons that have car legs in their selected plan.
    The departure link has no "entered link" event; its time is the "vehicle enters traffic"
    time. The arrival link is entered with an "entered link" event.
    """
    trips = {}
    # event_reader yields each event as a dict, e.g. {"time": 25200.0, "type": "entered link",
    # "vehicle": "100_car", "link": "12345"}
    for event in matsim.event_reader(path, types=CAR_EVENT_TYPES):
        veh = car_owner(event["vehicle"], car_persons)
        if veh is None:
            continue
        t, link = event["time"], link_index[event["link"]]
        if event["type"] == "vehicle enters traffic":
            trips.setdefault(veh, []).append([t, [(link, t)], None])
        elif event["type"] == "entered link":
            trips[veh][-1][1].append((link, t))
        else:                                   # vehicle leaves traffic
            trips[veh][-1][2] = t
    return trips


if __name__ == "__main__":
    # Usage:  python read_matsim.py <MATSim output folder> <name of the result file>
    # e.g.    python read_matsim.py .../cottbus/commuter-...-2016-03-18/output cottbus
    folder, name = sys.argv[1], sys.argv[2]
    start = time.time()
    clock = lambda text: print(f"[{time.time() - start:6.0f} s] {text}", flush=True)

    def find(kind):
        """The file '<anything>output_<kind>.xml<.gz or .zst>' in the folder (with or without run prefix)."""
        files = glob.glob(f"{folder}/*output_{kind}.xml*")
        assert len(files) == 1, f"expected one output_{kind} file in {folder}, found {files}"
        return files[0]

    net = read_network(find("network"))
    clock(f"network: {len(net['links'])} links")
    legs = read_car_legs(find("plans"), net["link_index"])
    car_persons = {l[0] for l in legs}
    clock(f"plans: {len(legs)} car legs of {len(car_persons)} persons")
    trips = read_car_events(find("events"), net["link_index"], car_persons)
    clock(f"events: {sum(len(v) for v in trips.values())} car trips of {len(trips)} persons")
    with open(f"{name}.car.pkl", "wb") as f:
        pickle.dump(dict(net=net, legs=legs, trips=trips), f)
    clock("saved")
