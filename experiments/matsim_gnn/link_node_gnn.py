"""
Very simple structure for the learned mobsim: one link update, then one node update.

Everything except the model (reading, replay, training, test) is taken unchanged from matsim_gnn.py.

Usage:   python link_node_gnn.py cottbus.car.pkl [seed]       (cottbus.car.pkl: see read_matsim.py)
Results are written to the folder link_node_out<seed>, next to this file.
"""
import os
import sys

import torch
import torch.nn as nn

import matsim_gnn
from matsim_gnn import N_LINK_FEAT, N_VEH_FEAT, mlp


class LinkNodeGNN(nn.Module):
    """One pass, two steps (same inputs and output as MobsimGNN; names as there):

    Link update (car <-> CURRENT link): "may I leave?"  Earliest exit, flow capacity, cars ahead.
    Node update (car <-> NEXT link):    "may I enter?"  Space on the next link, competitors.

    After the link update, the car vector contains the state of the car's own link. Therefore the
    message to the next link tells it not only THAT a car wants to enter, but also whether it can leave.
    """

    def __init__(self, dd=48):
        super().__init__()
        self.veh_enc = mlp(N_VEH_FEAT, dd)          # car features  -> car vector
        self.link_enc = mlp(N_LINK_FEAT, dd)        # link features -> link vector
        # link update
        self.msg_cur = mlp(dd, dd)                  # message car -> current link
        self.link_upd_cur = mlp(2 * dd, dd)         # link reads: itself, sum of messages
        self.veh_upd_cur = mlp(2 * dd, dd)          # car reads: itself, current link
        # node update
        self.msg_next = mlp(dd, dd)                 # message car -> next link
        self.link_upd_next = mlp(2 * dd, dd)
        self.veh_upd_next = mlp(2 * dd, dd)
        # car vector -> one number (logit of "moves on in this second")
        self.dec = mlp(dd, 1)

    def forward(self, vehs, links, cur_link_idx, nxt_link_idx):
        vv = self.veh_enc(vehs)                                               # (V, dd)
        ll = torch.cat([self.link_enc(links), torch.zeros(1, vv.shape[1])])   # (L + 1, dd); last row = "arrived"
        nxt_link_idx = torch.where(nxt_link_idx < 0, ll.shape[0] - 1, nxt_link_idx)

        # --- Link update: cars and their CURRENT link
        sum_cur = torch.zeros_like(ll).index_add(0, cur_link_idx, self.msg_cur(vv))
        ll = ll + self.link_upd_cur(torch.cat([ll, sum_cur], 1))
        vv = vv + self.veh_upd_cur(torch.cat([vv, ll[cur_link_idx]], 1))

        # --- Node update: cars and their NEXT link
        sum_next = torch.zeros_like(ll).index_add(0, nxt_link_idx, self.msg_next(vv))
        ll = ll + self.link_upd_next(torch.cat([ll, sum_next], 1))
        vv = vv + self.veh_upd_next(torch.cat([vv, ll[nxt_link_idx]], 1))

        return self.dec(vv)[:, 0]


if __name__ == "__main__":
    # Run the main program of matsim_gnn.py, but with the model of this file and another output folder.
    seed = sys.argv[2] if len(sys.argv) > 2 else "0"
    matsim_gnn.MobsimGNN = LinkNodeGNN
    matsim_gnn.HERE = os.path.join(matsim_gnn.HERE, "link_node_out" + seed)
    os.makedirs(matsim_gnn.HERE, exist_ok=True)
    matsim_gnn.main()
