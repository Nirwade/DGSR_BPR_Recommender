#!/usr/bin/env python
# -*- coding: utf-8 -*-

import dgl
import pandas as pd
import numpy as np
import datetime
import argparse
from dgl.sampling import select_topk
import torch
import os
from dgl import save_graphs
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')

# --------------------------
# Helper Functions
# --------------------------

def cal_order(data):
    data = data.sort_values(['time'], kind='mergesort')
    data['order'] = range(len(data))
    return data

def cal_u_order(data):
    data = data.sort_values(['time'], kind='mergesort')
    data['u_order'] = range(len(data))
    return data

def refine_time(data):
    data = data.sort_values(['time'], kind='mergesort')
    time_seq = data['time'].values
    time_gap = 1
    for i in range(len(time_seq) - 1):
        if time_seq[i] >= time_seq[i + 1]:
            time_seq[i + 1] += time_gap
            time_gap += 1
    data['time'] = time_seq
    return data


# --------------------------
# Graph Construction
# --------------------------

def generate_graph(data):
    data = data.groupby('user_id', group_keys=False).apply(refine_time)
    data = data.groupby('user_id', group_keys=False).apply(cal_order)
    data = data.groupby('item_id', group_keys=False).apply(cal_u_order)

    user = data['user_id'].values
    item = data['item_id'].values
    time = data['time'].values

    graph_data = {
        ('item','by','user'): (torch.tensor(item), torch.tensor(user)),
        ('user','pby','item'): (torch.tensor(user), torch.tensor(item))
    }

    graph = dgl.heterograph(graph_data)
    # heterogeneous bipartite graph

    graph.edges['by'].data['time'] = torch.LongTensor(time)
    graph.edges['pby'].data['time'] = torch.LongTensor(time)
    # Each edge = interaction with timestamp

    return graph


# --------------------------
# Dynamic Subgraph Generation
# --------------------------

def generate_user(user, data, graph, item_max_length, user_max_length,
                  train_path, test_path, k_hop=3, val_path=None):

    data_user = data[data['user_id'] == user].sort_values('time')

    u_time = data_user['time'].values
    u_seq = data_user['item_id'].values
    # sequence dependency on time

    split_point = len(u_seq) - 1

    train_num = 0
    test_num = 0

    if len(u_seq) < 3:
        return 0, 0

    for j in range(len(u_time) - 1):
        #Each step = one training sample

        if j == 0:
            continue

        start_t = u_time[0] if j < item_max_length else u_time[j - item_max_length]
        # only recent interactions are considered for subgraph construction
        sub_u_eid = (graph.edges['by'].data['time'] < u_time[j+1]) & \
                    (graph.edges['by'].data['time'] >= start_t)

        sub_i_eid = (graph.edges['pby'].data['time'] < u_time[j+1]) & \
                    (graph.edges['pby'].data['time'] >= start_t)

        # keep edges within the time window 
        # dynamic graph snapshot for each training sample
        sub_graph = dgl.edge_subgraph(
            graph,
            edges={'by': sub_u_eid, 'pby': sub_i_eid},
            relabel_nodes=False
        )

        u_temp = torch.tensor([user])
        his_user = torch.tensor([user])

        graph_i = select_topk(sub_graph, item_max_length, weight='time', nodes={'user': u_temp})
        # Select top-K most recent neighbors
        i_temp = torch.unique(graph_i.edges(etype='by')[0])
        his_item = i_temp.clone()

        edge_i = [graph_i.edges['by'].data[dgl.NID]]
        edge_u = []

        # multi-hop collaborative signal
        for _ in range(k_hop - 1):

            graph_u = select_topk(sub_graph, user_max_length, weight='time', nodes={'item': i_temp})

            u_temp = np.setdiff1d(
                torch.unique(graph_u.edges(etype='pby')[0]),
                his_user
            )[-user_max_length:]

            graph_i = select_topk(sub_graph, item_max_length, weight='time', nodes={'user': u_temp})

            his_user = torch.unique(torch.cat([torch.tensor(u_temp), his_user]))

            i_temp = np.setdiff1d(
                torch.unique(graph_i.edges(etype='by')[0]),
                his_item
            )

            his_item = torch.unique(torch.cat([torch.tensor(i_temp), his_item]))

            edge_i.append(graph_i.edges['by'].data[dgl.NID])
            edge_u.append(graph_u.edges['pby'].data[dgl.NID])

        all_edge_u = torch.unique(torch.cat(edge_u)) if edge_u else torch.tensor([])
        all_edge_i = torch.unique(torch.cat(edge_i))

        fin_graph = dgl.edge_subgraph(
            sub_graph,
            edges={'by': all_edge_i, 'pby': all_edge_u}
        )

        target = u_seq[j+1]
        last_item = u_seq[j]
        # sequential prediction task: predict next item based on current item and subgraph context

        u_alis = torch.tensor([user])
        last_alis = torch.tensor([last_item])

        if j < split_point - 1:
            save_graphs(
                f"{train_path}/{user}/{user}_{j}.bin",
                fin_graph,
                {'user': torch.tensor([user]), 'target': torch.tensor([target]),
                 'u_alis': u_alis, 'last_alis': last_alis}
            )
            train_num += 1

        if j == split_point - 2:
            save_graphs(
                f"{val_path}/{user}/{user}_{j}.bin",
                fin_graph,
                {'user': torch.tensor([user]), 'target': torch.tensor([target]),
                 'u_alis': u_alis, 'last_alis': last_alis}
            )

        if j == split_point - 1:
            save_graphs(
                f"{test_path}/{user}/{user}_{j}.bin",
                fin_graph,
                {'user': torch.tensor([user]), 'target': torch.tensor([target]),
                 'u_alis': u_alis, 'last_alis': last_alis}
            )
            test_num += 1

    return train_num, test_num


# --------------------------
# Main Execution
# --------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='sample')
    parser.add_argument('--item_max_length', type=int, default=50)
    parser.add_argument('--user_max_length', type=int, default=50)
    parser.add_argument('--k_hop', type=int, default=2)
    opt = parser.parse_args()

    data_path = f'./Data/{opt.data}.csv'
    graph_path = f'./Data/{opt.data}_graph'

    print("--- DIAGNOSTICS START ---")

    data = pd.read_csv(data_path)
    print("1. Raw data:", len(data))

    data = data[['user_id', 'item_id', 'time']]
    data = data.dropna().astype(int)
    print("2. Clean data:", len(data))

    data = data.groupby('user_id').apply(refine_time).reset_index(drop=True)
    print("3. After refine_time:", len(data))

    print("--- DIAGNOSTICS END ---")

    if os.path.exists(graph_path):
        os.remove(graph_path)

    print("Building graph...")
    graph = generate_graph(data)
    save_graphs(graph_path, graph)

    train_path = f'Newdata/{opt.data}/train'
    val_path = f'Newdata/{opt.data}/val'
    test_path = f'Newdata/{opt.data}/test'

    for path in [train_path, val_path, test_path]:
        os.makedirs(path, exist_ok=True)

    for u in data['user_id'].unique():
        os.makedirs(f"{train_path}/{u}", exist_ok=True)
        os.makedirs(f"{val_path}/{u}", exist_ok=True)
        os.makedirs(f"{test_path}/{u}", exist_ok=True)

    print("Generating subgraphs...")

    train_num, test_num = 0, 0

    for u in tqdm(data['user_id'].unique()):
        t, te = generate_user(
            u, data, graph,
            opt.item_max_length,
            opt.user_max_length,
            train_path, test_path,
            opt.k_hop, val_path
        )
        train_num += t
        test_num += te

    print("Train:", train_num)
    print("Test:", test_num)
    print("Done:", datetime.datetime.now())