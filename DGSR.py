#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time : 2021/11/17 3:29
# @Author : ZM7
# @File : DGSR
# @Software: PyCharm
import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DGSR(nn.Module):
    def __init__(self, user_num, item_num, input_dim, item_max_length, user_max_length, feat_drop=0.2, attn_drop=0.2,
                 user_long='orgat', user_short='att', item_long='ogat', item_short='att', user_update='rnn',
                 item_update='rnn', last_item=True, layer_num=3, time=True):
        super(DGSR, self).__init__()
        self.user_num = user_num
        self.item_num = item_num
        self.hidden_size = input_dim
        self.item_max_length = item_max_length
        self.user_max_length = user_max_length
        self.layer_num = layer_num
        self.time = time
        self.last_item = last_item

        self.user_long = user_long
        self.item_long = item_long
        self.user_short = user_short
        self.item_short = item_short

        self.user_update = user_update
        self.item_update = item_update

        self.user_embedding = nn.Embedding(self.user_num, self.hidden_size)
        self.item_embedding = nn.Embedding(self.item_num, self.hidden_size)

        if self.last_item:
            self.unified_map = nn.Linear((self.layer_num + 1) * self.hidden_size, self.hidden_size, bias=False)
        else:
            self.unified_map = nn.Linear(self.layer_num * self.hidden_size, self.hidden_size, bias=False)

        self.layers = nn.ModuleList([
            DGSRLayers(self.hidden_size, self.hidden_size, self.user_max_length, self.item_max_length,
                       feat_drop, attn_drop, self.user_long, self.user_short,
                       self.item_long, self.item_short, self.user_update, self.item_update)
            for _ in range(self.layer_num)
        ])

        self.reset_parameters()

    def forward(self, g, user_index=None, last_item_index=None, pos_tar=None, neg_tar=None, is_training=False):
        feat_dict = None
        user_layer = []

        device = g.device

        # remap node IDs safely
        num_user_nodes = g.number_of_nodes('user')
        num_item_nodes = g.number_of_nodes('item')

        user_ids = torch.arange(num_user_nodes, device=device)
        item_ids = torch.arange(num_item_nodes, device=device)

        # clamp just in case (critical safety)
        user_ids = user_ids.clamp(max=self.user_num - 1)
        item_ids = item_ids.clamp(max=self.item_num - 1)

        g.nodes['user'].data['user_h'] = self.user_embedding(user_ids)
        g.nodes['item'].data['item_h'] = self.item_embedding(item_ids)

    # GNN layers
        if self.layer_num > 0:
            for conv in self.layers:
                feat_dict = conv(g, feat_dict)
                user_layer.append(graph_user(g, user_index, feat_dict['user']))

            if self.last_item:
                item_embed = graph_item(g, last_item_index, feat_dict['item'])
                user_layer.append(item_embed)

        unified_embedding = self.unified_map(torch.cat(user_layer, -1))

    #  BPR TRAINING
        if is_training:
            pos_embedding = self.item_embedding(pos_tar)
            neg_embedding = self.item_embedding(neg_tar)

            pos_score = (unified_embedding * pos_embedding).sum(dim=-1)
            neg_score = (unified_embedding * neg_embedding).sum(dim=-1)

            return pos_score, neg_score

        #  EVAL
        else:
            score = torch.matmul(unified_embedding, self.item_embedding.weight.transpose(1, 0))

            neg_embedding = self.item_embedding(neg_tar)
            score_neg = torch.matmul(
                unified_embedding.unsqueeze(1),
                neg_embedding.transpose(2, 1)
            ).squeeze(1)

            return score, score_neg


      

    def reset_parameters(self):
        gain = nn.init.calculate_gain('relu')
        for weight in self.parameters():
            if len(weight.shape) > 1:
                nn.init.xavier_normal_(weight, gain=gain)


class DGSRLayers(nn.Module):
    def __init__(self, in_feats, out_feats, user_max_length, item_max_length,
                 feat_drop=0.2, attn_drop=0.2, user_long='orgat', user_short='att',
                 item_long='orgat', item_short='att', user_update='residual',
                 item_update='residual', K=4):

        super(DGSRLayers, self).__init__()

        self.hidden_size = in_feats
        self.user_long = user_long
        self.item_long = item_long
        self.user_short = user_short
        self.item_short = item_short

        self.user_update_m = user_update
        self.item_update_m = item_update

        self.user_max_length = user_max_length
        self.item_max_length = item_max_length

        self.K = torch.tensor(K)

        if self.user_long in ['orgat', 'gcn', 'gru'] and self.user_short in ['last', 'att', 'att1']:
            self.agg_gate_u = nn.Linear(self.hidden_size * 2, self.hidden_size, bias=False)
        if self.item_long in ['orgat', 'gcn', 'gru'] and self.item_short in ['last', 'att', 'att1']:
            self.agg_gate_i = nn.Linear(self.hidden_size * 2, self.hidden_size, bias=False)

        self.feat_drop = nn.Dropout(feat_drop)
        self.atten_drop = nn.Dropout(attn_drop)

        self.user_weight = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.item_weight = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        if self.user_update_m in ['concat', 'rnn']:
            self.user_update = nn.Linear(2 * self.hidden_size, self.hidden_size, bias=False)
        if self.item_update_m in ['concat', 'rnn']:
            self.item_update = nn.Linear(2 * self.hidden_size, self.hidden_size, bias=False)

        if self.item_long in ['orgat']:
            self.i_time_encoding = nn.Embedding(self.user_max_length, self.hidden_size)
            self.i_time_encoding_k = nn.Embedding(self.user_max_length, self.hidden_size)
        if self.user_long in ['orgat']:
            self.u_time_encoding = nn.Embedding(self.item_max_length, self.hidden_size)
            self.u_time_encoding_k = nn.Embedding(self.item_max_length, self.hidden_size)

    def user_update_function(self, user_now, user_old):
        if self.user_update_m == 'residual':
            return F.elu(user_now + user_old)
        elif self.user_update_m == 'concat':
            return F.elu(self.user_update(torch.cat([user_now, user_old], -1)))
        elif self.user_update_m == 'norm':
            return self.feat_drop(user_now) + user_old
        elif self.user_update_m == 'rnn':
            return torch.tanh(self.user_update(torch.cat([user_now, user_old], -1)))

    def item_update_function(self, item_now, item_old):
        if self.item_update_m == 'residual':
            return F.elu(item_now + item_old)
        elif self.item_update_m == 'concat':
            return F.elu(self.item_update(torch.cat([item_now, item_old], -1)))
        elif self.item_update_m == 'norm':
            return self.feat_drop(item_now) + item_old
        elif self.item_update_m == 'rnn':
            return torch.tanh(self.item_update(torch.cat([item_now, item_old], -1)))

    def forward(self, g, feat_dict=None):
        device = g.device

        if feat_dict is None:
            user_ = g.nodes['user'].data['user_h']
            item_ = g.nodes['item'].data['item_h']
        else:
            user_ = feat_dict['user']
            item_ = feat_dict['item']

        g.nodes['user'].data['user_h'] = self.user_weight(self.feat_drop(user_))
        g.nodes['item'].data['item_h'] = self.item_weight(self.feat_drop(item_))

        g.multi_update_all({
            'by': (self.user_message_func, self.user_reduce_func),
            'pby': (self.item_message_func, self.item_reduce_func)
        }, 'sum')

        return {
            'user': g.nodes['user'].data['user_h'],
            'item': g.nodes['item'].data['item_h']
        }

    def item_message_func(self, edges):
        return {
            'time': edges.data['time'],
            'user_h': edges.src['user_h'],
            'item_h': edges.dst['item_h']
        }

    def user_message_func(self, edges):
        return {
            'time': edges.data['time'],
            'item_h': edges.src['item_h'],
            'user_h': edges.dst['user_h']
        }

    def item_reduce_func(self, nodes):
        return {'item_h': nodes.mailbox['user_h'].mean(1)}

    def user_reduce_func(self, nodes):
        return {'user_h': nodes.mailbox['item_h'].mean(1)}


def graph_user(bg, user_index, user_embedding):
    b_user_size = bg.batch_num_nodes('user')
    tmp = torch.roll(torch.cumsum(b_user_size, 0), 1)
    tmp[0] = 0
    new_index = tmp + user_index
    new_index = new_index % user_embedding.shape[0]   # 

    return user_embedding[new_index]
    


def graph_item(bg, last_index, item_embedding):
    b_item_size = bg.batch_num_nodes('item')

    tmp = torch.roll(torch.cumsum(b_item_size, 0), 1)
    tmp[0] = 0

    new_item_index = tmp + last_index   #

    # 
    new_item_index = new_item_index % item_embedding.shape[0]

    return item_embedding[new_item_index]


def collate(data):
    user, user_l, graph, label, last_item = [], [], [], [], []
    for da in data:
        user.append(da[1]['user'])
        user_l.append(da[1]['u_alis'])
        graph.append(da[0][0])
        label.append(da[1]['target'])
        last_item.append(da[1]['last_alis'])
    return torch.tensor(user_l).long(), dgl.batch(graph), torch.tensor(label).long(), torch.tensor(last_item).long()


def neg_generate(user, data_neg, neg_num=100):
    neg = np.zeros((len(user), neg_num), np.int32)
    for i, u in enumerate(user):
     u = int(u)   
    neg[i] = np.random.choice(data_neg[u], neg_num, replace=False)
    return neg


def collate_test(data, user_neg):
    user, graph, label, last_item = [], [], [], []
    for da in data:
        user.append(da[1]['u_alis'])
        graph.append(da[0][0])
        label.append(da[1]['target'])
        last_item.append(da[1]['last_alis'])
    return torch.tensor(user).long(), dgl.batch(graph), torch.tensor(label).long(), torch.tensor(last_item).long(), torch.Tensor(neg_generate(user, user_neg)).long()

def collate_train(data, item_num):
    user = []
    user_l = []
    graph = []
    label = []
    last_item = []

    for da in data:
        user.append(da[1]['user'])
        user_l.append(da[1]['u_alis'])
        graph.append(da[0][0])
        label.append(da[1]['target'])
        last_item.append(da[1]['last_alis'])

    user_l = torch.tensor(user_l).long()
    label = torch.tensor(label).long()
    last_item = torch.tensor(last_item).long()

    #  BPR negative sampling 
    neg_item = torch.randint(0, item_num, label.shape).long()

    return user_l, dgl.batch(graph), label, last_item, neg_item