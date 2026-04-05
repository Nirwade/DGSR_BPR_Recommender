#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time : 2021/1/31 11:15
# @Author : ZM7
# @File : generate_neg
# @Software: PyCharm
import pandas as pd
import pickle
from utils import myFloder, pickle_loader, collate, trans_to_cuda, eval_metric, collate_test, user_neg


import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ml100k')
opt = parser.parse_args()

dataset = opt.data

data = pd.read_csv('./Data/' + dataset + '.csv')

item = data['item_id'].unique()
item_num = len(item)

data_neg = user_neg(data, item_num)

with open(dataset + '_neg', 'wb') as f:
    pickle.dump(data_neg, f)

print(f"Negative file created: {dataset}_neg")

