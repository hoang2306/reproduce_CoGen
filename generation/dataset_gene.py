import os
import torch
from torch.utils.data import Dataset
from collections import defaultdict
import random
import numpy as np
import json

class BundleBertDataset(Dataset):
    def __init__(self, data_name, max_len=50, mask_prob=0.15, phase='train', data_dir=None):
        self.data_name = data_name
        self.max_len = 100
        self.max_len_target = 10 
        self.phase = phase
        self.data_dir = data_dir if data_dir is not None else os.path.join(
            os.path.dirname(__file__), "..", "..", "data", data_name
        )
        self.user_num, self.bundle_num, self.item_num = self.get_data_size()
        self.bundle_pad_token = self.bundle_num
        self.item_pad_token = self.item_num
        self.bundle_item_dict = self._load_bundle_items()
        self.train_dict = self._load_interactions('user_bundle_train.txt')
        self.test_dict = self._load_interactions('user_bundle_test.txt')
        
        self.users = [i for i in range(self.user_num)]

        self.train_samples = []
        if self.phase == 'train':
            self._build_train_samples()

    def get_data_size(self):
        name = self.data_name
        if "_" in name:
            name = name.split("_")[0]
        with open(os.path.join(self.data_dir, 'count.json'), 'r') as f:
            self.stat = json.loads(f.read())
        return self.stat["#U"], self.stat["#B"], self.stat["#I"]

    def _build_train_samples(self):
        print("Building training samples (Set-based Augmentation)...")
        for user_id in self.users:
            seq = self.train_dict.get(user_id, [])
            
            if len(seq) > self.max_len:
                seq = seq[-self.max_len:]
            
            for i in range(len(seq)):
                self.train_samples.append((user_id, i))
                
        print(f"Total users: {len(self.users)}")
        print(f"Total training samples: {len(self.train_samples)}")

    def _load_bundle_items(self):
        path = os.path.join(self.data_dir, 'bi_full.txt')
        bi_dict = defaultdict(list)
        if os.path.exists(path):
            with open(path, 'r') as f:
                for line in f:
                    line = line.strip()
                    parts = [p.strip() for p in line.split(',')]
                    b_id = int(parts[0])
                    item_ids = [int(i) for i in parts[1:]]
                    bi_dict[b_id].extend(item_ids)
        return bi_dict

    def _load_interactions(self, filename):
        # ... (保持原样) ...
        path = os.path.join(self.data_dir, filename)
        u_b_dict = defaultdict(list)
        if os.path.exists(path):
            with open(path, 'r') as f:
                for line in f:
                    try:
                        u_id, b_id = map(int, line.strip().split())
                        u_b_dict[u_id].append(b_id)
                    except ValueError:
                        continue
        return u_b_dict

    def __len__(self):
        if self.phase == 'train':
            return len(self.train_samples)
        else:
            return len(self.users)

    def __getitem__(self, index):
        def process_bundle_items(bundle_list):
            flat_item_ids = []
            for bundle in bundle_list:
                items = self.bundle_item_dict.get(bundle, [])
                if len(items) > 4:
                    items = items[:4]
                elif len(items) < 4:
                    items = items + [self.item_pad_token] * (4 - len(items))
                flat_item_ids.append(items)
            return flat_item_ids

        if self.phase == 'train':
            user_id, target_idx = self.train_samples[index]
            
            history_seq = self.train_dict.get(user_id, [])[:]
            
            if len(history_seq) > self.max_len:
                seq = history_seq[-self.max_len:]
            else:
                seq = history_seq

            target_b_ids = [seq[target_idx]]
            input_b_ids = seq[:target_idx] + seq[target_idx+1:]
            
            input_i_ids = process_bundle_items(input_b_ids)
            target_i_ids = process_bundle_items(target_b_ids)

        elif self.phase == 'test':
            user_id = self.users[index]
            history_seq = self.train_dict.get(user_id, [])[:]
            
            target_b_ids = self.test_dict.get(user_id, [])
            input_b_ids = history_seq
            
            if len(input_b_ids) > self.max_len:
                input_b_ids = input_b_ids[-self.max_len:]

            if len(target_b_ids) > self.max_len_target:
                target_b_ids = target_b_ids[:self.max_len_target]

            input_i_ids = process_bundle_items(input_b_ids)
            target_i_ids = process_bundle_items(target_b_ids)

        pad_len = self.max_len - len(input_b_ids)
        pad_b_len = self.max_len_target - len(target_b_ids)

        if pad_len > 0:
            input_b_ids = input_b_ids + [self.bundle_pad_token] * pad_len
            input_i_ids = input_i_ids + [[self.item_pad_token] * 4 ]* pad_len
            
        if pad_b_len > 0:
            target_b_ids = target_b_ids + [self.bundle_pad_token] * pad_b_len
            target_i_ids = target_i_ids +[ [self.item_pad_token] * 4 ]* pad_b_len

        return {
            'user_id': torch.tensor(user_id, dtype=torch.long),
            'input_b_ids': torch.tensor(input_b_ids, dtype=torch.long),
            'target_b_ids': torch.tensor(target_b_ids, dtype=torch.long),
            'input_i_ids': torch.tensor(input_i_ids, dtype=torch.long),
            'target_i_ids': torch.tensor(target_i_ids, dtype=torch.long)
        }
