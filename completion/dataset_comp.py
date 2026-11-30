import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import os
import numpy as np
import scipy.sparse as sp
import random
import json

def pairs2csr(pairs, shape):
    indice = np.array(pairs, dtype=np.int32)
    values = np.ones(len(pairs), dtype=np.float32)
    return sp.csr_matrix(
        (values, (indice[:, 0], indice[:, 1])), shape=shape)

def list2pairs(file):
    pairs = []
    with open(file, "r", encoding="utf-8") as f:
        for line in f:
            l = [int(i) for i in line.split(", ")]
            b_id = l[0]
            for i_id in l[1:]:
                pairs.append([b_id, i_id])
    return np.array(pairs)

def get_features(path, name, device, is_openai_embedding=False, dataset_dir=None):
    if dataset_dir is not None:
        path, name = dataset_dir, ""
    try:
        content_feature = torch.load(os.path.join(
            path, name, 'content_feature.pt'), map_location=device)
        if not is_openai_embedding:
            description_feature = torch.load(os.path.join(
                path, name, 'description_feature.pt'), map_location=device)
        else:
            description_feature = torch.load(os.path.join(
                path, name, 'openai_description_feature.pt'), map_location=device)
    except:
        print("[ERROR] no content_feature & description_feature")
        content_feature = description_feature = None

    cf_feature = torch.load(os.path.join(
        path, name, 'item_cf_feature.pt'), map_location=device)
    return (content_feature, description_feature, cf_feature)

class BundleTrainDataset(Dataset):
    def __init__(self, args,b_i_pairs, b_i_graph, num_items):
        self.args = args
        self.b_i_pairs = b_i_pairs
        self.b_i_graph = b_i_graph
        self.num_items = num_items
        print(self.num_items)
        # print(self.b_i_graph)
        # print(self.b_i_pairs)
        self.bundles_map = np.argwhere(self.b_i_graph.sum(axis=1) > 0)[
            :, 0].reshape(-1)
        self.len_max = int(self.b_i_graph.sum(axis=1).max())
        if self.args.bundle_ratio > 1:
            self.num_add = round(
                self.len_max * (self.args.bundle_ratio - 1))
            self.num_add = self.num_add if self.num_add > 0 else 1
            self.len_max = self.len_max + self.num_add
        if self.len_max > self.args.num_token:
            self.len_max = self.args.num_token
        print(f"Train: {self.len_max}")

        self.bundle_augment = self.args.bundle_augment

    def __len__(self):
        return len(self.bundles_map)

    def __getitem__(self, index):
        full = torch.from_numpy(
            self.b_i_graph[self.bundles_map[index]].toarray()).squeeze()

        # multi-hot
        modify = torch.zeros_like(full)
        indices = torch.argwhere(full)[:, 0]

        # shuffle >>>
        num_items = indices.shape[0]
        random_idx = torch.randperm(num_items)
        indices = indices[random_idx]
        # shuffle <<<

        seq_full = F.pad(
            indices, (0, self.len_max-len(indices)), value=self.num_items)
        # print(self.num_items,seq_full)
        if self.args.bundle_ratio > 0 and self.args.bundle_ratio < 1:  # remove items
            if self.bundle_augment == "ID":
                line = round(len(indices)*self.args.bundle_ratio+0.5)
                line = line if line < len(indices) else len(
                    indices)-1  # ensure at less one item is masked
                p_indices = indices[:line]
                modify[p_indices] = 1

                # sequence set:
                seq_modify = F.pad(
                    p_indices, (0, self.len_max-len(p_indices)), value=self.num_items)
                
            elif self.bundle_augment == "IR":
                line = round(len(indices)*self.args.bundle_ratio+0.5)
                line = line if line < len(indices) else len(
                    indices)-1  # ensure at less one item is masked
                p_indices = indices[:line]
                replace_indices = random.sample(
                    range(num_items), len(indices) - line)
                replace_indices = torch.LongTensor(
                    replace_indices).to(p_indices.device)
                p_indices = torch.cat([p_indices, replace_indices])

                modify[p_indices] = 1
                seq_modify = F.pad(
                    p_indices, (0, self.len_max-len(p_indices)), value=self.num_items)

        elif self.args.bundle_ratio == 1:
            modify = full
            seq_modify = seq_full
        elif self.args.bundle_ratio > 1:  # add items
            m_indices = indices.tolist()
            # randomly add items
            while True:
                i = np.random.randint(self.num_items)
                if not i in m_indices:
                    m_indices.append(i)
                    if len(m_indices) == self.num_add+len(indices):
                        break

            m_indices = torch.LongTensor(m_indices)
            modify[m_indices] = 1
            seq_modify = F.pad(
                m_indices, (0, self.len_max-len(m_indices)), value=self.num_items)

        return self.bundles_map[index], full, seq_full, modify, seq_modify

class BundleTestDataset(Dataset):
    def __init__(self,  b_i_pairs_i, b_i_graph_i, b_i_pairs_gt, b_i_graph_gt, num_bundles, num_items):
        self.b_i_pairs_i = b_i_pairs_i
        self.b_i_graph_i = b_i_graph_i

        self.bundles_map = np.argwhere(self.b_i_graph_i.sum(axis=1) > 0)[
            :, 0].reshape(-1)
        self.b_i_pairs_gt = b_i_pairs_gt
        self.b_i_graph_gt = b_i_graph_gt

        self.num_bundles = num_bundles
        self.num_items = num_items

        self.len_max = int(self.b_i_graph_i.sum(axis=1).max())
        print(f"Val/Test: {self.len_max}")

    def __getitem__(self, index):
        graph_index = self.bundles_map[index]
        b_i_i = torch.from_numpy(
            self.b_i_graph_i[graph_index].toarray()).squeeze()
        b_i_gt = torch.from_numpy(
            self.b_i_graph_gt[graph_index].toarray()).squeeze()

        indices = torch.argwhere(b_i_i)[:, 0]
        seq_b_i_i = F.pad(
            indices, (0, self.len_max-len(indices)), value=self.num_items)
        # print(self.bundles_map[index], b_i_i, seq_b_i_i, b_i_gt)
        return self.bundles_map[index], b_i_i, seq_b_i_i, b_i_gt

    def __len__(self):
        return len(self.bundles_map)


class BundleDataset(Dataset):
    def __init__(self, args, name:str, device: torch.device):
        dataset_dir = getattr(args, "dataset_dir", os.path.join(args.data_path, name))
        self.path, self.name = os.path.split(os.path.abspath(dataset_dir))
        self.num_users, self.num_bundles, self.num_items = self.get_data_size()
        self.device = device
        b_i_pairs_train, b_i_graph_train = self.get_bi("train")
        b_i_pairs_val_i, b_i_graph_val_i, b_i_pairs_val_gt, b_i_graph_val_gt = self.get_bi_test(
            "valid")
        b_i_pairs_test_i, b_i_graph_test_i, b_i_pairs_test_gt, b_i_graph_test_gt = self.get_bi_test(
            "test")

        self.bundle_train_data = BundleTrainDataset(args, b_i_pairs_train, b_i_graph_train, self.num_items)
        self.bundle_val_data = BundleTestDataset(b_i_pairs_val_i, b_i_graph_val_i, b_i_pairs_val_gt, b_i_graph_val_gt,
                                                 self.num_bundles, self.num_items)
        self.bundle_test_data = BundleTestDataset(b_i_pairs_test_i, b_i_graph_test_i, b_i_pairs_test_gt, b_i_graph_test_gt,
                                                  self.num_bundles, self.num_items)

        # self.bundle_eval_data = BundleTrainDataset(
        #     b_i_pairs_eval, b_i_graph_eval, self.features)
        self.train_loader = DataLoader(
            self.bundle_train_data, batch_size=args.batch_size, shuffle=True, num_workers=10)
        self.val_loader = DataLoader(
            self.bundle_val_data, batch_size=args.batch_size, shuffle=True, num_workers=10)
        self.test_loader = DataLoader(
            self.bundle_test_data, batch_size=args.batch_size, shuffle=False, num_workers=10)
        
    def get_data_size(self):
        name = self.name
        if "_" in name:
            name = name.split("_")[0]
        with open(os.path.join(self.path, self.name, 'count.json'), 'r') as f:
            self.stat = json.loads(f.read())
        return self.stat["#U"], self.stat["#B"], self.stat["#I"]


    def get_ui(self):
        u_i_pairs = list2pairs(os.path.join(self.path, self.name, 'ui_full.txt'))

        indice = np.array(u_i_pairs, dtype=np.int32)
        values = np.ones(len(u_i_pairs), dtype=np.float32)
        u_i_graph = sp.csr_matrix(
            (values, (indice[:, 0], indice[:, 1])), shape=(self.num_users, self.num_items))

        return u_i_pairs, u_i_graph
    
    def get_bi(self, mode='train'):

        b_i_pairs = list2pairs(os.path.join(self.path, self.name, f'bi_{mode}.txt'))

        indice = np.array(b_i_pairs, dtype=np.int32)
        values = np.ones(len(b_i_pairs), dtype=np.float32)
        b_i_graph = sp.csr_matrix(
            (values, (indice[:, 0], indice[:, 1])), shape=(self.num_bundles, self.num_items))
        return b_i_pairs, b_i_graph
    

    def get_bi_test(self, task):

        b_i_pairs_i = list2pairs(os.path.join(
            self.path, self.name, f'bi_{task}_input.txt'))
        b_i_pairs_gt = list2pairs(os.path.join(
            self.path, self.name, f'bi_{task}_gt.txt'))

        b_i_graph_i = pairs2csr(
            b_i_pairs_i, (self.num_bundles, self.num_items))
        b_i_graph_gt = pairs2csr(
            b_i_pairs_gt, (self.num_bundles, self.num_items))

        return b_i_pairs_i, b_i_graph_i, b_i_pairs_gt, b_i_graph_gt
