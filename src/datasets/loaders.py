import torch
from torch.utils.data import DataLoader

DATA_LIST_ATTRS = ['name']
DATA_ATTRS_TO_PAD = ['positions', 'one_hot', 'h', 'node_mask', 'node_sample_mask', 'node_attr', 'edge_index', 'edge_attr', 'edge_feat', 'edge_sample_mask', 'edge_mask', 'fixed_node_mask', 'fixed_edge_mask']
DATA_ATTRS_TO_ADD_LAST_DIM = ['node_mask', 'node_sample_mask', 'edge_sample_mask', 'edge_mask', 'fixed_node_mask', 'fixed_edge_mask']

def collate(batch):
    out = {}

    for i, data in enumerate(batch):
        for key, value in data.items():
            if key in DATA_LIST_ATTRS:
                out.setdefault(key, []).append(value)
                continue
            if key in DATA_ATTRS_TO_PAD:
                out.setdefault(key, []).append(value)
                continue
            raise Exception(f'Unknown batch key: {key}')

    for key, value in out.items():
        if key in DATA_ATTRS_TO_PAD:
            out[key] = torch.nn.utils.rnn.pad_sequence(value, batch_first=True, padding_value=0)
            continue

    for key in DATA_ATTRS_TO_ADD_LAST_DIM:
        if key in out.keys():
            out[key] = out[key][:, :, None]

    return out

def get_dataloader(dataset, batch_size, collate_fn=collate, shuffle=False):
    return DataLoader(dataset, batch_size, collate_fn=collate_fn, shuffle=shuffle)
