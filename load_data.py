import os
import torch
import numpy as np
from scipy.io import loadmat
from torch_geometric.data import Data
from torch_geometric.datasets import (
    TUDataset, FB15k_237, NELL, Planetoid, WikiCS,
    Amazon, MoleculeNet, Flickr, Actor, WebKB, Reddit, Coauthor, Twitch
)
from ogb.nodeproppred import PygNodePropPredDataset

try:
    from dataset import WN18RRDataset
except ImportError:
    WN18RRDataset = None
try:
    from dataset import OurFacebookPageDataset
except ImportError:
    OurFacebookPageDataset = None

def load_data(name, root="../dataset/"):
    if name in ["Cora", "CiteSeer", "PubMed"]:
        return Planetoid(root, name)
    elif name == "WikiCS":
        return WikiCS(os.path.join(root, "WikiCS"))
    elif name in ["Photo", "Computers"]:
        return Amazon(root, name)
    elif name in ["CS", "Physics"]:
        return Coauthor(root, name)
    elif name == "ogbn_arxiv":
        return PygNodePropPredDataset(name="ogbn-arxiv", root=root)
    elif name == "Flickr":
        return Flickr(root + "/Flickr")
    elif name == "Actor":
        return Actor(root + "/Actor")
    elif name in ["Cornell", "Texas", "Wisconsin"]:
        return WebKB(root, name)
    elif name == "Reddit":
        return Reddit(os.path.join(root, "Reddit"))
    elif name in ["NCI1", "PROTEINS", "ENZYMES", "DD"]:
        return TUDataset(root, name)

    elif name == "FB15K-237":
        return FB15k_237(os.path.join(root, "FB15k_237"))
    elif name == "NELL":
        return NELL(os.path.join(root, "NELL"))
    elif name == "WN18RR":
        if WN18RRDataset is None: raise ImportError("WN18RR missing")
        return WN18RRDataset(os.path.join(root, "WN18RR"))
    elif name == "FacebookPage":
        if OurFacebookPageDataset is None: raise ImportError("FacebookPage missing")
        return OurFacebookPageDataset(os.path.join(root, "FacebookPage"), name="musae_facebook")
    else:
        raise ValueError(f"Unknown dataset: {name}")


def load_mat_data(dataset_name, root_dir="../pca_data"):
    mat_path = os.path.join(root_dir, f"{dataset_name}.mat")
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"File not found: {mat_path}")
    
    mat_data = loadmat(mat_path)
    features = torch.tensor(mat_data['features']).float()
    edge_index = torch.tensor(mat_data['edge_index']).long()
    labels = torch.tensor(mat_data['labels']).long().view(-1)

    data = Data(x=features, edge_index=edge_index, y=labels)
    
    slices = {}
    for k in ['slices_x', 'slices_edge_index', 'slices_y']:
        if k in mat_data:
            slices[k.replace('slices_', '')] = torch.tensor(mat_data[k].flatten()).long()
    if slices:
        data.slices = slices
    return data
