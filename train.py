import json
import random
import argparse
import os
import yaml
from tqdm import tqdm
import torch
import numpy as np
import scipy.sparse as sp
import dhg
from sklearn.neighbors import NearestNeighbors 
from preprompt import PrePrompt
from load_data import load_mat_data
import process

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_config():
    parser = argparse.ArgumentParser("MDGPT Trainer")
    parser.add_argument('--config_path', type=str, default='./configs/train_config.yaml')
    parser.add_argument('--gpu', type=int, default=None, help="GPU device ID")
    parser.add_argument('--save_name', type=str, default=None, help="Model filename")

    args = parser.parse_args()

    if os.path.exists(args.config_path):
        if args.config_path.endswith(('.yaml', '.yml')):
            with open(args.config_path, 'r', encoding='utf-8') as f:
                cfg = yaml.safe_load(f)
        else:
            with open(args.config_path, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
        for k, v in cfg.items(): setattr(args, k, v)

    defaults = {
        "seed": 2023,
        "unify_dim": 64,       
        "hid_units": 256,     
        "layer_num": 2,      
        "p": 0.3,         
        "epochs": 1000,        
        "patience": 50,      
        "model_save_dir": "./model_save",
        "encoder_type": "hgnn",
        "temperature": 0.2,          
        "noise_std": 0.1,            
        "contrast_batch_size": 2048,        
    }

    for k, v in defaults.items():
        if not hasattr(args, k) or getattr(args, k) is None:
            setattr(args, k, v)

    args.encoder_type = "hgnn"
    return args

def build_hgfm_hypergraphs(adjs_list, features_list, k_neighbors=10):

    hg_list = []
    print(f"[Graph] Building Hypergraphs (Physical + k-NN k={k_neighbors})...")

    for i, (adj, feats) in enumerate(zip(adjs_list, features_list)):
        N = adj.shape[0]
        csr = adj.tocsr()
        e_list = []

        for node_idx in range(N):
            nbrs = csr[node_idx].indices.tolist()
            real = [n for n in nbrs if n != node_idx] 
            if len(real) > 0:
                e_list.append(list(set([node_idx] + real)))

        try:
            X = feats.detach().cpu().numpy()
            if X.ndim > 2: X = X.squeeze() 

            nbrs_model = NearestNeighbors(n_neighbors=k_neighbors + 1, algorithm='ball_tree').fit(X)
            _, indices = nbrs_model.kneighbors(X)

            for node_idx in range(N):
                semantic_nbrs = indices[node_idx][1:].tolist() 
                if len(semantic_nbrs) > 0:
                    e_list.append([node_idx] + semantic_nbrs)

        except Exception as e:
            print(f"[Warning] k-NN failed for dataset {i}: {e}. Using only physical edges.")

        # 构建 dhg.Hypergraph 对象
        hg = dhg.Hypergraph(N, e_list)
        hg_list.append(hg)

    return hg_list

def main():
    args = load_config()
    os.makedirs(args.model_save_dir, exist_ok=True)

    seed_all(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    features_list, adjs_list = [], []
    print(f"[Data] Loading {len(args.dataset_names)} datasets...")
    for name in args.dataset_names:
        try:
            data = load_mat_data(name)
            raw_x = data.x.cpu().numpy()
            if raw_x.shape[1] != args.unify_dim:
                from sklearn.decomposition import PCA
                pca = PCA(n_components=args.unify_dim)
                x_pca = pca.fit_transform(raw_x)
                features = torch.tensor(x_pca, dtype=torch.float32).to(device)
            else:
                features = data.x.to(torch.float32).to(device)

            edge_index = data.edge_index.cpu().numpy()
            adj = sp.coo_matrix((np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])),
                                shape=(features.shape[0], features.shape[0]))
            features_list.append(features)
            adjs_list.append(adj)
        except Exception as e:
            print(f"[Error] Failed to load {name}: {e}")
            continue

    if not features_list:
        print("[Error] No datasets loaded. Exiting.")
        return

    graph_struct_list = build_hgfm_hypergraphs(adjs_list, features_list, k_neighbors=args.knn_k)
    graph_struct_list = [hg.to(device) for hg in graph_struct_list]

    model = PrePrompt(args.unify_dim, args.hid_units, 1, args.layer_num, args.p,
                      args.combinetype, len(features_list), encoder_type=args.encoder_type,
                      temperature=args.temperature, noise_std=args.noise_std,
                      contrast_batch_size=args.contrast_batch_size,
                      lambda_struct=args.lambda_struct,
                      lambda_token=args.lambda_token,
                      token_margin=args.token_margin).to(device)

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    best_loss = 1e9
    patience_cnt = 0

    save_path = os.path.join(args.model_save_dir, args.save_name)

    pbar = tqdm(range(args.epochs), desc="Pretraining")
    for epoch in pbar:
        model.train()
        loss = model(features_list, graph_struct_list, sparse=True)

        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            patience_cnt = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_cnt += 1

        pbar.set_postfix({"Loss": f"{loss.item():.5f}", "Best": f"{best_loss:.5f}"})
        if patience_cnt >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"Done. Best Loss: {best_loss}")


if __name__ == "__main__":
    main()
