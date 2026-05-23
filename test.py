import random
import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import numpy as np
import scipy.sparse as sp
from tqdm import tqdm
from sklearn.neighbors import NearestNeighbors
import dhg
from prettytable import PrettyTable

from preprompt import PrePrompt, pca_compression
from downprompt import downprompt
from load_data import load_mat_data
import process


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

def load_config():
    parser = argparse.ArgumentParser("MDGPT Tester")
    parser.add_argument('--config_path', type=str, default='./configs/test_config.yaml')
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--test_runs', type=int, default=None)
    parser.add_argument('--result_path', type=str, default=None, help="Path to save results JSON")
    args = parser.parse_args()
    
    if os.path.exists(args.config_path):
        with open(args.config_path, 'r') as f: cfg = yaml.safe_load(f)
        for k, v in cfg.items(): setattr(args, k, v)

    if args.gpu is None: args.gpu = 0
    if args.test_runs is None: args.test_runs = 20
    if not hasattr(args, 'finetune_steps'): args.finetune_steps = 25
    if not hasattr(args, 'lr_mask'): args.lr_mask = 0.1
    if not hasattr(args, 'lr_alpha'): args.lr_alpha = 0.01
    if not hasattr(args, 'lr_gate'): args.lr_gate = 0.01
    if not hasattr(args, 'lr_proto'): args.lr_proto = 0.05
    if not hasattr(args, 'lr_token'): args.lr_token = 0.01
    if not hasattr(args, 'proto_alpha'): args.proto_alpha = 0.5

    if not hasattr(args, 'ablation'):
        args.ablation = {
            'no_he_mask': False,
            'no_gating': False,
            'no_calibration': False
        }
    args.encoder_type = "hgnn"
    return args

def build_hierarchical_hypergraph(features, adj, k_neighbors=10):
    N = adj.shape[0]
    csr = adj.tocsr()
    e_list = []
    for i in range(N):
        nbrs = csr[i].indices.tolist()
        if len(nbrs) > 50: nbrs = random.sample(nbrs, 50)
        real_nbrs = [n for n in nbrs if n != i]
        if len(real_nbrs) > 0: e_list.append(list(set([i] + real_nbrs)))
    if k_neighbors > 0:
        X = features.cpu().detach().numpy()
        try:
            nbrs_model = NearestNeighbors(n_neighbors=k_neighbors+1, algorithm='ball_tree').fit(X)
            _, indices = nbrs_model.kneighbors(X)
            for i in range(N):
                semantic_nbrs = indices[i][1:].tolist()
                if len(semantic_nbrs) > 0: e_list.append([i] + semantic_nbrs)
        except: pass
    return dhg.Hypergraph(N, e_list)

def load_fixed_split(dataset_name, k_shot, run_id, num_nodes, device, root_dir="/home/ynukg/cwj/GFM/pca_data/few-shot"):
    possible_names = [dataset_name, dataset_name.lower(), dataset_name.capitalize()]
    if dataset_name == "WikiCS": possible_names.append("WikiCS")
    if dataset_name == "FacebookPage": possible_names.append("FacebookPage")
    
    file_path = None
    for name in possible_names:
        path = os.path.join(root_dir, name, f"{k_shot}-shot", str(run_id), "idx.pt")
        if os.path.exists(path):
            file_path = path
            break
            
    if file_path is None:
        print(f"[Warning] Split file not found for {dataset_name} run {run_id}. Path checked: {os.path.join(root_dir, dataset_name, f'{k_shot}-shot', str(run_id), 'idx.pt')}")
        return None, None

    try:
        idx_train = torch.load(file_path).to(device)
        all_indices = torch.arange(num_nodes, device=device)
        mask = torch.ones(num_nodes, dtype=torch.bool, device=device)
        mask[idx_train] = False
        idx_test = all_indices[mask]
        
        return idx_train, idx_test
    except Exception as e:
        print(f"[Error] Failed to load split {file_path}: {e}")
        return None, None

def entropy_loss(logits):
    """
    计算熵损失，用于无监督正则化。
    鼓励模型输出高置信度的预测 (低熵)。
    """
    p = F.softmax(logits, dim=1)
    log_p = F.log_softmax(logits, dim=1)
    entropy = -torch.sum(p * log_p, dim=1)
    return entropy.mean()

def main():
    seed_all(2025)
    args = load_config()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[Init] Loading checkpoint: {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location='cpu')
    detected_sources = 6
    if "struct_tokens" in checkpoint: detected_sources = checkpoint["struct_tokens"].shape[0]

    model = PrePrompt(args.unify_dim, args.hid_units, 1, args.layer_num, 0.1, 
                      args.combinetype, detected_sources, args.encoder_type).to(device)
    model.load_state_dict(checkpoint, strict=False)
    model.eval()

    pretoken_bank = None
    if hasattr(model, "pre_texts") and model.pre_texts is not None and len(model.pre_texts) > 0:
        pretoken_bank = torch.stack([m.weight.squeeze(0).detach() for m in model.pre_texts], dim=0).to(device)

    struct_token_bank = None
    if hasattr(model, "struct_tokens") and model.struct_tokens is not None:
        struct_token_bank = model.struct_tokens.detach().to(device)

    final_report = {}
    
    FIXED_STEPS = args.finetune_steps 

    for test_name in args.test_datasets:
        print(f"\n{'='*40}")
        print(f"Processing {test_name}...")
        try:
            data = load_mat_data(test_name)
            raw_x = data.x.cpu().numpy()
            y = data.y.to(device)
            num_nodes = raw_x.shape[0]
            nb_classes = len(torch.unique(y))

            if raw_x.shape[1] != args.unify_dim:
                x_pca = pca_compression(raw_x, k=args.unify_dim)
                feats = torch.tensor(x_pca, dtype=torch.float32).to(device)
            else:
                feats = data.x.to(torch.float32).to(device)

            adj_scipy = sp.csr_matrix((np.ones(data.edge_index.shape[1]), 
                                      (data.edge_index[0].cpu().numpy(), data.edge_index[1].cpu().numpy())),
                                      shape=(num_nodes, num_nodes))
            
            adj_coo = sp.coo_matrix(adj_scipy)
            hg = build_hierarchical_hypergraph(feats, adj_coo, k_neighbors=args.knn_k)
            struct = hg.to(device)

            token_target = struct_token_bank
            if pretoken_bank is not None:
                query = feats.mean(dim=0, keepdim=True)
                query = F.normalize(query, p=2, dim=1)
                keys = F.normalize(pretoken_bank, p=2, dim=1)
                sim = torch.mm(keys, query.t()).squeeze(1)
                w = F.softmax(sim, dim=0)

                p_target = torch.sum(w.view(-1, 1) * pretoken_bank, dim=0, keepdim=True)
                feats = feats + p_target 

                if struct_token_bank is not None and struct_token_bank.dim() == 3:
                    token_target = torch.sum(w.view(-1, 1, 1) * struct_token_bank, dim=0)
            
            dataset_res = {}

            for k_shot in args.few_shot_num:
                acc_list = []
                pbar = tqdm(range(1, args.test_runs + 1), desc=f"{test_name} {k_shot}-shot")
                
                for run_id in pbar:
                    idx_train, idx_test = load_fixed_split(test_name, k_shot, run_id, num_nodes, device)
                    
                    if idx_train is None:
                        continue

                    if len(idx_train) == 0: continue
  
                    log = downprompt(token_target, pretoken_bank, args.hid_units, nb_classes, args.combinetype, args.unify_dim).to(device)

                    for p in log.align.parameters():
                        p.requires_grad_(False)
                    for p in log.adapter.parameters():
                        p.requires_grad_(False)
                    if hasattr(log.adapter, "hyper_gate"):
                        for p in log.adapter.hyper_gate.parameters():
                            p.requires_grad_(True)
                    for p in model.gcn.parameters():
                        p.requires_grad_(False)
                    if args.ablation['no_he_mask']:
                        he_mask = None
                    elif hasattr(struct, "num_e"):
                        he_mask = nn.Parameter(torch.ones(struct.num_e, device=device))
                    elif isinstance(struct, torch.Tensor) and struct.is_sparse:
                        he_mask = nn.Parameter(torch.ones(struct._values().numel(), device=device))
                    else:
                        he_mask = None

                    if args.ablation['no_gating']:
                        alpha_logit = torch.tensor(0.0, device=device) 
                    else:
                        alpha_logit = nn.Parameter(torch.tensor(0.0, device=device))

                    gate_params = list(log.adapter.hyper_gate.parameters()) if hasattr(log.adapter, "hyper_gate") else []

                    token_params = [log.struct_tokens] if log.struct_tokens is not None else []

                    opt_struct = torch.optim.Adam(
                        [
                            {"params": [he_mask], "lr": args.lr_mask} if he_mask is not None else {"params": [], "lr": args.lr_mask},
                            {"params": [alpha_logit] if isinstance(alpha_logit, nn.Parameter) else [], "lr": args.lr_alpha},
                            {"params": gate_params, "lr": args.lr_gate},
                            {"params": [log.prototypes], "lr": args.lr_proto}, 
                            {"params": token_params, "lr": args.lr_token},     
                        ]
                    )

                    log.eval()
                    with torch.no_grad():
                        weights = torch.sigmoid(he_mask) if he_mask is not None else None
                        h_gnn, h_mlp = log.get_embeds(
                            feats, struct, True, model.gcn,
                            he_weights=weights,
                            return_decoupled=True,
                        )
                        alpha = torch.sigmoid(alpha_logit)
                        embeds_init = alpha * h_gnn + (1 - alpha) * h_mlp
                        log.prototypes.zero_()
                        y_sup = y[idx_train]
                        uniq = torch.unique(y_sup)
                        for c in uniq.tolist():
                            m = (y_sup == c)
                            log.prototypes[c].copy_(embeds_init[idx_train][m].mean(dim=0))

                    for _ in range(FIXED_STEPS):
                        opt_struct.zero_grad()
                        weights = torch.sigmoid(he_mask) if he_mask is not None else None
                        h_gnn, h_mlp = log.get_embeds(
                            feats, struct, True, model.gcn,
                            he_weights=weights,
                            return_decoupled=True,
                        )
                        alpha = torch.sigmoid(alpha_logit)
                        final_embeds = alpha * h_gnn + (1 - alpha) * h_mlp

                        proto_norm = F.normalize(log.prototypes, p=2, dim=1)
                        sup_norm = F.normalize(final_embeds[idx_train], p=2, dim=1)
                        logits_sup = torch.mm(sup_norm, proto_norm.t()) * log.logit_scale.exp()
                        loss_sup = F.cross_entropy(logits_sup, y[idx_train])

                        qry_norm = F.normalize(final_embeds[idx_test], p=2, dim=1)
                        logits_query = torch.mm(qry_norm, proto_norm.t()) * log.logit_scale.exp()
                        loss_ent = entropy_loss(logits_query)

                        with torch.no_grad():
                            probs = F.softmax(logits_query, dim=1)
                            conf, y_hat = probs.max(dim=1)
                            mask = conf > 0.6
                        if mask.any():
                            loss_con = F.cross_entropy(logits_query[mask], y_hat[mask])
                        else:
                            loss_con = logits_query.sum() * 0.0

                        loss_sparse = torch.norm(he_mask, p=1) if he_mask is not None else 0.0

                        loss = loss_sup + 0.5 * loss_con + 0.01 * loss_ent + 0.005 * loss_sparse
                        loss.backward()
                        opt_struct.step()

                    log.eval()
                    with torch.no_grad():
                        weights = torch.sigmoid(he_mask) if he_mask is not None else None
                        h_gnn, h_mlp = log.get_embeds(
                            feats, struct, True, model.gcn,
                            he_weights=weights,
                            return_decoupled=True,
                        )
                        alpha = torch.sigmoid(alpha_logit)
                        final_embeds = alpha * h_gnn + (1 - alpha) * h_mlp

                        if args.ablation['no_calibration']:
                            calibrated_protos = log.prototypes
                        else:

                            calibrated_protos = log.calibrate_topk(final_embeds, idx_train, y[idx_train], adj_scipy, k=10, alpha=args.proto_alpha)
                        
                        target_embeds = final_embeds[idx_test]
                        target_norm = F.normalize(target_embeds, p=2, dim=1)
                        proto_norm = F.normalize(calibrated_protos, p=2, dim=1)
                        logits_test = torch.mm(target_norm, proto_norm.t()) * log.logit_scale.exp()
                        
                        preds = torch.argmax(logits_test, dim=1)
                        acc = (preds == y[idx_test]).float().mean().item() * 100
                        acc_list.append(acc)
                    
                    pbar.set_postfix({"Acc": f"{np.mean(acc_list):.2f}"})
                
                res_str = f"{np.mean(acc_list):.2f} ± {np.std(acc_list):.2f}"
                dataset_res[f"{k_shot}-shot"] = res_str
                print(f"  -> {k_shot}-shot: {res_str}")
            
            final_report[test_name] = dataset_res
            del hg
            del feats, struct, adj_scipy
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"[Error] Failed on {test_name}: {e}")
            import traceback
            traceback.print_exc()

    print("\nFINAL REPORT")
    table = PrettyTable()
    try:
        all_shots = sorted(list(set(k for v in final_report.values() if isinstance(v, dict) for k in v.keys())))
        table.field_names = ["Dataset"] + all_shots
        for name, res in final_report.items():
            row = [name]
            for shot in all_shots: row.append(res.get(shot, "-"))
            table.add_row(row)
        print(table)
        
        if args.result_path:
            import json
            with open(args.result_path, 'w') as f:
                json.dump(final_report, f, indent=4)
            print(f"Results saved to {args.result_path}")
            
    except Exception as e:
        print(final_report)

if __name__ == "__main__":
    main()
