#!/usr/bin/env python3
"""
Cross-dataset training for BLIP Dual Regressor.

Train on each dataset full split; validate on 1000 fixed-seed samples from each
target full set; test on each target full set.
"""

import os, sys, argparse, random, json, numpy as np
import scipy.stats, torch, torch.nn as nn, tqdm

if 'CUDA_VISIBLE_DEVICES' not in os.environ:
    _device_idx = '0'
    for i, a in enumerate(sys.argv):
        if a == '--device' and i + 1 < len(sys.argv):
            _val = sys.argv[i + 1]
            _device_idx = _val.replace('cuda:', '') if 'cuda:' in _val else _val
            break
    os.environ['CUDA_VISIBLE_DEVICES'] = _device_idx
    import torch.cuda
    torch.cuda.set_device(0)

_ROOT = os.path.dirname(os.path.abspath(__file__))
from utils import (_preprocess2, _preprocess3, get_logger, log_and_print,
                   set_dataset_aigc_3k, set_dataset_aigc_2023,
                   set_dataset_pkuI2I, set_dataset_aigc_50k)
from blip_dual_regressor import BLIPDualRegressor

CONFIG = {
    '3k': {
        'full_csv': os.path.join(_ROOT, 'Database', 'full', 'AGIQA3K_full.csv'),
        'image_root': os.path.join(_ROOT, 'data', 'AGIQA-3k', 'Image'),
        'loader_fn': 'set_dataset_aigc_3k',
    },
    '2023': {
        'full_csv': os.path.join(_ROOT, 'Database', 'full', 'AIGCIQA2023_full.csv'),
        'image_root': os.path.join(_ROOT, 'data', 'AIGCIQA2023', 'Image'),
        'loader_fn': 'set_dataset_aigc_2023',
    },
    'pku': {
        'full_csv': os.path.join(_ROOT, 'Database', 'full', 'pkuI2I_full.csv'),
        'image_root': os.path.join(_ROOT, 'data', 'PKU-AIGIQA-4K', 'I2I', 'Generated_image', 'All'),
        'loader_fn': 'set_dataset_pkuI2I',
    },
    'eval': {
        'full_jsonl': os.path.join(_ROOT, 'Database', 'full', 'EvalMi50K_full.jsonl'),
        'image_root': os.path.join(_ROOT, 'data', 'EvalMi-50K'),
        'loader_fn': 'set_dataset_aigc_50k',
    },
}
ALL_DS = ['3k', '2023', 'pku', 'eval']

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def build_optimizer(model, backbone_lr, new_lr, wd):
    bp, hp = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        (bp if n.startswith(("reward.", "blip.")) else hp).append(p)
    return torch.optim.AdamW([{"params": bp, "lr": backbone_lr}, {"params": hp, "lr": new_lr}], weight_decay=wd)

def get_loader(ds_name, csv_or_jsonl, bs, img_root, nw, prep, npatch, is_test):
    fn_map = {'3k': set_dataset_aigc_3k, '2023': set_dataset_aigc_2023,
              'pku': set_dataset_pkuI2I, 'eval': set_dataset_aigc_50k}
    return fn_map[ds_name](csv_or_jsonl, bs, img_root, nw, prep, npatch, is_test)

@torch.no_grad()
def evaluate(model, loader, device, use_amp, logger):
    model.eval()
    q_mos, q_hat, a_mos, a_hat = [], [], [], []
    for b in tqdm.tqdm(loader, desc="Eval", leave=False):
        x = b["I"].to(device)
        q_mos += b["mos"].cpu().tolist(); a_mos += b["amos"].cpu().tolist()
        with torch.cuda.amp.autocast(enabled=use_amp):
            o = model(x, b["prompt"])
        q_hat += o["quality"].detach().float().cpu().tolist()
        a_hat += o["alignment"].detach().float().cpu().tolist()
    sq = scipy.stats.mstats.spearmanr(q_mos, q_hat)[0]
    pq = scipy.stats.pearsonr(q_mos, q_hat)[0]
    sa = scipy.stats.mstats.spearmanr(a_mos, a_hat)[0]
    pa = scipy.stats.pearsonr(a_mos, a_hat)[0]
    r = {"q_srcc": float(0 if sq is None or np.isnan(sq) else sq),
         "q_plcc": float(0 if pq is None or np.isnan(pq) else pq),
         "a_srcc": float(0 if sa is None or np.isnan(sa) else sa),
         "a_plcc": float(0 if pa is None or np.isnan(pa) else pa)}
    log_and_print(logger, f"  q_SRCC={r['q_srcc']:.4f} q_PLCC={r['q_plcc']:.4f} c_SRCC={r['a_srcc']:.4f} c_PLCC={r['a_plcc']:.4f}")
    return r

def run_one(train_ds, args):
    test_dss = [d for d in ALL_DS if d != train_ds]
    exp = f"{train_ds}"
    out_dir = os.path.join(args.output_dir, exp)
    os.makedirs(out_dir, exist_ok=True)
    logger = get_logger(os.path.join(out_dir, "log.txt"), exp)
    log_and_print(logger, f"\n{'='*60}\nCross-Dataset: train={train_ds} test={test_dss}\n{'='*60}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    pre2, pre3 = _preprocess2(), _preprocess3()
    use_amp = (device.type == "cuda") and (not args.no_amp)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    model = BLIPDualRegressor(imagereward_name=args.imagereward_name,
                              hidden_dim=args.hidden_dim,
                              dropout=args.dropout,
                              freeze_mode=args.freeze_mode,
                              fix_rate=args.fix_rate).to(device)
    opt = build_optimizer(model, args.backbone_lr, args.new_lr, args.weight_decay)

    cfg = CONFIG[train_ds]
    train_file = cfg.get('full_csv') or cfg.get('full_jsonl')
    log_and_print(logger, f"train file: {train_file}")
    train_ld = get_loader(train_ds, train_file, args.batch_size,
                          cfg['image_root'], args.num_workers, pre3,
                          args.train_patch, False)
    log_and_print(logger, f"train samples: {len(train_ld.dataset)}")

    all_test_records = {}
    val_lds = {}
    val_indices = {}
    for td in test_dss:
        tcfg = CONFIG[td]
        tf = tcfg.get('full_csv') or tcfg.get('full_jsonl')

        if td == 'eval':
            recs = []
            with open(tf) as f:
                for line in f:
                    if line.strip(): recs.append(json.loads(line.strip()))
            all_test_records[td] = recs
            n_total = len(recs)
        else:
            import pandas as pd
            df = pd.read_csv(tf)
            all_test_records[td] = df
            n_total = len(df)
        log_and_print(logger, f"  target {td}: {n_total} samples (full)")

        rng = np.random.RandomState(args.seed + ALL_DS.index(td) * 137)
        idxs = (sorted(rng.choice(n_total, 1000, replace=False).tolist())
                if n_total > 1000 else list(range(n_total)))
        val_indices[td] = idxs
        log_and_print(logger, f"  val {td}: {len(idxs)} samples (fixed seed)")

        tmp = os.path.join(out_dir, f"tmp_val_{td}.{'jsonl' if td == 'eval' else 'csv'}")
        if td == 'eval':
            with open(tmp, 'w') as ff:
                for i in idxs:
                    ff.write(json.dumps(recs[i]) + '\n')
        else:
            all_test_records[td].iloc[idxs].to_csv(tmp, index=False)

        val_lds[td] = get_loader(td, tmp, args.batch_size, tcfg['image_root'],
                                 args.num_workers, pre2, args.val_patch, True)

    best_score = {td: -1e9 for td in test_dss}
    no_imp = {td: 0 for td in test_dss}
    best_ep = {td: 0 for td in test_dss}
    criterion = nn.L1Loss() if args.reg_type == "l1" else nn.MSELoss()

    for ep in range(args.epochs):
        model.train()
        for b in tqdm.tqdm(train_ld, desc=f"E{ep}", leave=False):
            x = b["I"].to(device)
            q_gt = b["mos"].float().to(device).view(-1)
            a_gt = b["amos"].float().to(device).view(-1)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                o = model(x, b["prompt"])
                loss = args.lambda_q * criterion(o["quality"].view(-1), q_gt) + \
                       args.lambda_a * criterion(o["alignment"].view(-1), a_gt)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()

        log_and_print(logger, f"\nEpoch {ep}")

        improved_any = False
        for td in test_dss:
            log_and_print(logger, f"  Val_{td}:")
            r = evaluate(model, val_lds[td], device, use_amp, logger)
            score = r['q_srcc'] + r['a_srcc']
            if score > best_score[td]:
                best_score[td] = score; best_ep[td] = ep
                no_imp[td] = 0; improved_any = True
                torch.save({'epoch': ep, 'state': model.state_dict(), 'score': score},
                           os.path.join(out_dir, f"best_{td}.pth"))
                log_and_print(logger, f"  >> NEW BEST {td} (q+c={score:.4f})")
            else:
                no_imp[td] += 1

        info = " | ".join([f"{td}:best={best_score[td]:.3f}@e{best_ep[td]},noimp={no_imp[td]}"
                           for td in test_dss])
        log_and_print(logger, f"  STATUS: {info}")

        if all(no_imp[td] >= args.patience for td in test_dss):
            log_and_print(logger, f"EARLY STOP at epoch {ep}")
            break

    log_and_print(logger, f"\n{'='*60}\nFINAL TEST on FULL sets\n{'='*60}")
    results = {}
    for td in test_dss:
        ckpt = os.path.join(out_dir, f"best_{td}.pth")
        if not os.path.exists(ckpt):
            log_and_print(logger, f"WARN: no checkpoint for {td}")
            results[td] = {'q_srcc': 0.0, 'a_srcc': 0.0}
            continue
        model.load_state_dict(torch.load(ckpt, map_location=device)['state'])
        tcfg = CONFIG[td]
        tf = tcfg.get('full_csv') or tcfg.get('full_jsonl')
        full_ld = get_loader(td, tf, args.batch_size, tcfg['image_root'],
                             args.num_workers, pre2, args.val_patch, True)
        log_and_print(logger, f"\n{td} full ({len(full_ld.dataset)} samples):")
        r = evaluate(model, full_ld, device, use_amp, logger)
        results[td] = r
        log_and_print(logger, f"  >>> {td} q_SRCC={r['q_srcc']:.4f} c_SRCC={r['a_srcc']:.4f}")
    return results

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_dataset", default="all", choices=['3k','2023','pku','eval','all'])
    p.add_argument("--output_dir", default="./outputs_cross")
    p.add_argument("--imagereward_name", default="ImageReward-v1.0")
    p.add_argument("--freeze_mode", default="partial")
    p.add_argument("--fix_rate", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=6)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--train_patch", type=int, default=8)
    p.add_argument("--val_patch", type=int, default=15)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--backbone_lr", type=float, default=1e-5)
    p.add_argument("--new_lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--lambda_q", type=float, default=1.0)
    p.add_argument("--lambda_a", type=float, default=1.0)
    p.add_argument("--reg_type", default="l1")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20)
    p.add_argument("--no_amp", action="store_true")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    tasks = ALL_DS if args.train_dataset == "all" else [args.train_dataset]

    all_res = {}
    for ds in tasks:
        print(f"\n{'#'*60}\n# train: {ds}\n{'#'*60}")
        all_res[ds] = run_one(ds, args)

    print("\n" + "=" * 90)
    print("Cross-Dataset SRCC Summary")
    print("=" * 90)
    hdr = f"{'Train':<8}"
    for ds in tasks: hdr += f"{ds}_q{'':>10} {ds}_c{'':>10}"
    print(hdr)
    print("-" * 90)
    for td in ALL_DS:
        row = f"{td:<8}"
        for ds in tasks:
            if ds == td: row += f"{'N/A':<22}"
            else:
                r = all_res[ds].get(td, {})
                row += f"q={r.get('q_srcc',0):.4f} c={r.get('a_srcc',0):.4f} "
        print(row)
    print("=" * 90)

    with open(os.path.join(args.output_dir, "summary.txt"), 'w') as f:
        f.write("Cross-Dataset SRCC Summary\n" + "=" * 90 + "\n")
        f.write(hdr + "\n" + "-" * 90 + "\n")
        for td in ALL_DS:
            row = f"{td:<8}"
            for ds in tasks:
                if ds == td: row += f"{'N/A':<22}"
                else:
                    r = all_res[ds].get(td, {})
                    row += f"q={r.get('q_srcc',0):.4f} c={r.get('a_srcc',0):.4f} "
            f.write(row + "\n")
    print(f"\nResults saved to: {os.path.join(args.output_dir, 'summary.txt')}")

if __name__ == '__main__': main()
