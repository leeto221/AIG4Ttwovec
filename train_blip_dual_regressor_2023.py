import os
import sys
import time
import random
import argparse
import numpy as np
import scipy.stats
import torch
import torch.nn as nn
import tqdm
from torch.optim import lr_scheduler

from utils import (
    set_dataset_aigc_2023,
    _preprocess2,
    _preprocess3,
    get_logger,
    log_and_print,
)

from blip_dual_regressor import BLIPDualRegressor


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_optimizer(model, backbone_lr: float, new_lr: float, weight_decay: float):
    backbone_params = []
    head_params = []

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("reward.") or n.startswith("blip."):
            backbone_params.append(p)
        else:
            head_params.append(p)

    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": new_lr},
        ],
        weight_decay=weight_decay,
    )


@torch.no_grad()
def evaluate(model, loader, device, use_amp, logger):
    model.eval()

    q_mos, q_hat = [], []
    a_mos, a_hat = [], []

    for sample_batched in tqdm.tqdm(loader, desc="Eval"):
        x = sample_batched["I"].to(device)
        q_gt = sample_batched["mos"]
        a_gt = sample_batched["amos"]
        prompts = sample_batched["prompt"]

        q_mos += q_gt.cpu().tolist()
        a_mos += a_gt.cpu().tolist()

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(x, prompts)
            q_pred = outputs["quality"]
            a_pred = outputs["alignment"]

        q_hat += q_pred.detach().float().cpu().tolist()
        a_hat += a_pred.detach().float().cpu().tolist()

    srcc_q = scipy.stats.mstats.spearmanr(x=q_mos, y=q_hat)[0]
    plcc_q = scipy.stats.pearsonr(x=q_mos, y=q_hat)[0]
    srcc_a = scipy.stats.mstats.spearmanr(x=a_mos, y=a_hat)[0]
    plcc_a = scipy.stats.pearsonr(x=a_mos, y=a_hat)[0]

    srcc_q = 0.0 if srcc_q is None or np.isnan(srcc_q) else float(srcc_q)
    plcc_q = 0.0 if plcc_q is None or np.isnan(plcc_q) else float(plcc_q)
    srcc_a = 0.0 if srcc_a is None or np.isnan(srcc_a) else float(srcc_a)
    plcc_a = 0.0 if plcc_a is None or np.isnan(plcc_a) else float(plcc_a)

    q_score = 0.5 * (srcc_q + plcc_q)
    a_score = 0.5 * (srcc_a + plcc_a)
    qa_score = q_score + a_score

    log_and_print(
        logger,
        f"Eval - Quality SRCC:{srcc_q:.4f} PLCC:{plcc_q:.4f} | "
        f"Alignment SRCC:{srcc_a:.4f} PLCC:{plcc_a:.4f} | "
        f"Q:{q_score:.4f} A:{a_score:.4f} QA:{qa_score:.4f}",
    )
    return {
        "q_srcc": srcc_q,
        "q_plcc": plcc_q,
        "a_srcc": srcc_a,
        "a_plcc": plcc_a,
        "q_score": q_score,
        "a_score": a_score,
        "qa_score": qa_score,
    }


def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    scaler,
    device,
    epoch,
    use_amp,
    logger,
    lambda_q: float,
    lambda_a: float,
    reg_type: str = "l1",
):
    model.train()
    reg_criterion = nn.L1Loss() if reg_type == "l1" else nn.MSELoss()

    running_loss = 0.0
    running_q = 0.0
    running_a = 0.0

    loop = tqdm.tqdm(loader, desc=f"Epoch:{epoch}")
    for step, sample_batched in enumerate(loop):
        x = sample_batched["I"].to(device)
        q_gt = sample_batched["mos"].float().to(device).view(-1)
        a_gt = sample_batched["amos"].float().to(device).view(-1)
        prompts = sample_batched["prompt"]

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(x, prompts)
            q_pred = outputs["quality"].view(-1)
            a_pred = outputs["alignment"].view(-1)

            q_loss = reg_criterion(q_pred, q_gt)
            a_loss = reg_criterion(a_pred, a_gt)
            loss = lambda_q * q_loss + lambda_a * a_loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += float(loss.detach().cpu().item())
        running_q += float(q_loss.detach().cpu().item())
        running_a += float(a_loss.detach().cpu().item())

        avg_loss = running_loss / (step + 1)
        avg_q = running_q / (step + 1)
        avg_a = running_a / (step + 1)
        loop.set_description(f"Epoch:{epoch} Loss:{avg_loss:.4f} Q:{avg_q:.4f} A:{avg_a:.4f}")

    scheduler.step()

    log_and_print(
        logger,
        f"Epoch {epoch} finished | Loss:{running_loss / max(len(loader),1):.4f} "
        f"Q:{running_q / max(len(loader),1):.4f} A:{running_a / max(len(loader),1):.4f}",
    )


def parse_args():
    parser = argparse.ArgumentParser("BLIP-only dual regression for AIGC IQA")
    parser.add_argument("--database_root", type=str, required=True)
    parser.add_argument("--image_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--imagereward_name", type=str, default="ImageReward-v1.0")
    parser.add_argument("--freeze_mode", type=str, default="partial", choices=["none", "partial", "full"])
    parser.add_argument("--fix_rate", type=float, default=0.5)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--train_patch", type=int, default=8)
    parser.add_argument("--val_patch", type=int, default=15)

    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--backbone_lr", type=float, default=1e-5)
    parser.add_argument("--new_lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--lambda_q", type=float, default=1.0)
    parser.add_argument("--lambda_a", type=float, default=1.0)
    parser.add_argument("--reg_type", type=str, default="l1", choices=["l1", "mse"])

    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--num_sessions", type=int, default=10)
    parser.add_argument("--session_start", type=int, default=1)
    parser.add_argument("--session_end", type=int, default=10)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--early_stop", type=int, default=0, help="early stop patience, 0 means disabled")

    return parser.parse_args()


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger = get_logger(os.path.join(args.output_dir, "train_test.log"), "log")

    preprocess2 = _preprocess2()
    preprocess3 = _preprocess3()

    use_amp = (device.type == "cuda") and (not args.no_amp)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best_result_list = []

    for session in range(args.session_start, args.session_end + 1):
        log_and_print(logger, "\n" + "=" * 60)
        log_and_print(logger, f"Session {session}/{args.num_sessions}")
        log_and_print(logger, "=" * 60 + "\n")

        train_csv = os.path.join(args.database_root, str(session), "train.csv")
        val_csv = os.path.join(args.database_root, str(session), "val.csv")
        session_out = os.path.join(args.output_dir, f"fold_{session}")
        os.makedirs(session_out, exist_ok=True)

        train_loader = set_dataset_aigc_2023(
            train_csv,
            args.batch_size,
            args.image_root,
            args.num_workers,
            preprocess3,
            args.train_patch,
            False,
        )
        val_loader = set_dataset_aigc_2023(
            val_csv,
            args.batch_size,
            args.image_root,
            args.num_workers,
            preprocess2,
            args.val_patch,
            True,
        )

        model = BLIPDualRegressor(
            imagereward_name=args.imagereward_name,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            freeze_mode=args.freeze_mode,
            fix_rate=args.fix_rate,
            quality_use_all_views=True,
        ).to(device)
        model.float()

        optimizer = build_optimizer(
            model,
            backbone_lr=args.backbone_lr,
            new_lr=args.new_lr,
            weight_decay=args.weight_decay,
        )
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(5, args.epochs))

        best_result = {
            "qa_score": -1e9,
            "quality_score": 0.0,
            "alignment_score": 0.0,
            "quality_srcc": 0.0,
            "quality_plcc": 0.0,
            "alignment_srcc": 0.0,
            "alignment_plcc": 0.0,
        }
        best_epoch = -1
        early_stop_counter = 0
        early_stop_patience = args.early_stop if args.early_stop > 0 else args.epochs

        for epoch in range(args.epochs):
            train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
                epoch=epoch,
                use_amp=use_amp,
                logger=logger,
                lambda_q=args.lambda_q,
                lambda_a=args.lambda_a,
                reg_type=args.reg_type,
            )

            result = evaluate(model, val_loader, device, use_amp, logger)
            if result["qa_score"] > best_result["qa_score"]:
                best_result["qa_score"] = result["qa_score"]
                best_result["quality_score"] = result["q_score"]
                best_result["alignment_score"] = result["a_score"]
                best_result["quality_srcc"] = result["q_srcc"]
                best_result["quality_plcc"] = result["q_plcc"]
                best_result["alignment_srcc"] = result["a_srcc"]
                best_result["alignment_plcc"] = result["a_plcc"]
                best_epoch = epoch
                early_stop_counter = 0

                ckpt_path = os.path.join(session_out, "best.pth")
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_result": best_result,
                        "args": vars(args),
                    },
                    ckpt_path,
                )
                log_and_print(logger, f"New best saved to: {ckpt_path}")
            else:
                early_stop_counter += 1
                if args.early_stop > 0:
                    log_and_print(logger, f"No improvement for {early_stop_counter}/{early_stop_patience} epochs")
                if early_stop_counter >= early_stop_patience:
                    log_and_print(logger, f"Early stopping at epoch {epoch} (QA score not improved for {early_stop_patience} epochs)")
                    break

        log_and_print(
            logger,
            f"Session {session} best epoch:{best_epoch} | "
            f"Q:{best_result['quality_score']:.4f} "
            f"A:{best_result['alignment_score']:.4f} "
            f"QA:{best_result['qa_score']:.4f}"
        )
        best_result_list.append(best_result)

    avg_q_srcc = np.mean([x["quality_srcc"] for x in best_result_list])
    avg_q_plcc = np.mean([x["quality_plcc"] for x in best_result_list])
    avg_a_srcc = np.mean([x["alignment_srcc"] for x in best_result_list])
    avg_a_plcc = np.mean([x["alignment_plcc"] for x in best_result_list])

    log_and_print(logger, "\n" + "=" * 60)
    log_and_print(
        logger,
        f"Average Quality  SRCC:{avg_q_srcc:.4f} PLCC:{avg_q_plcc:.4f}"
    )
    log_and_print(
        logger,
        f"Average Alignment SRCC:{avg_a_srcc:.4f} PLCC:{avg_a_plcc:.4f}"
    )
    log_and_print(logger, "=" * 60 + "\n")


if __name__ == "__main__":
    args = parse_args()
    main(args)
