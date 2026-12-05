"""Adapt spatial priors with matched pixel, semantic, and regional losses."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import resnet18

from agrisr.data import LesionCrops, SourcePairs
from agrisr.losses import LesionDetailLoss, semantic_loss
from agrisr.model import load_model
from agrisr.parameters import enable_training_checkpointing, select_spatial_priors


def update(model, teacher, selected, optimizer, pairs, regions, index, config, arm, device):
    optimizer.zero_grad(set_to_none=True)
    count = config["source_per_update"]
    semantic_weight = config["lambda_semantic"] if arm in ("semantic", "full") else 0
    detail_weight = config["lambda_detail"] if arm in ("detail", "full") else 0
    total = 0.0
    for j in range(index * count, (index + 1) * count):
        image, clean, label = pairs[j]
        target = clean[None].to(device)
        prediction = model(image[None].to(device))
        loss = F.l1_loss(prediction, target)
        if semantic_weight:
            loss = loss + semantic_weight * semantic_loss(
                prediction, target, torch.tensor([label], device=device), teacher
            )
        (loss / count).backward()
        total += float(loss.detach()) / count
    image, clean, weight, _ = regions[index]
    prediction = model(image[None].to(device))
    target = clean[None].to(device)
    loss = F.l1_loss(prediction, target)
    if detail_weight:
        loss = loss + detail_weight * LesionDetailLoss()(
            prediction, target, weight[None].to(device)
        )
    (loss / count).backward()
    total += float(loss.detach()) / count
    norm = torch.nn.utils.clip_grad_norm_(
        list(selected.values()), config["optimizer"]["gradient_clip_norm"], error_if_nonfinite=True
    )
    optimizer.step()
    return {"loss": total, "gradient_norm": float(norm)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model.json")
    parser.add_argument("--training-config", default="configs/training.json")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--teacher")
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--region-manifest", required=True)
    parser.add_argument("--arm", choices=["l1", "semantic", "detail", "full"], default="full")
    parser.add_argument("--seed", type=int, choices=[42, 123, 2026], default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.training_config).read_text())
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.arm in ("semantic", "full") and not args.teacher:
        parser.error("--teacher is required for semantic supervision")
    if (args.output / "final.pt").exists():
        parser.error("Choose an output directory without an existing final.pt")
    model = load_model(args.config, args.backbone, device=args.device)
    selected = select_spatial_priors(model)
    enable_training_checkpointing(model)
    teacher = None
    if args.teacher:
        state = torch.load(args.teacher, map_location="cpu", weights_only=False)
        if state["classes"] != config["classes"]:
            raise ValueError("Teacher class order does not match training configuration")
        teacher = resnet18(weights=None)
        teacher.fc = torch.nn.Linear(512, len(config["classes"]))
        teacher.load_state_dict(state["model"], strict=True)
        teacher.eval().requires_grad_(False).to(args.device)
    pairs = SourcePairs(args.source_manifest, args.seed, config)
    regions = LesionCrops(args.region_manifest, args.seed, config["updates"], config["patch"])
    if len(pairs) != config["updates"] * config["source_per_update"]:
        raise ValueError("Source-pair count does not match the update budget")
    options = config["optimizer"]
    optimizer = torch.optim.AdamW(
        list(selected.values()),
        lr=options["lr"],
        weight_decay=options["weight_decay"],
        betas=tuple(options["betas"]),
        eps=options["eps"],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    for step in range(config["updates"]):
        history.append(
            update(
                model,
                teacher,
                selected,
                optimizer,
                pairs,
                regions,
                step,
                config,
                args.arm,
                args.device,
            )
        )
        if (step + 1) % 25 == 0 or step + 1 == config["updates"]:
            print(
                f"{args.arm} seed={args.seed} step={step + 1}/{config['updates']} "
                f"loss={history[-1]['loss']:.6f}",
                flush=True,
            )
    state = {
        "priors": {n: p.detach().cpu() for n, p in selected.items()},
        "optimizer_steps": config["updates"],
        "arm": args.arm,
        "seed": args.seed,
        "training_config": config,
        "model_config": json.loads(Path(args.config).read_text()),
    }
    torch.save(state, args.output / "final.pt")
    (args.output / "training.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
