"""Train improved 4-class Smart Agriculture V2 model.

Recommended: run on a GPU (Google Colab / Kaggle / local GPU).
Example:
  python ml/train.py --data data/dataset --epochs 18 --output models
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms

LABELS = ["leaf_spot", "blight", "healthy", "virus"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def make_transforms(image_size: int, train: bool):
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(18),
                transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
                transforms.RandomErasing(p=0.12, scale=(0.02, 0.12)),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def build_model(architecture: str) -> nn.Module:
    if architecture == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, len(LABELS))
        return model
    if architecture == "efficientnet_v2_s":
        weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
        model = models.efficientnet_v2_s(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(nn.Dropout(0.25), nn.Linear(in_features, len(LABELS)))
        return model
    raise ValueError(f"Unsupported architecture: {architecture}")


def set_backbone_trainable(model: nn.Module, architecture: str, trainable: bool) -> None:
    backbone = model.features
    for parameter in backbone.parameters():
        parameter.requires_grad = trainable


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_true, all_pred = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        all_pred.extend(logits.argmax(1).cpu().tolist())
        all_true.extend(targets.tolist())
    accuracy = float(np.mean(np.array(all_true) == np.array(all_pred)))
    report = classification_report(
        all_true,
        all_pred,
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(all_true, all_pred).tolist()
    return accuracy, report, matrix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/dataset"))
    parser.add_argument("--output", type=Path, default=Path("models"))
    parser.add_argument("--architecture", default="mobilenet_v3_large", choices=["mobilenet_v3_large", "efficientnet_v2_s"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--freeze-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--fine-tune-lr", type=float, default=3e-5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cpu":
        print("Warning: CPU training will be slow. A GPU is strongly recommended.")

    datasets_by_split = {}
    for split in ("train", "validation", "test"):
        dataset = datasets.ImageFolder(
            args.data / split,
            transform=make_transforms(args.image_size, train=split == "train"),
        )
        # ImageFolder sorts folders alphabetically; remap to fixed LABELS order.
        remap = {dataset.class_to_idx[label]: index for index, label in enumerate(LABELS)}
        dataset.samples = [(path, remap[target]) for path, target in dataset.samples]
        dataset.targets = [target for _, target in dataset.samples]
        datasets_by_split[split] = dataset
        print(split, Counter(LABELS[target] for target in dataset.targets))

    train_targets = datasets_by_split["train"].targets
    class_counts = Counter(train_targets)
    sample_weights = [1.0 / class_counts[target] for target in train_targets]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    loaders = {
        "train": DataLoader(
            datasets_by_split["train"],
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=2,
            pin_memory=device.type == "cuda",
        ),
        "validation": DataLoader(
            datasets_by_split["validation"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=device.type == "cuda",
        ),
        "test": DataLoader(
            datasets_by_split["test"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=device.type == "cuda",
        ),
    }

    model = build_model(args.architecture).to(device)
    set_backbone_trainable(model, args.architecture, False)

    class_weights = torch.tensor(
        [1.0 / class_counts[index] for index in range(len(LABELS))],
        dtype=torch.float32,
        device=device,
    )
    class_weights = class_weights / class_weights.mean()
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.output.mkdir(parents=True, exist_ok=True)
    best_macro_f1 = -1.0
    best_path = args.output / "best_model.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            set_backbone_trainable(model, args.architecture, True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.fine_tune_lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - args.freeze_epochs)
            )
            print("Backbone unfrozen for fine-tuning")

        model.train()
        running_loss = 0.0
        seen = 0
        started = time.time()
        for images, targets in loaders["train"]:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(images)
            seen += len(images)
        scheduler.step()

        val_accuracy, val_report, _ = evaluate(model, loaders["validation"], device)
        macro_f1 = float(val_report["macro avg"]["f1-score"])
        row = {
            "epoch": epoch,
            "train_loss": running_loss / seen,
            "validation_accuracy": val_accuracy,
            "validation_macro_f1": macro_f1,
            "seconds": round(time.time() - started, 1),
        }
        history.append(row)
        print(row)

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            torch.save(
                {
                    "architecture": args.architecture,
                    "image_size": args.image_size,
                    "labels": LABELS,
                    "state_dict": model.state_dict(),
                    "validation_accuracy": val_accuracy,
                    "validation_macro_f1": macro_f1,
                },
                best_path,
            )
            print("Saved new best checkpoint")

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    test_accuracy, test_report, test_matrix = evaluate(model, loaders["test"], device)

    metrics = {
        "architecture": args.architecture,
        "image_size": args.image_size,
        "labels": LABELS,
        "best_validation_accuracy": checkpoint["validation_accuracy"],
        "best_validation_macro_f1": checkpoint["validation_macro_f1"],
        "test_accuracy": test_accuracy,
        "test_macro_f1": float(test_report["macro avg"]["f1-score"]),
        "test_report": test_report,
        "test_confusion_matrix": test_matrix,
        "history": history,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.output / "labels.json").write_text(json.dumps({"labels": LABELS}, indent=2), encoding="utf-8")

    model.eval().cpu()
    dummy = torch.randn(1, 3, args.image_size, args.image_size)
    torch.onnx.export(
        model,
        dummy,
        args.output / "disease_model.onnx",
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(json.dumps({k: metrics[k] for k in ("best_validation_accuracy", "best_validation_macro_f1", "test_accuracy", "test_macro_f1")}, indent=2))
    print("Exported", args.output / "disease_model.onnx")


if __name__ == "__main__":
    main()
