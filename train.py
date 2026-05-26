"""
train.py — MobileNetV3-Small Freeze Depth Study
================================================
Runs all 45 training experiments (5 freeze configs × 3 datasets × 3 seeds).
Results are written to results.csv after EVERY run so progress is never lost.

Author : Yash Jain, Ramanujan College, University of Delhi
Study  : Effect of Layer Freeze Depth on Fine-tuning Accuracy of
         MobileNetV3-Small Across Domains with Varying ImageNet Similarity

Usage:
    python train.py                     # run all 45 experiments
    python train.py --dataset CIFAR10   # run only CIFAR-10 (15 runs)
    python train.py --resume            # skip already-completed runs (reads CSV)
"""

import os
import csv
import time
import random
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION — change paths here if needed
# ─────────────────────────────────────────────────────────────────────────────
CONFIG = {
    # Paths
    "data_root"       : "./data",               # datasets downloaded here
    "results_csv"     : "./results.csv",         # raw results written here
    "checkpoint_dir"  : "./checkpoints",         # saved model checkpoints

    # Experiment grid
    "freeze_pcts"     : [0, 25, 50, 75, 100],   # 5 freeze configurations
    "seeds"           : [42, 123, 456],          # 3 random seeds per run
    "datasets"        : ["CIFAR10", "Food101", "PlantVillage"],

    # Training hyperparameters
    "epochs"          : 15,
    "batch_size"      : 32,
    "lr_backbone"     : 1e-4,    # lower LR for pretrained backbone layers
    "lr_head"         : 1e-3,    # higher LR for randomly initialised head
    "num_workers"     : 2,

    # Dataset-specific settings
    "num_classes"     : {
        "CIFAR10"      : 10,
        "Food101"      : 10,     # 10-class subset
        "PlantVillage" : 38,
    },

    # Food-101: 10 classes selected for diversity
    "food101_classes" : [
        "pizza", "sushi", "steak", "ice_cream", "waffles",
        "dumplings", "bibimbap", "baklava", "churros", "gyoza"
    ],

    # ImageNet normalisation (used for ALL datasets)
    "img_mean"        : [0.485, 0.456, 0.406],
    "img_std"         : [0.229, 0.224, 0.225],
    "img_size"        : 224,
}

# CSV column headers
CSV_HEADERS = [
    "dataset", "freeze_pct", "seed", "run_id",
    "top1_accuracy", "macro_f1",
    "train_time_min", "epochs_trained",
    "trainable_params", "total_params",
    "timestamp"
]

# ─────────────────────────────────────────────────────────────────────────────
#  REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────────────────────
def set_all_seeds(seed: int):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Enforce deterministic cuDNN behaviour (slight speed cost)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"    [Seed] All seeds set to {seed}. cuDNN deterministic=True.")


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL
# ─────────────────────────────────────────────────────────────────────────────
def load_fresh_model(num_classes: int) -> nn.Module:
    """
    Load a fresh pretrained MobileNetV3-Small every time.
    Replace the classification head for the target number of classes.
    """
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    # Replace final Linear(1024 → 1000) with Linear(1024 → num_classes)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    # Note: head is randomly initialised here — always trainable
    return model


def apply_freeze_config(model: nn.Module, freeze_pct: int):
    """
    Freeze the first freeze_pct% of backbone blocks.

    CRITICAL: After freezing parameters with requires_grad=False,
    frozen blocks are also set to eval() mode to prevent BatchNorm
    running statistics from updating. This is applied at the start
    of every training epoch (see train_one_epoch).

    Args:
        model      : MobileNetV3-Small model
        freeze_pct : percentage of backbone blocks to freeze (0-100)
    """
    backbone_blocks = list(model.features)   # 16 sequential blocks
    n_total  = len(backbone_blocks)          # always 16
    n_freeze = int(n_total * freeze_pct / 100)

    print(f"    [Freeze] {freeze_pct}% — freezing {n_freeze}/{n_total} backbone blocks")

    for i, block in enumerate(backbone_blocks):
        if i < n_freeze:
            # Freeze affine parameters
            for param in block.parameters():
                param.requires_grad = False
        else:
            # Ensure unfrozen blocks are trainable
            for param in block.parameters():
                param.requires_grad = True

    # Classifier head is ALWAYS trainable
    for param in model.classifier.parameters():
        param.requires_grad = True

    # Count and report trainable vs total params
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"    [Params] Trainable: {trainable:,} / Total: {total:,} ({trainable/total*100:.1f}%)")
    return trainable, total


def enforce_frozen_eval(model: nn.Module, freeze_pct: int):
    """
    Called at the start of EVERY training epoch after model.train().
    Sets frozen backbone blocks back to eval() to lock their
    BatchNorm running_mean and running_var statistics.

    Without this, BatchNorm statistics continue updating even when
    requires_grad=False, causing implicit domain adaptation in
    supposedly frozen layers.
    """
    backbone_blocks = list(model.features)
    n_freeze = int(len(backbone_blocks) * freeze_pct / 100)
    for i, block in enumerate(backbone_blocks):
        if i < n_freeze:
            block.eval()


# ─────────────────────────────────────────────────────────────────────────────
#  DATASETS
# ─────────────────────────────────────────────────────────────────────────────
def get_transforms(train: bool):
    """
    Preprocessing pipeline.
    Training: augmentation (RandomHorizontalFlip, RandomCrop) + normalise.
    Test:     resize + normalise only (no augmentation).
    ImageNet statistics used for ALL datasets (required for pretrained weights).
    """
    if train:
        return transforms.Compose([
            transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomCrop(CONFIG["img_size"], padding=4),
            transforms.ToTensor(),
            transforms.Normalize(CONFIG["img_mean"], CONFIG["img_std"]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
            transforms.ToTensor(),
            transforms.Normalize(CONFIG["img_mean"], CONFIG["img_std"]),
        ])


def get_cifar10_loaders():
    """CIFAR-10: 50,000 train / 10,000 test. Downloads automatically."""
    root = os.path.join(CONFIG["data_root"], "cifar10")
    train_ds = torchvision.datasets.CIFAR10(root=root, train=True,
                   download=True, transform=get_transforms(train=True))
    test_ds  = torchvision.datasets.CIFAR10(root=root, train=False,
                   download=True, transform=get_transforms(train=False))
    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"],
                              shuffle=True,  num_workers=CONFIG["num_workers"],
                              pin_memory=True, drop_last=True)
    test_loader  = DataLoader(test_ds,  batch_size=CONFIG["batch_size"],
                              shuffle=False, num_workers=CONFIG["num_workers"],
                              pin_memory=True)
    return train_loader, test_loader


def get_food101_loaders():
    """
    Food-101: 10-class subset using ImageFolder (reliable, no internal API).

    MANUAL SETUP REQUIRED — see execution steps document.
    Expected folder structure BEFORE running:
        ./data/food101/images/
            baklava/        (750+ images)
            bibimbap/
            churros/
            dumplings/
            gyoza/
            ice_cream/
            pizza/
            steak/
            sushi/
            waffles/

    On first run, this function copies those 10 class folders into a
    dedicated subset directory and uses it for all subsequent runs.
    The full 101-class dataset does NOT need to be downloaded — only
    the 10 folders listed above are needed.

    How to get these folders: see the dataset download steps document.
    """
    import shutil

    root_all = os.path.join(CONFIG["data_root"], "food101", "images")
    root_sub = os.path.join(CONFIG["data_root"], "food101", "subset")
    target_classes = CONFIG["food101_classes"]

    # ── Validate source folder exists ────────────────────────────────────────
    if not os.path.exists(root_all):
        raise FileNotFoundError(
            f"\n\nFood-101 images folder not found at: {root_all}\n"
            f"Please create the folder and place the 10 class subfolders inside:\n"
            f"  {target_classes}\n"
            f"See the dataset download steps for detailed instructions.\n"
        )

    # ── Build 10-class subset folder on first run ────────────────────────────
    if not os.path.exists(root_sub):
        print(f"    [Food101] Building 10-class subset at {root_sub} ...")
        os.makedirs(root_sub, exist_ok=True)

        # Check all 10 classes exist before copying any
        missing = []
        for cls in target_classes:
            src = os.path.join(root_all, cls)
            if not os.path.exists(src):
                missing.append(cls)
        if missing:
            raise FileNotFoundError(
                f"\n\nThese Food-101 class folders were not found in {root_all}:\n"
                f"  {missing}\n"
                f"Check that the folder names match exactly (underscores, not hyphens).\n"
                f"Run this to see what folders exist:\n"
                f"  python -c \"import os; print(sorted(os.listdir('{root_all}')))\"\n"
            )

        for cls in target_classes:
            src = os.path.join(root_all, cls)
            dst = os.path.join(root_sub, cls)
            shutil.copytree(src, dst)
            n_imgs = len([f for f in os.listdir(dst)
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))])
            print(f"      Copied: {cls:<20} ({n_imgs} images)")
    else:
        print(f"    [Food101] Subset already exists at {root_sub} — skipping copy.")

    # ── Load dataset with ImageFolder ────────────────────────────────────────
    full_ds = torchvision.datasets.ImageFolder(
        root=root_sub,
        transform=get_transforms(train=True)
    )

    # Verify exactly 10 classes were found
    if len(full_ds.classes) != 10:
        raise ValueError(
            f"Expected 10 classes in Food-101 subset, found {len(full_ds.classes)}.\n"
            f"Classes found: {full_ds.classes}\n"
            f"Check that CONFIG['food101_classes'] matches the actual folder names.\n"
        )

    # ── Stratified 80/20 split ───────────────────────────────────────────────
    # random_state is intentionally NOT set — uses numpy global seed
    # set by set_all_seeds(seed) earlier in the run, so each seed
    # gets a genuinely different split.
    labels  = [lbl for _, lbl in full_ds.samples]
    indices = list(range(len(full_ds)))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, stratify=labels
    )

    train_ds = Subset(full_ds, train_idx)

    from copy import deepcopy
    test_full = deepcopy(full_ds)
    test_full.transform = get_transforms(train=False)
    test_ds = Subset(test_full, test_idx)

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"],
                              shuffle=True,  num_workers=CONFIG["num_workers"],
                              pin_memory=True, drop_last=True)
    test_loader  = DataLoader(test_ds,  batch_size=CONFIG["batch_size"],
                              shuffle=False, num_workers=CONFIG["num_workers"],
                              pin_memory=True)

    print(f"    [Food101] Classes ({len(full_ds.classes)}): {full_ds.classes}")
    print(f"    [Food101] Train: {len(train_ds):,} | Test: {len(test_ds):,}")
    return train_loader, test_loader


def get_plantvillage_loaders():
    """
    PlantVillage: ~54,000 images, 38 classes.

    MANUAL SETUP REQUIRED — see execution steps document.
    Expected folder structure BEFORE running:
        ./data/plantvillage/
            Apple___Apple_scab/
            Apple___Black_rot/
            Apple___Cedar_apple_rust/
            Apple___healthy/
            ... (38 class folders total)

    How to get these folders: see the dataset download steps document.
    Uses ImageFolder with stratified 80/20 train/test split.
    """
    from copy import deepcopy

    root = os.path.join(CONFIG["data_root"], "plantvillage")
    if not os.path.exists(root):
        raise FileNotFoundError(
            f"\n\nPlantVillage dataset not found at: {root}\n"
            f"Please download from Kaggle and place the 38 class folders at:\n"
            f"  {root}\n"
            f"See the dataset download steps for detailed instructions.\n"
        )

    # Check at least some class folders exist
    contents = [d for d in os.listdir(root)
                if os.path.isdir(os.path.join(root, d))]
    if len(contents) < 10:
        raise FileNotFoundError(
            f"\n\nPlantVillage folder exists but appears empty or incomplete.\n"
            f"Found {len(contents)} subfolder(s), expected 38.\n"
            f"Please re-check the extraction — class folders must be directly\n"
            f"inside {root}, not inside a subdirectory.\n"
            f"Folders found: {contents}\n"
        )

    print(f"    [PlantVillage] Found {len(contents)} class folders.")

    # ── Load full dataset ────────────────────────────────────────────────────
    full_ds = torchvision.datasets.ImageFolder(
        root=root,
        transform=get_transforms(train=True)
    )
    print(f"    [PlantVillage] Total images: {len(full_ds):,} "
          f"across {len(full_ds.classes)} classes.")

    # ── Stratified 80/20 split ───────────────────────────────────────────────
    # labels and indices MUST be defined before train_test_split.
    # random_state is intentionally NOT set — uses numpy global seed
    # set by set_all_seeds(seed) earlier in the run, so each seed
    # gets a genuinely different split.
    labels  = [lbl for _, lbl in full_ds.samples]
    indices = list(range(len(full_ds)))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, stratify=labels
    )

    train_ds = Subset(full_ds, train_idx)

    # Apply test-time transforms to test subset (no augmentation)
    test_full = deepcopy(full_ds)
    test_full.transform = get_transforms(train=False)
    test_ds = Subset(test_full, test_idx)

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"],
                              shuffle=True,  num_workers=CONFIG["num_workers"],
                              pin_memory=True, drop_last=True)
    test_loader  = DataLoader(test_ds,  batch_size=CONFIG["batch_size"],
                              shuffle=False, num_workers=CONFIG["num_workers"],
                              pin_memory=True)

    print(f"    [PlantVillage] Train: {len(train_ds):,} | Test: {len(test_ds):,}")
    return train_loader, test_loader


def get_loaders(dataset_name: str):
    """Route to the correct dataset loader."""
    loaders = {
        "CIFAR10"      : get_cifar10_loaders,
        "Food101"      : get_food101_loaders,
        "PlantVillage" : get_plantvillage_loaders,
    }
    if dataset_name not in loaders:
        raise ValueError(f"Unknown dataset: {dataset_name}. "
                         f"Choose from {list(loaders.keys())}")
    return loaders[dataset_name]()


# ─────────────────────────────────────────────────────────────────────────────
#  TRAINING AND EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device, freeze_pct):
    """
    Train for one epoch.
    CRITICAL: After model.train(), frozen blocks are set back to eval()
    to prevent their BatchNorm statistics from updating.
    """
    model.train()
    enforce_frozen_eval(model, freeze_pct)   # ← BatchNorm fix

    running_loss = 0.0
    correct = total = 0

    for batch_idx, (inputs, labels) in enumerate(loader):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        predicted = outputs.argmax(dim=1)
        correct  += (predicted == labels).sum().item()
        total    += labels.size(0)

        if (batch_idx + 1) % 100 == 0:
            print(f"      Batch {batch_idx+1}/{len(loader)} "
                  f"| Loss: {running_loss/(batch_idx+1):.4f} "
                  f"| Acc: {correct/total*100:.2f}%")

    epoch_loss = running_loss / len(loader)
    epoch_acc  = correct / total * 100
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    """
    Evaluate model on test set.
    Returns Top-1 accuracy (%) and macro-averaged F1-score.
    """
    model.eval()
    all_preds  = []
    all_labels = []

    for inputs, labels in loader:
        inputs = inputs.to(device)
        outputs   = model(inputs)
        predicted = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(predicted)
        all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    top1_acc  = (all_preds == all_labels).mean() * 100
    macro_f1  = f1_score(all_labels, all_preds,
                         average="macro", zero_division=0)
    return round(top1_acc, 4), round(macro_f1, 6)


# ─────────────────────────────────────────────────────────────────────────────
#  CSV LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def init_csv(path: str):
    """Create CSV with headers if it doesn't exist yet."""
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            writer.writeheader()
        print(f"[CSV] Created new results file: {path}")
    else:
        print(f"[CSV] Appending to existing results file: {path}")


def write_result(path: str, row: dict):
    """Append one result row to the CSV. Safe — appends, never overwrites."""
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        writer.writerow(row)


def load_completed_runs(path: str) -> set:
    """
    Read CSV and return set of already-completed (dataset, freeze_pct, seed)
    tuples. Used by --resume to skip finished runs.
    """
    completed = set()
    if not os.path.exists(path):
        return completed
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            completed.add((row["dataset"], int(row["freeze_pct"]), int(row["seed"])))
    return completed


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def run_single_experiment(dataset_name, freeze_pct, seed, device,
                          run_id, total_runs):
    """
    Execute one complete training run:
    fresh model → freeze → train 15 epochs → evaluate → return results.
    """
    num_classes = CONFIG["num_classes"][dataset_name]

    print(f"\n{'='*65}")
    print(f"  RUN {run_id}/{total_runs}")
    print(f"  Dataset: {dataset_name} | Freeze: {freeze_pct}% | Seed: {seed}")
    print(f"{'='*65}")

    # 1. Set seeds
    set_all_seeds(seed)

    # 2. Fresh model every time
    model = load_fresh_model(num_classes)

    # 3. Apply freeze configuration
    trainable_params, total_params = apply_freeze_config(model, freeze_pct)
    model = model.to(device)

    # 4. Differential learning rates
    #    Head (randomly initialised) → lr=1e-3
    #    Backbone (pretrained)       → lr=1e-4
    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    head_params     = [p for p in model.classifier.parameters()]
    optimizer = optim.Adam([
        {"params": backbone_params, "lr": CONFIG["lr_backbone"]},
        {"params": head_params,     "lr": CONFIG["lr_head"]},
    ])
    criterion = nn.CrossEntropyLoss()

    # 5. Get data loaders
    print(f"\n  Loading {dataset_name} dataset...")
    train_loader, test_loader = get_loaders(dataset_name)
    print(f"  Train batches: {len(train_loader)} | Test batches: {len(test_loader)}")

    # 6. Train for CONFIG["epochs"] epochs
    print(f"\n  Training for {CONFIG['epochs']} epochs...")
    train_start = time.time()

    for epoch in range(1, CONFIG["epochs"] + 1):
        ep_loss, ep_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, freeze_pct
        )
        print(f"  [Epoch {epoch:2d}/{CONFIG['epochs']}]  "
              f"Loss: {ep_loss:.4f}  Train Acc: {ep_acc:.2f}%")

    train_time_min = (time.time() - train_start) / 60

    # 7. Evaluate on test set
    print(f"\n  Evaluating on test set...")
    top1_acc, macro_f1 = evaluate(model, test_loader, device, num_classes)
    print(f"  ✓ Top-1 Accuracy: {top1_acc:.2f}%  |  Macro F1: {macro_f1:.4f}")
    print(f"  ✓ Training time:  {train_time_min:.1f} min")

    # 8. Save checkpoint
    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
    ckpt_path = os.path.join(
        CONFIG["checkpoint_dir"],
        f"{dataset_name}_freeze{freeze_pct}_seed{seed}.pt"
    )
    torch.save(model.state_dict(), ckpt_path)
    print(f"  ✓ Checkpoint saved: {ckpt_path}")

    # 9. Return result dict
    return {
        "dataset"          : dataset_name,
        "freeze_pct"       : freeze_pct,
        "seed"             : seed,
        "run_id"           : run_id,
        "top1_accuracy"    : top1_acc,
        "macro_f1"         : macro_f1,
        "train_time_min"   : round(train_time_min, 2),
        "epochs_trained"   : CONFIG["epochs"],
        "trainable_params" : trainable_params,
        "total_params"     : total_params,
        "timestamp"        : time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def main():
    parser = argparse.ArgumentParser(description="MobileNetV3-Small Freeze Depth Study")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Run only one dataset: CIFAR10 | Food101 | PlantVillage")
    parser.add_argument("--resume", action="store_true",
                        help="Skip already-completed runs (reads existing CSV)")
    args = parser.parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*65}")
    print(f"  MobileNetV3-Small Freeze Depth Study")
    print(f"  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"{'='*65}\n")

    # Determine which datasets to run
    datasets_to_run = [args.dataset] if args.dataset else CONFIG["datasets"]

    # Build full experiment grid
    experiments = [
        (ds, fp, seed)
        for ds   in datasets_to_run
        for fp   in CONFIG["freeze_pcts"]
        for seed in CONFIG["seeds"]
    ]
    total_runs = len(experiments)
    print(f"  Total experiments planned: {total_runs}")

    # Initialise CSV
    init_csv(CONFIG["results_csv"])

    # Load completed runs if resuming
    completed = load_completed_runs(CONFIG["results_csv"]) if args.resume else set()
    if completed:
        print(f"  Resuming — {len(completed)} runs already completed, skipping.")

    # Run all experiments
    experiment_start = time.time()
    run_id = 0

    for dataset_name, freeze_pct, seed in experiments:
        run_id += 1

        # Skip if already done (--resume mode)
        if (dataset_name, freeze_pct, seed) in completed:
            print(f"\n  [SKIP] Run {run_id}/{total_runs}: "
                  f"{dataset_name} | Freeze {freeze_pct}% | Seed {seed} — already done.")
            continue

        try:
            result = run_single_experiment(
                dataset_name, freeze_pct, seed, device, run_id, total_runs
            )
            write_result(CONFIG["results_csv"], result)
            print(f"\n  [CSV] Result saved for run {run_id}/{total_runs}")

        except Exception as e:
            print(f"\n  [ERROR] Run {run_id} failed: {e}")
            print(f"  Skipping and continuing to next run...\n")

        finally:
            # FORCE GPU GARBAGE COLLECTION after every run.
            # PyTorch's CUDA allocator does not automatically release
            # fragmented memory when the model variable is overwritten.
            # Without this, VRAM fragments accumulate and overflow by
            # run 5-6 on a 6 GB GPU, causing a fatal OOM crash.
            import gc
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                print(f"  [VRAM] Cache cleared. "
                      f"Allocated: {torch.cuda.memory_allocated()/1e6:.0f} MB | "
                      f"Reserved: {torch.cuda.memory_reserved()/1e6:.0f} MB")

    # Final summary
    total_time = (time.time() - experiment_start) / 60
    print(f"\n{'='*65}")
    print(f"  ALL EXPERIMENTS COMPLETE")
    print(f"  Total wall-clock time: {total_time:.1f} min")
    print(f"  Results saved to: {CONFIG['results_csv']}")
    print(f"  Run analyze.py to generate tables and plots.")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
