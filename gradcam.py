"""
gradcam.py — Grad-CAM Qualitative Analysis for Chapter 5
=========================================================
Loads saved .pt checkpoints from train.py, runs Grad-CAM on selected
correctly and incorrectly classified test images, and saves side-by-side
heatmap comparison figures for use in Chapter 5 (Discussion).

Primary contrast: C0 (0% frozen, full fine-tuning) vs C4 (100% frozen,
feature extraction only) — the two extremes of the freeze-depth spectrum.
Secondary: best-performing vs worst-performing config per dataset.

Target layer: model.features[-1]  (as specified in Chapter 3 methodology)
Library:      pytorch-grad-cam (pip install grad-cam)

Author : Yash Jain, Ramanujan College, University of Delhi
Study  : Effect of Layer Freeze Depth on Fine-tuning Accuracy of
         MobileNetV3-Small Across Domains with Varying ImageNet Similarity

Usage:
    python gradcam.py                          # all datasets, C0 vs C4
    python gradcam.py --dataset CIFAR10        # one dataset only
    python gradcam.py --configs 0 50 100       # specific freeze configs
    python gradcam.py --n_samples 8            # images per class category
"""

import os
import csv
import random
import argparse
import numpy as np
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

# Grad-CAM imports
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION — must match train.py exactly
# ─────────────────────────────────────────────────────────────────────────────
CONFIG = {
    "data_root"       : "./data",
    "checkpoint_dir"  : "./checkpoints",
    "results_csv"     : "./results.csv",
    "gradcam_dir"     : "./gradcam_figures",   # output folder

    "datasets"        : ["CIFAR10", "Food101", "PlantVillage"],
    "freeze_pcts"     : [0, 25, 50, 75, 100],
    "seeds"           : [42, 123, 456],

    "num_classes"     : {
        "CIFAR10"      : 10,
        "Food101"      : 10,
        "PlantVillage" : 38,
    },

    "food101_classes" : [
        "pizza", "sushi", "steak", "ice_cream", "waffles",
        "dumplings", "bibimbap", "baklava", "churros", "gyoza"
    ],

    "img_mean"        : [0.485, 0.456, 0.406],
    "img_std"         : [0.229, 0.224, 0.225],
    "img_size"        : 224,

    # Number of images to visualise per (correct/incorrect) category per config
    "n_correct"       : 4,
    "n_incorrect"     : 4,

    # Use the best seed (lowest variance) for Grad-CAM — seed 42 by default
    "gradcam_seed"    : 42,
}

# Human-readable class names for CIFAR-10
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ─────────────────────────────────────────────────────────────────────────────
#  RESULTS CSV — find best/worst config per dataset
# ─────────────────────────────────────────────────────────────────────────────
def load_best_worst_configs(results_csv: str) -> dict:
    """
    Read results.csv and determine, for each dataset:
      - best_config:  freeze_pct with highest mean accuracy across seeds
      - worst_config: freeze_pct with lowest mean accuracy across seeds

    Returns dict: {dataset: {"best": freeze_pct, "worst": freeze_pct, "table": ...}}
    """
    import pandas as pd

    if not os.path.exists(results_csv):
        print(f"[WARN] {results_csv} not found — defaulting to C0 vs C4 comparison.")
        return {ds: {"best": 0, "worst": 100} for ds in CONFIG["datasets"]}

    df = pd.read_csv(results_csv)
    df["freeze_pct"]    = df["freeze_pct"].astype(int)
    df["top1_accuracy"] = df["top1_accuracy"].astype(float)

    agg = df.groupby(["dataset", "freeze_pct"])["top1_accuracy"].mean().reset_index()

    result = {}
    for ds in CONFIG["datasets"]:
        sub = agg[agg["dataset"] == ds]
        if sub.empty:
            result[ds] = {"best": 0, "worst": 100}
            continue
        best_row  = sub.loc[sub["top1_accuracy"].idxmax()]
        worst_row = sub.loc[sub["top1_accuracy"].idxmin()]
        result[ds] = {
            "best"  : int(best_row["freeze_pct"]),
            "worst" : int(worst_row["freeze_pct"]),
        }
        print(f"  [{ds}] Best config: C{CONFIG['freeze_pcts'].index(result[ds]['best'])} "
              f"({result[ds]['best']}% frozen, acc={best_row['top1_accuracy']:.2f}%)  |  "
              f"Worst config: C{CONFIG['freeze_pcts'].index(result[ds]['worst'])} "
              f"({result[ds]['worst']}% frozen, acc={worst_row['top1_accuracy']:.2f}%)")
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL
# ─────────────────────────────────────────────────────────────────────────────
def load_checkpoint(dataset_name: str, freeze_pct: int, seed: int,
                    device: torch.device) -> nn.Module:
    """Load a saved checkpoint from train.py."""
    num_classes = CONFIG["num_classes"][dataset_name]
    ckpt_path = os.path.join(
        CONFIG["checkpoint_dir"],
        f"{dataset_name}_freeze{freeze_pct}_seed{seed}.pt"
    )

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"\nCheckpoint not found: {ckpt_path}\n"
            f"Make sure train.py has completed all runs before running gradcam.py.\n"
            f"The checkpoint for {dataset_name}, freeze={freeze_pct}%, seed={seed} "
            f"must exist in {CONFIG['checkpoint_dir']}/"
        )

    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model = model.to(device)
    model.eval()
    print(f"    [Checkpoint] Loaded: {ckpt_path}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
#  DATASETS — test loaders only (no augmentation)
# ─────────────────────────────────────────────────────────────────────────────
def get_test_transform():
    return transforms.Compose([
        transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(CONFIG["img_mean"], CONFIG["img_std"]),
    ])


def get_test_loader_and_classes(dataset_name: str, seed: int):
    """
    Returns (test_loader, class_names, raw_test_dataset_without_normalisation).
    The raw dataset is used to retrieve the original PIL images for overlay.
    """
    root = CONFIG["data_root"]

    if dataset_name == "CIFAR10":
        # Normalised test set
        test_ds = torchvision.datasets.CIFAR10(
            root=os.path.join(root, "cifar10"),
            train=False, download=True, transform=get_test_transform()
        )
        # Raw PIL version (for overlay)
        raw_ds = torchvision.datasets.CIFAR10(
            root=os.path.join(root, "cifar10"),
            train=False, download=True,
            transform=transforms.Compose([
                transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
                transforms.ToTensor(),   # [0,1] float, no normalisation
            ])
        )
        class_names = CIFAR10_CLASSES
        loader = DataLoader(test_ds, batch_size=64, shuffle=False,
                            num_workers=2, pin_memory=True)
        return loader, class_names, raw_ds

    elif dataset_name == "Food101":
        root_sub = os.path.join(root, "food101", "subset")
        if not os.path.exists(root_sub):
            raise FileNotFoundError(
                f"Food-101 subset not found at {root_sub}. "
                f"Run train.py first — it builds the subset folder on first run."
            )
        full_ds = torchvision.datasets.ImageFolder(root=root_sub,
                      transform=get_test_transform())
        raw_full = torchvision.datasets.ImageFolder(root=root_sub,
                      transform=transforms.Compose([
                          transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
                          transforms.ToTensor(),
                      ]))
        labels  = [lbl for _, lbl in full_ds.samples]
        indices = list(range(len(full_ds)))
        random.seed(seed); np.random.seed(seed)
        _, test_idx = train_test_split(indices, test_size=0.2, stratify=labels,
                                       random_state=None)
        test_ds  = Subset(full_ds,  test_idx)
        raw_test = Subset(raw_full, test_idx)
        class_names = full_ds.classes
        loader = DataLoader(test_ds, batch_size=64, shuffle=False,
                            num_workers=2, pin_memory=True)
        return loader, class_names, raw_test

    elif dataset_name == "PlantVillage":
        pv_root = os.path.join(root, "plantvillage")
        if not os.path.exists(pv_root):
            raise FileNotFoundError(f"PlantVillage not found at {pv_root}.")
        full_ds = torchvision.datasets.ImageFolder(root=pv_root,
                      transform=get_test_transform())
        raw_full = torchvision.datasets.ImageFolder(root=pv_root,
                      transform=transforms.Compose([
                          transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
                          transforms.ToTensor(),
                      ]))
        labels  = [lbl for _, lbl in full_ds.samples]
        indices = list(range(len(full_ds)))
        random.seed(seed); np.random.seed(seed)
        _, test_idx = train_test_split(indices, test_size=0.2, stratify=labels,
                                       random_state=None)
        test_ds  = Subset(full_ds,  test_idx)
        raw_test = Subset(raw_full, test_idx)
        class_names = full_ds.classes
        loader = DataLoader(test_ds, batch_size=64, shuffle=False,
                            num_workers=2, pin_memory=True)
        return loader, class_names, raw_test

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# ─────────────────────────────────────────────────────────────────────────────
#  CLASSIFICATION — find correct and incorrect predictions
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def get_predictions(model, loader, device):
    """
    Run full test set through model.
    Returns arrays: all_preds, all_labels, all_indices
    """
    model.eval()
    all_preds, all_labels, all_indices = [], [], []
    offset = 0
    for inputs, labels in loader:
        inputs = inputs.to(device)
        outputs   = model(inputs)
        predicted = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(predicted)
        all_labels.extend(labels.numpy())
        all_indices.extend(range(offset, offset + len(labels)))
        offset += len(labels)
    return (np.array(all_preds),
            np.array(all_labels),
            np.array(all_indices))


def sample_images(preds, labels, indices, n_correct, n_incorrect, seed=42):
    """
    Return indices of n_correct correctly classified and n_incorrect
    incorrectly classified images, sampled uniformly.
    """
    rng = np.random.default_rng(seed)
    correct_mask   = (preds == labels)
    incorrect_mask = (preds != labels)

    correct_idx   = indices[correct_mask]
    incorrect_idx = indices[incorrect_mask]

    n_c = min(n_correct,   len(correct_idx))
    n_i = min(n_incorrect, len(incorrect_idx))

    chosen_correct   = rng.choice(correct_idx,   n_c, replace=False)
    chosen_incorrect = rng.choice(incorrect_idx, n_i, replace=False) \
                       if n_i > 0 else np.array([], dtype=int)

    return chosen_correct, chosen_incorrect


# ─────────────────────────────────────────────────────────────────────────────
#  GRAD-CAM
# ─────────────────────────────────────────────────────────────────────────────
def run_gradcam_on_image(model, tensor_input, target_class, device):
    """
    Run Grad-CAM on a single image tensor (1, C, H, W).
    Target layer: model.features[-1]  (as specified in Chapter 3).
    Returns cam_image: numpy array (H, W, 3) with heatmap overlay, [0,1].
    """
    target_layers = [model.features[-1]]

    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(target_class)]

    # Input must be on CPU for pytorch-grad-cam
    input_cpu = tensor_input.cpu()
    grayscale_cam = cam(input_tensor=input_cpu, targets=targets)
    grayscale_cam = grayscale_cam[0]   # shape: (H, W)

    # Convert raw (unnormalised) image to [0,1] numpy for overlay
    # tensor_input here is the RAW image (no normalisation), shape (C, H, W)
    rgb = tensor_input.squeeze(0).permute(1, 2, 0).cpu().numpy()
    rgb = np.clip(rgb, 0, 1).astype(np.float32)

    cam_image = show_cam_on_image(rgb, grayscale_cam, use_rgb=True)
    return cam_image, grayscale_cam


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE GENERATION
# ─────────────────────────────────────────────────────────────────────────────
def make_comparison_figure(
    dataset_name, config_a_pct, config_b_pct,
    model_a, model_b,
    raw_dataset, chosen_indices,
    preds_a, preds_b, labels_arr,
    class_names, device,
    title_suffix, out_path
):
    """
    Generate a side-by-side Grad-CAM comparison figure.

    Layout per image row:
      [Original] | [Config A overlay] | [Config B overlay]

    Rows are split: first half = correctly classified by BOTH,
                    second half = incorrectly classified by at least one.
    """
    n = len(chosen_indices)
    if n == 0:
        print(f"    [SKIP] No samples to visualise for {out_path}")
        return

    fig_height = max(4, n * 2.8)
    fig, axes = plt.subplots(n, 3, figsize=(13, fig_height))
    if n == 1:
        axes = axes[np.newaxis, :]   # ensure 2D indexing

    label_a = f"C{CONFIG['freeze_pcts'].index(config_a_pct)} ({config_a_pct}% frozen)"
    label_b = f"C{CONFIG['freeze_pcts'].index(config_b_pct)} ({config_b_pct}% frozen)"

    fig.suptitle(
        f"Grad-CAM Spatial Attention Comparison — {dataset_name}\n"
        f"{label_a}  vs  {label_b}  ({title_suffix})",
        fontsize=12, fontweight="bold", y=1.01
    )

    col_titles = ["Original Image", f"Grad-CAM\n{label_a}", f"Grad-CAM\n{label_b}"]
    for col_idx, ct in enumerate(col_titles):
        axes[0, col_idx].set_title(ct, fontsize=10, fontweight="bold", pad=8)

    for row_idx, img_idx in enumerate(chosen_indices):
        true_label = labels_arr[img_idx]
        pred_a     = preds_a[img_idx]
        pred_b     = preds_b[img_idx]

        # Raw image tensor (no normalisation) for overlay
        raw_img_tensor, _ = raw_dataset[img_idx]   # shape (C, H, W), [0,1]
        raw_np = raw_img_tensor.permute(1, 2, 0).numpy().astype(np.float32)
        raw_np = np.clip(raw_np, 0, 1)

        # Normalised tensor for model input
        # Build from raw by applying normalisation
        mean = torch.tensor(CONFIG["img_mean"]).view(3, 1, 1)
        std  = torch.tensor(CONFIG["img_std"]).view(3, 1, 1)
        norm_tensor = (raw_img_tensor - mean) / std
        input_batch = norm_tensor.unsqueeze(0).to(device)

        # Grad-CAM for both models
        cam_a, _ = run_gradcam_on_image(model_a, input_batch.cpu(),
                                        int(pred_a), device)
        cam_b, _ = run_gradcam_on_image(model_b, input_batch.cpu(),
                                        int(pred_b), device)

        # Row border colour: green = both correct, red = at least one wrong
        both_correct = (pred_a == true_label) and (pred_b == true_label)
        border_color = "#70AD47" if both_correct else "#C00000"

        # Original image
        ax_orig = axes[row_idx, 0]
        ax_orig.imshow(raw_np)
        ax_orig.set_xlabel(
            f"True: {class_names[true_label]}",
            fontsize=8, color="#1F3864"
        )
        ax_orig.set_xticks([]); ax_orig.set_yticks([])
        for spine in ax_orig.spines.values():
            spine.set_edgecolor(border_color); spine.set_linewidth(2.5)

        # Grad-CAM A
        ax_a = axes[row_idx, 1]
        ax_a.imshow(cam_a)
        correct_str_a = "✓ Correct" if pred_a == true_label else f"✗ Pred: {class_names[pred_a]}"
        ax_a.set_xlabel(correct_str_a, fontsize=8,
                        color="#70AD47" if pred_a == true_label else "#C00000")
        ax_a.set_xticks([]); ax_a.set_yticks([])
        for spine in ax_a.spines.values():
            spine.set_edgecolor("#2E75B6"); spine.set_linewidth(1.5)

        # Grad-CAM B
        ax_b = axes[row_idx, 2]
        ax_b.imshow(cam_b)
        correct_str_b = "✓ Correct" if pred_b == true_label else f"✗ Pred: {class_names[pred_b]}"
        ax_b.set_xlabel(correct_str_b, fontsize=8,
                        color="#70AD47" if pred_b == true_label else "#C00000")
        ax_b.set_xticks([]); ax_b.set_yticks([])
        for spine in ax_b.spines.values():
            spine.set_edgecolor("#ED7D31"); spine.set_linewidth(1.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    [Saved] {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def process_dataset(dataset_name: str, configs_to_compare: list,
                    best_worst: dict, device: torch.device, out_dir: str):
    """
    Full Grad-CAM pipeline for one dataset:
    1. Load test data
    2. For each config pair, load models, get predictions, sample images
    3. Generate comparison figures
    """
    seed = CONFIG["gradcam_seed"]
    print(f"\n{'='*65}")
    print(f"  Processing: {dataset_name}")
    print(f"{'='*65}")

    # ── Load test data ───────────────────────────────────────────────────────
    print(f"\n  Loading test data...")
    test_loader, class_names, raw_dataset = get_test_loader_and_classes(
        dataset_name, seed
    )
    print(f"  Test samples: {len(raw_dataset)} | Classes: {len(class_names)}")

    ds_dir = os.path.join(out_dir, dataset_name)
    os.makedirs(ds_dir, exist_ok=True)

    # ── C0 vs C4 comparison (primary — always generated) ─────────────────────
    print(f"\n  --- Primary comparison: C0 (0%) vs C4 (100%) ---")
    _generate_pair_figures(
        dataset_name, 0, 100,
        test_loader, raw_dataset, class_names,
        seed, device, ds_dir,
        tag="C0_vs_C4_primary"
    )

    # ── Best vs Worst comparison (secondary — if different from C0/C4) ───────
    bw = best_worst.get(dataset_name, {"best": 0, "worst": 100})
    best_pct  = bw["best"]
    worst_pct = bw["worst"]

    if (best_pct, worst_pct) != (0, 100) and (best_pct, worst_pct) != (100, 0):
        print(f"\n  --- Secondary comparison: Best C{CONFIG['freeze_pcts'].index(best_pct)}"
              f" ({best_pct}%) vs Worst C{CONFIG['freeze_pcts'].index(worst_pct)}"
              f" ({worst_pct}%) ---")
        _generate_pair_figures(
            dataset_name, best_pct, worst_pct,
            test_loader, raw_dataset, class_names,
            seed, device, ds_dir,
            tag=f"best_C{CONFIG['freeze_pcts'].index(best_pct)}_vs_worst_C{CONFIG['freeze_pcts'].index(worst_pct)}"
        )
    else:
        print(f"  [INFO] Best/worst coincides with C0/C4 — skipping duplicate pair.")

    # ── Any additional explicitly requested pairs ─────────────────────────────
    for pct in configs_to_compare:
        if pct not in [0, 100, best_pct, worst_pct]:
            print(f"\n  --- Additional: C0 (0%) vs C{CONFIG['freeze_pcts'].index(pct)} ({pct}%) ---")
            _generate_pair_figures(
                dataset_name, 0, pct,
                test_loader, raw_dataset, class_names,
                seed, device, ds_dir,
                tag=f"C0_vs_C{CONFIG['freeze_pcts'].index(pct)}"
            )


def _generate_pair_figures(dataset_name, pct_a, pct_b,
                            test_loader, raw_dataset, class_names,
                            seed, device, ds_dir, tag):
    """Load two models, get predictions, sample images, generate figures."""

    # Load models
    print(f"    Loading model A: freeze={pct_a}%, seed={seed}")
    model_a = load_checkpoint(dataset_name, pct_a, seed, device)

    print(f"    Loading model B: freeze={pct_b}%, seed={seed}")
    model_b = load_checkpoint(dataset_name, pct_b, seed, device)

    # Get predictions from both models
    print(f"    Running inference on test set...")
    preds_a, labels_arr, indices = get_predictions(model_a, test_loader, device)
    preds_b, _,          _       = get_predictions(model_b, test_loader, device)

    # ── Figure 1: Correctly classified by BOTH ───────────────────────────────
    # Images where both models agree AND are correct — shows quality of attention
    both_correct_mask = (preds_a == labels_arr) & (preds_b == labels_arr)
    both_correct_idx  = indices[both_correct_mask]

    rng = np.random.default_rng(seed)
    n_c = min(CONFIG["n_correct"], len(both_correct_idx))
    chosen_correct = rng.choice(both_correct_idx, n_c, replace=False) \
                     if n_c > 0 else np.array([], dtype=int)

    if len(chosen_correct) > 0:
        out_path = os.path.join(ds_dir, f"{tag}_correctly_classified.png")
        print(f"    Generating figure: {len(chosen_correct)} correctly classified images...")
        make_comparison_figure(
            dataset_name, pct_a, pct_b,
            model_a, model_b,
            raw_dataset, chosen_correct,
            preds_a, preds_b, labels_arr,
            class_names, device,
            title_suffix="Correctly Classified by Both",
            out_path=out_path
        )

    # ── Figure 2: Incorrectly classified by at least one ────────────────────
    # Images where one or both models are wrong — most diagnostic for Chapter 5
    at_least_one_wrong = (preds_a != labels_arr) | (preds_b != labels_arr)
    wrong_idx = indices[at_least_one_wrong]

    n_i = min(CONFIG["n_incorrect"], len(wrong_idx))
    chosen_wrong = rng.choice(wrong_idx, n_i, replace=False) \
                   if n_i > 0 else np.array([], dtype=int)

    if len(chosen_wrong) > 0:
        out_path = os.path.join(ds_dir, f"{tag}_incorrectly_classified.png")
        print(f"    Generating figure: {len(chosen_wrong)} incorrect/divergent images...")
        make_comparison_figure(
            dataset_name, pct_a, pct_b,
            model_a, model_b,
            raw_dataset, chosen_wrong,
            preds_a, preds_b, labels_arr,
            class_names, device,
            title_suffix="Incorrectly Classified (at least one model)",
            out_path=out_path
        )

    # ── VRAM cleanup ─────────────────────────────────────────────────────────
    del model_a, model_b
    import gc; gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Grad-CAM qualitative analysis for Chapter 5"
    )
    parser.add_argument("--dataset",  type=str, default=None,
                        help="Run one dataset only: CIFAR10 | Food101 | PlantVillage")
    parser.add_argument("--configs",  type=int, nargs="+", default=[0, 100],
                        help="Additional freeze percentages to compare against C0 (default: 0 100)")
    parser.add_argument("--n_samples", type=int, default=None,
                        help="Override n_correct and n_incorrect sample count")
    parser.add_argument("--seed",     type=int, default=CONFIG["gradcam_seed"],
                        help=f"Seed for checkpoint to load (default: {CONFIG['gradcam_seed']})")
    parser.add_argument("--out_dir",  type=str, default=CONFIG["gradcam_dir"],
                        help="Output directory for Grad-CAM figures")
    args = parser.parse_args()

    if args.n_samples:
        CONFIG["n_correct"]   = args.n_samples
        CONFIG["n_incorrect"] = args.n_samples
    CONFIG["gradcam_seed"] = args.seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*65}")
    print(f"  Grad-CAM Analysis — MobileNetV3-Small Freeze Depth Study")
    print(f"  Device : {device}")
    if device.type == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  Output : {args.out_dir}/")
    print(f"{'='*65}\n")

    os.makedirs(args.out_dir, exist_ok=True)

    # Determine best/worst configs from results.csv
    print("[Step 1] Reading results.csv to identify best/worst configs per dataset...")
    best_worst = load_best_worst_configs(CONFIG["results_csv"])

    # Datasets to process
    datasets = [args.dataset] if args.dataset else CONFIG["datasets"]

    for ds in datasets:
        try:
            process_dataset(
                dataset_name=ds,
                configs_to_compare=args.configs,
                best_worst=best_worst,
                device=device,
                out_dir=args.out_dir,
            )
        except FileNotFoundError as e:
            print(f"\n  [ERROR] {e}\n  Skipping {ds}.\n")
        except Exception as e:
            import traceback
            print(f"\n  [ERROR] Unexpected error for {ds}: {e}")
            traceback.print_exc()
            print(f"  Skipping {ds} and continuing.\n")

    print(f"\n{'='*65}")
    print(f"  GRAD-CAM ANALYSIS COMPLETE")
    print(f"  Figures saved to: {args.out_dir}/")
    print(f"\n  Files generated:")
    for root, _, files in os.walk(args.out_dir):
        for f in sorted(files):
            rel = os.path.relpath(os.path.join(root, f), args.out_dir)
            print(f"    {rel}")
    print(f"\n  These figures are ready for insertion into Chapter 5 (Discussion).")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
