#!/usr/bin/env python3
"""
Combined YOLOv5 pipeline: TRAIN + VALIDATE + DETECT (single file)

Usage examples:
- Train from scratch:
  python train_yolov5_pipeline.py --yolov5 "C:/.../yolov5" --data "C:/.../data.yaml" --images-dir "C:/.../KAU-Memes/images" --labels-dir "C:/.../KAU-Memes/labels" --outputs "C:/.../outputs" --epochs 10 --batch-size 4 --img-size 640

- Resume training:
  python train_yolov5_pipeline.py ... --resume

- Run detection-only on test images (no training):
  python train_yolov5_pipeline.py --yolov5 "C:/.../yolov5" --outputs "C:/.../outputs" --detect --source "C:/.../test_images" --weights "C:/.../outputs/checkpoints/epoch_010.pt" --img-size 640
"""

import argparse
import csv
import os
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score, f1_score
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
THICKNESS = 5
FONT_SCALE = 0.9
FONT_THICK = 2

# ---------------- UTILITIES ----------------
def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

def run_cmd(cmd, cwd=None):
    print("\n>>> Running:", cmd)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout:
        print(line, end="")
    p.wait()
    return p.returncode

def yolo_rel_to_pixels(xc, yc, w, h, W, H):
    xc *= W; yc *= H
    bw = w * W; bh = h * H
    x1 = int(max(0, xc - bw / 2))
    y1 = int(max(0, yc - bh / 2))
    x2 = int(min(W - 1, xc + bw / 2))
    y2 = int(min(H - 1, yc + bh / 2))
    return x1, y1, x2, y2

def parse_yolo_txt(path):
    """Parse YOLO detect txt (cls xc yc w h [conf])"""
    res = []
    p = Path(path)
    if not p.exists(): 
        return res
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
            conf = float(parts[5]) if len(parts) >= 6 else 0.0
            res.append({"cls": cls, "conf": conf, "box_rel": (xc, yc, w, h)})
    return res

def read_gt_boxes(path):
    boxes = []
    p = Path(path)
    if not p.exists():
        return boxes
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
            boxes.append({"cls": cls, "box_rel": (xc, yc, w, h)})
    return boxes

# ---------------- VISUALIZATION (meme-style) ----------------
def draw_styled(img_path, gt_boxes, final_pred, save_path):
    img = cv2.imread(str(img_path))
    if img is None:
        return
    H, W = img.shape[:2]

    # Draw GT boxes
    for g in gt_boxes:
        x1, y1, x2, y2 = yolo_rel_to_pixels(*g["box_rel"], W, H)
        if g["cls"] == 0:
            color = (0, 0, 255)  # red
            label = "GT: offensive"
        else:
            color = (0, 255, 0)  # green
            label = "GT: non-offensive"
        cv2.rectangle(img, (x1, y1), (x2, y2), color, THICKNESS)
        txt_pos = (x1 + 5, y1 + 25 if y1 + 25 < H else y1 + 12)
        cv2.putText(img, label, txt_pos, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, color, FONT_THICK, cv2.LINE_AA)

    # Draw final predicted box & label (inside box bottom area with black bg)
    if final_pred:
        x1, y1, x2, y2 = yolo_rel_to_pixels(*final_pred["box_rel"], W, H)
        cls = final_pred["cls"]; conf = final_pred["conf"]
        if cls == 0:
            pcolor = (0, 0, 255)
            plabel = "offensive"
        else:
            pcolor = (0, 255, 0)
            plabel = "non-offensive"
        label_full = f"{plabel} {conf:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), pcolor, THICKNESS)
        (tw, th), _ = cv2.getTextSize(label_full, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICK)
        txt_x = x1 + 5
        txt_y = y2 - 8 if y2 - 8 > th + 6 else y1 + 25
        rect_tl = (txt_x - 3, txt_y - th - 3)
        rect_br = (txt_x + tw + 3, txt_y + 3)
        cv2.rectangle(img, rect_tl, rect_br, (0, 0, 0), -1)
        cv2.putText(img, label_full, (txt_x, txt_y), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, pcolor, FONT_THICK, cv2.LINE_AA)

    ensure_dir(Path(save_path).parent)
    cv2.imwrite(str(save_path), img)

# ---------------- METRICS & CM ----------------
def compute_epoch_metrics(gt_labels_dict, pred_labels_dict):
    # lists
    img_names = sorted(gt_labels_dict.keys())
    y_true = [gt_labels_dict[n] for n in img_names]
    y_pred = [pred_labels_dict.get(n, 1) for n in img_names]  # default non-offensive
    if len(y_true) == 0:
        return dict(precision=0, recall=0, accuracy=0, f1=0, mAP=0), y_true, y_pred
    precision = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    mAP = f1  # proxy
    return dict(precision=precision, recall=recall, accuracy=accuracy, f1=f1, mAP=mAP), y_true, y_pred

def save_confusion_matrix(y_true, y_pred, out_path, labels=["offensive", "non-offensive"]):
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=[0,1], yticks=[0,1], xticklabels=labels, yticklabels=labels,
           ylabel='True', xlabel='Predicted', title='Confusion Matrix')
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    ensure_dir(Path(out_path).parent)
    fig.savefig(out_path)
    plt.close(fig)

# ---------------- MAIN PIPELINE ----------------
def main(args):
    yolov5 = Path(args.yolov5)
    python_cmd = "python"  # system python to call yolov5 scripts

    outputs = Path(args.outputs); ensure_dir(outputs)
    ensure_dir(outputs / "checkpoints")
    metrics_csv = outputs / "metrics.csv"
    if not metrics_csv.exists():
        with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "offensive_images", "non_offensive_images", "precision", "recall", "mAP", "accuracy", "f1", "timestamp"])

    # If detect-only mode
    if args.detect:
        # detect-only path: requires source and either weights or outputs/checkpoints present
        if not args.source:
            print("Error: --detect requires --source PATH_TO_IMAGES")
            return
        weights = args.weights
        if not weights:
            # pick latest checkpoint if none provided
            ckpts = sorted((outputs / "checkpoints").glob("epoch_*.pt"))
            if ckpts:
                weights = str(ckpts[-1])
                print("No --weights provided; using latest checkpoint:", weights)
            else:
                print("No weights found. Provide --weights or run training first.")
                return

        # run detect.py
        detect_name = f"test_detect_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        detect_cmd = f"{python_cmd} \"{yolov5 / 'detect.py'}\" --weights \"{weights}\" --source \"{args.source}\" --save-txt --save-conf --project \"{yolov5 / 'runs' / 'detect' / '..'}\" --name {detect_name} --exist-ok --img {args.img_size}"
        run_cmd(detect_cmd, cwd=str(yolov5))
        labels_dir = Path(yolov5 / "runs" / "detect" / detect_name / "labels")
        out_test = outputs / "test_results"; ensure_dir(out_test)

        for img_path in Path(args.source).glob("*.*"):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"): continue
            preds = parse_yolo_txt(labels_dir / f"{img_path.stem}.txt")
            final = None
            off_preds = [p for p in preds if p["cls"] == 0]
            non_preds = [p for p in preds if p["cls"] != 0]
            if off_preds:
                final = max(off_preds, key=lambda x: x["conf"])
            elif non_preds:
                final = max(non_preds, key=lambda x: x["conf"])
            draw_styled(img_path, [], final, out_test / img_path.name)
        print("Test visuals saved to:", out_test)
        return

    # TRAIN + VALIDATION loop
    current_weights = ""
    if args.resume:
        ckps = sorted((outputs / "checkpoints").glob("epoch_*.pt"))
        if ckps:
            current_weights = str(ckps[-1])
            print("Resuming from checkpoint:", current_weights)
        else:
            print("No checkpoint found; starting fresh.")

    images_root = Path(args.images_dir)   # must contain train/ and val/
    labels_root = Path(args.labels_dir)   # must contain train/ and val/
    data_yaml = Path(args.data)

    # check val folder
    if not (images_root / "val").exists():
        print("Warning: validation folder not found:", images_root / "val")

    for epoch in range(1, args.epochs + 1):
        print("\n" + "="*40)
        print(f"STARTING EPOCH {epoch}/{args.epochs}")
        print("="*40 + "\n")

        # run train.py for 1 epoch (so pipeline controls epochs)
        train_cmd = (f"{python_cmd} \"{yolov5 / 'train.py'}\" "
                     f"--img {args.img_size} --batch {args.batch_size} --epochs 1 "
                     f"--device cpu --data \"{data_yaml}\" --project \"{outputs}\" --name epoch_{epoch} --exist-ok --workers 0")
        if current_weights:
            train_cmd += f" --weights \"{current_weights}\""
        run_cmd(train_cmd, cwd=str(yolov5))

        run_dir = outputs / f"epoch_{epoch}"
        best = run_dir / "weights" / "best.pt"
        last = run_dir / "weights" / "last.pt"
        chosen = None
        if best.exists():
            chosen = best
        elif last.exists():
            chosen = last

        if chosen:
            current_weights = str(chosen)
            # copy checkpoint to outputs/checkpoints
            dest = outputs / "checkpoints" / f"epoch_{epoch:03d}.pt"
            try:
                shutil.copy(current_weights, dest)
            except Exception as e:
                print("Warning copying checkpoint:", e)
        else:
            print("Warning: no weights produced for epoch", epoch)
            current_weights = ""

        # run detect on val folder and produce visuals
        detect_name = f"epoch_{epoch}_detect"
        detect_cmd = (f"{python_cmd} \"{yolov5 / 'detect.py'}\" --weights \"{current_weights}\" "
                      f"--source \"{images_root / 'val'}\" --save-txt --save-conf --project \"{yolov5 / 'runs' / 'detect' / '..'}\" --name {detect_name} --exist-ok --img {args.img_size}")
        run_cmd(detect_cmd, cwd=str(yolov5))

        labels_pred_dir = Path(yolov5 / "runs" / "detect" / detect_name / "labels")
        visuals_out = run_dir / "visuals"; ensure_dir(visuals_out)

        gt_labels = {}
        pred_labels = {}

        # iterate validation images
        val_dir = images_root / "val"
        if val_dir.exists():
            img_paths = [p for p in val_dir.glob("*.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        else:
            img_paths = []

        for img_path in img_paths:
            stem = img_path.stem
            preds = parse_yolo_txt(labels_pred_dir / f"{stem}.txt")
            gt_boxes = read_gt_boxes(labels_root / "val" / f"{stem}.txt")

            # GT label: if any gt cls==0 then offensive (0) else non-offensive (1)
            gt_label = 1
            for g in gt_boxes:
                if g["cls"] == 0:
                    gt_label = 0
                    break
            gt_labels[img_path.name] = gt_label

            # final prediction per-image
            off_preds = [p for p in preds if p["cls"] == 0]
            non_preds = [p for p in preds if p["cls"] != 0]
            if off_preds:
                final = max(off_preds, key=lambda x: x["conf"])
                pred_label = 0
            elif non_preds:
                final = max(non_preds, key=lambda x: x["conf"])
                pred_label = 1
            else:
                final = None
                pred_label = 1
            pred_labels[img_path.name] = pred_label

            draw_styled(img_path, gt_boxes, final, visuals_out / img_path.name)

        # compute metrics and confusion matrix (no background class)
        metrics, y_true, y_pred = compute_epoch_metrics(gt_labels, pred_labels)
        offensive_count = sum(1 for v in pred_labels.values() if v == 0)
        non_off_count = sum(1 for v in pred_labels.values() if v == 1)

        # print metrics
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Offensive predicted: {offensive_count}")
        print(f"  Non-offensive predicted: {non_off_count}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  mAP:       {metrics['mAP']:.4f}")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  F1:        {metrics['f1']:.4f}\n")

        # save confusion matrix image into epoch folder
        cm_path = run_dir / "confusion_matrix.png"
        save_confusion_matrix(y_true, y_pred, cm_path)

        # append metrics to outputs/metrics.csv
        ts = datetime.now().isoformat()
        with open(metrics_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, offensive_count, non_off_count,
                             metrics["precision"], metrics["recall"],
                             metrics["mAP"], metrics["accuracy"], metrics["f1"], ts])

    print("\nTRAINING COMPLETE. All outputs in:", outputs)
    print("To run detection-only later, use --detect --source PATH --weights PATH")

# ---------------- ARGPARSE ----------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="YOLOv5 train+val+detect pipeline (CPU-friendly)")
    p.add_argument("--yolov5", required=True, help="Path to yolov5 repo folder containing train.py and detect.py")
    p.add_argument("--data", required=True, help="Path to data.yaml")
    p.add_argument("--images-dir", required=True, help="Root images folder with 'train' and 'val' subfolders")
    p.add_argument("--labels-dir", required=True, help="Root labels folder with 'train' and 'val' subfolders")
    p.add_argument("--outputs", required=True, help="Outputs folder")
    p.add_argument("--epochs", type=int, default=5, help="Total epochs to run (pipeline runs 1 epoch per internal train call)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in outputs/checkpoints")
    # detect-only mode
    p.add_argument("--detect", action="store_true", help="Run detect-only using --source (no training)")
    p.add_argument("--source", type=str, default="", help="Source folder for detect-only mode")
    p.add_argument("--weights", type=str, default="", help="Weights path to use for detect-only (optional; uses latest checkpoint if omitted)")
    args = p.parse_args()
    main(args)
