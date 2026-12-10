"""Phase 4 Downstream Low-Light Object Detection on ExDark (695 val images).

Runs pretrained YOLOv8n (COCO) on raw vs enhanced ExDark images and computes
exact mAP@0.5 and mAP@0.5:0.95 across all 12 ExDark classes mapped to COCO.
"""

import csv
import gc
import json
import os
import sys

os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from scripts.eval_official_sota import load_retinexformer
from scripts.evaluate_unified import load_model_from_spec

# ExDark category_id (1..12) -> COCO class index (0..79)
EXDARK_TO_COCO = {
    1: 1,   # Bicycle -> bicycle
    2: 8,   # Boat -> boat
    3: 39,  # Bottle -> bottle
    4: 5,   # Bus -> bus
    5: 2,   # Car -> car
    6: 15,  # Cat -> cat
    7: 56,  # Chair -> chair
    8: 41,  # Cup -> cup
    9: 16,  # Dog -> dog
    10: 3,  # Motorbike -> motorcycle
    11: 0,  # People -> person
    12: 60, # Table -> dining table
}
COCO_TO_EXDARK = {v: k for k, v in EXDARK_TO_COCO.items()}


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-8)


def compute_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def eval_map(gt_by_img_cls: dict, preds_by_cls: dict, iou_thr: float = 0.5) -> float:
    aps = []
    for cls_id in range(1, 13):
        gts = gt_by_img_cls.get(cls_id, {})
        n_gt = sum(len(v) for v in gts.values())
        if n_gt == 0:
            continue
        preds = sorted(preds_by_cls.get(cls_id, []), key=lambda x: x[1], reverse=True)
        if not preds:
            aps.append(0.0)
            continue
        matched = {img_id: np.zeros(len(boxes), dtype=bool) for img_id, boxes in gts.items()}
        tp = np.zeros(len(preds), dtype=np.float32)
        fp = np.zeros(len(preds), dtype=np.float32)
        for idx, (img_id, _conf, pbox) in enumerate(preds):
            gt_boxes = gts.get(img_id)
            if gt_boxes is None or len(gt_boxes) == 0:
                fp[idx] = 1.0
                continue
            ious = box_iou_matrix(pbox[None, :], gt_boxes)[0]
            best_i = int(np.argmax(ious))
            if ious[best_i] >= iou_thr and not matched[img_id][best_i]:
                tp[idx] = 1.0
                matched[img_id][best_i] = True
            else:
                fp[idx] = 1.0
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        rec = tp_cum / n_gt
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)
        aps.append(compute_ap(rec, prec))
    return float(np.mean(aps)) if aps else 0.0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ann_path = os.path.join(ROOT, "data/ExDark/annotations/exdark_val.json")
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    img_dims = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
    gt_by_img_cls = {c: {} for c in range(1, 13)}
    for ann in coco["annotations"]:
        c = ann["category_id"]
        if c not in gt_by_img_cls:
            continue
        x, y, w, h = ann["bbox"]
        iw, ih = img_dims[ann["image_id"]]
        if max(x, y, w, h) <= 1.5:
            x, y, w, h = x * iw, y * ih, w * iw, h * ih
        box = np.array([x, y, x + w, y + h], dtype=np.float32)
        gt_by_img_cls[c].setdefault(ann["image_id"], []).append(box)
    for c in gt_by_img_cls:
        for img_id in gt_by_img_cls[c]:
            gt_by_img_cls[c][img_id] = np.stack(gt_by_img_cls[c][img_id], axis=0)

    yolo = YOLO("yolov8n.pt")
    specs = [
        ("Raw_Input", "RAW", "none", False),
        ("Clean_B_130ep", "B", "experiments/clean_B_130ep/checkpoints/best_model.pth", False),
        ("Clean_D_130ep", "D", "experiments/clean_D_130ep/checkpoints/best_model.pth", False),
        ("L_MIR_120ep_EMA", "L_MIR", "experiments/p3_lmir_s2_256/checkpoints/best_ema_model.pth", True),
        ("Retinexformer_LOLv1", "RF", "LOL_v1.pth", False),
    ]

    summary = []
    for label, cfg, ckpt, use_ema in specs:
        print(f"\n=== ExDark YOLOv8n Eval: {label} ===", flush=True)
        if cfg == "RAW":
            model = None
        elif cfg == "RF":
            model = load_retinexformer(ckpt, device)
        else:
            model = load_model_from_spec(cfg, ckpt, device, use_ema=use_ema)

        preds_by_cls = {c: [] for c in range(1, 13)}
        for idx_img, info in enumerate(coco["images"]):
            img_path = os.path.join(ROOT, "data/ExDark", info["file_name"])
            with Image.open(img_path) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            if model is None:
                enh_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
                _, _, h0, w0 = x.shape
                ph = (8 - h0 % 8) % 8
                pw = (8 - w0 % 8) % 8
                x_in = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        pred = model(x_in)[:, :, :h0, :w0].clamp(0.0, 1.0)
                enh_u8 = pred.mul(255.0).clamp(0.0, 255.0).byte().squeeze(0).permute(1, 2, 0).cpu().numpy()
                del x, x_in, pred

            det = yolo.predict(enh_u8, verbose=False, conf=0.05, device=0 if device.type == "cuda" else "cpu")[0]
            if det.boxes is not None and len(det.boxes) > 0:
                xyxy = det.boxes.xyxy.cpu().numpy()
                confs = det.boxes.conf.cpu().numpy()
                clss = det.boxes.cls.cpu().numpy().astype(int)
                for box, conf, cc in zip(xyxy, confs, clss):
                    if cc in COCO_TO_EXDARK:
                        preds_by_cls[COCO_TO_EXDARK[cc]].append((info["id"], float(conf), box))
            if (idx_img + 1) % 100 == 0:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        map50 = eval_map(gt_by_img_cls, preds_by_cls, iou_thr=0.50)
        map50_95 = float(np.mean([eval_map(gt_by_img_cls, preds_by_cls, iou_thr=t) for t in np.arange(0.50, 0.96, 0.05)]))
        print(f"  mAP@0.5 = {map50*100:.2f}% | mAP@0.5:0.95 = {map50_95*100:.2f}%", flush=True)
        summary.append({"model": label, "mAP50": round(map50 * 100, 2), "mAP50_95": round(map50_95 * 100, 2)})

        if model is not None:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "phase4_exdark_yolo.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(ROOT, "results", "phase4_exdark_yolo.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "mAP50", "mAP50_95"])
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(ROOT, "results", "phase4_exdark_yolo.md"), "w", encoding="utf-8") as f:
        f.write("# Phase 4 Downstream Low-Light Detection (ExDark Val, 695 images, YOLOv8n)\n\n")
        f.write("| Model | mAP@0.5 (%) ↑ | mAP@0.5:0.95 (%) ↑ |\n")
        f.write("|---|---:|---:|\n")
        for r in summary:
            f.write(f"| {r['model']} | {r['mAP50']:.2f} | {r['mAP50_95']:.2f} |\n")
    print("\nSaved results/phase4_exdark_yolo.{json,csv,md}")


if __name__ == "__main__":
    main()
