from config import SENDRATEMS, USE_FLOAT16, YOLO_WEIGHTS
from pathlib import Path
from ultralytics import YOLO
import torch
import io
from PIL import Image
import uuid
import numpy as np
from one_euro import OneEuroFilter
import asyncio
import os

def crop_square_for_pymafx(
    img: Image.Image,
    box_xyxy: list[float] | tuple[float, float, float, float] | None,
    target_size: int | None = 224,
    pad_scale: float = 1.0,
    fill_color: tuple[int, int, int] = (0, 0, 0),
) -> tuple[Image.Image | None, Image.Image | None]:
    if box_xyxy is None:
        return None, None

    w_img, h_img = img.size
    if w_img <= 0 or h_img <= 0:
        return None, None

    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    side = max(box_w, box_h) * float(pad_scale)
    half = 0.5 * side

    sx1 = cx - half
    sy1 = cy - half
    sx2 = cx + half
    sy2 = cy + half

    ix1 = max(0, int(round(sx1)))
    iy1 = max(0, int(round(sy1)))
    ix2 = min(w_img, int(round(sx2)))
    iy2 = min(h_img, int(round(sy2)))

    side_int = max(1, int(round(side)))
    raw_square = Image.new("RGB", (side_int, side_int), fill_color)

    if ix2 > ix1 and iy2 > iy1:
        visible_crop = img.crop((ix1, iy1, ix2, iy2))
        paste_x = max(0, ix1 - int(round(sx1)))
        paste_y = max(0, iy1 - int(round(sy1)))
        raw_square.paste(visible_crop, (paste_x, paste_y))

    resized = None
    if target_size is not None and target_size > 0:
        resized = raw_square.resize(
            (int(target_size), int(target_size)),
            Image.Resampling.BICUBIC,
        )

    return raw_square, resized

def _save_raw_crop_sync(crop_img: Image.Image, out_path: Path) -> None:
    crop_img.save(out_path, format="PNG", compress_level=0)

def merge_person_boxes(
    boxes_xyxy: list[list[float]],
    boxes_conf: list[float],
    min_conf: float = 0.05,
    expand: float = 0.15,
):
    filtered = [
        (box, conf) for box, conf in zip(boxes_xyxy, boxes_conf) if conf >= min_conf
    ]
    if not filtered and boxes_xyxy and boxes_conf:
        best_idx = max(range(len(boxes_conf)), key=lambda i: boxes_conf[i])
        filtered = [(boxes_xyxy[best_idx], boxes_conf[best_idx])]
    if not filtered:
        return None, 0.0

    x1 = min(b[0] for b, _ in filtered)
    y1 = min(b[1] for b, _ in filtered)
    x2 = max(b[2] for b, _ in filtered)
    y2 = max(b[3] for b, _ in filtered)

    if expand > 0.0:
        w = x2 - x1
        h = y2 - y1
        dx = w * expand
        dy = h * expand
        x1 -= dx
        y1 -= dy
        x2 += dx
        y2 += dy

    # confidence weighting
    total_conf = sum(c for _, c in filtered)
    weighted_conf = (
        sum(c * c for _, c in filtered) / total_conf if total_conf > 0 else 0.0
    )

    return [
        round(float(x1), 2),
        round(float(y1), 2),
        round(float(x2), 2),
        round(float(y2), 2),
    ], round(float(weighted_conf), 4)


def background_cropsave(img, final_box, crops_dir, frame_idx):
    raw_square, _resized_crop = crop_square_for_pymafx(
        img,
        final_box,
        target_size=224,
        pad_scale=1.0,
    )
    if raw_square is not None:
        crop_file = crops_dir / f"croppedhuman_{frame_idx:06d}.png"
        _save_raw_crop_sync(raw_square, crop_file)