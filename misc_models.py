from config import SENDRATEMS, YOLO_USE_FLOAT16, YOLO_WEIGHTS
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

def resolve_vino_device() -> str:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def get_openvino_model_path(pt_weights: str) -> str:
    pt_path = Path(pt_weights)
    vino_dir = pt_path.with_name(f"{pt_path.stem}_openvino_model")
    if not vino_dir.exists():
        YOLO(str(pt_path)).export(format="openvino")
    return str(vino_dir)


def load_yolo26(backend: str):
    mode = backend.strip().upper()

    if mode == "VINO":
        return YOLO(get_openvino_model_path(YOLO_WEIGHTS)), resolve_vino_device()
    if mode in ("CUDA", "ROCM"):
        return YOLO(YOLO_WEIGHTS), 0
    if mode == "CPU":
        return YOLO(YOLO_WEIGHTS), "cpu"