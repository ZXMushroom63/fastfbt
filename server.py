import time
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
import uvicorn
from pathlib import Path
from ultralytics import YOLO
import torch
import io
from PIL import Image
import uuid
import time
import numpy as np
from one_euro import OneEuroFilter

USE_FLOAT16 = True
YOLO_WEIGHTS = "yolo26s.pt"
# n - nano
# s - small
# m - medium
# l - large
# x - xtra large
import logging

logging.getLogger("ultralytics").setLevel(logging.ERROR)

app = FastAPI()
app.state.active_ws = None
app.state.active_conn_id = None
directory = Path(__file__).resolve().parent
backend = "CPU"
SENDRATEMS = 83.33
with open(directory.joinpath("fbtHw.txt"), "r") as f:
    backend = f.read()
    print(f"server using {backend}")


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


@app.get("/", response_class=HTMLResponse)
async def root():
    with open(directory.joinpath("index.html"), "r") as f:
        return f.read().replace("SENDRATEMS", str(SENDRATEMS))


@app.websocket("/framepipe0")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    prev_ws = websocket.app.state.active_ws
    conn_id = str(uuid.uuid4())
    websocket.app.state.active_ws = websocket
    websocket.app.state.active_conn_id = conn_id
    if prev_ws is not None and prev_ws is not websocket:
        try:
            await prev_ws.close(code=1000, reason="dropped in favour of newer client.")
        except Exception:
            pass
    model = websocket.app.state.model
    device = websocket.app.state.device
    box_filter = None
    smoothed_box = None
    dt = float(SENDRATEMS) / 1000.0
    while True:
        image_bytes = await websocket.receive_bytes()
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

            results = model.predict(
                img,
                device=device,
                verbose=False,
                half=USE_FLOAT16,
            )
            result = results[0]

            boxes_xyxy = []
            boxes_conf = []
            if result.boxes is not None and len(result.boxes) > 0:
                names = getattr(result, "names", None) or {}
                cls_tensor = result.boxes.cls
                xyxy_tensor = result.boxes.xyxy
                conf_tensor = result.boxes.conf

                for idx in range(len(result.boxes)):
                    cls_id = int(cls_tensor[idx].item())
                    label = names.get(cls_id, "")
                    if label == "person" or (not label and cls_id == 0):
                        boxes_xyxy.append(
                            [round(v, 2) for v in xyxy_tensor[idx].tolist()]
                        )
                        boxes_conf.append(round(float(conf_tensor[idx].item()), 4))

            merged_box, merged_conf = merge_person_boxes(
                boxes_xyxy,
                boxes_conf,
                min_conf=0.25,
                expand=0.15,
            )

            final_box = None
            if merged_box is not None:
                raw_arr = np.asarray(merged_box, dtype=np.float64)
                conf_weight = float(np.clip(merged_conf, 0.05, 1.0))
                dyn_min_cutoff = 0.4 + 1.2 * conf_weight

                if box_filter is None:
                    box_filter = OneEuroFilter(
                        raw_arr,
                        dx0=np.zeros_like(raw_arr),
                        min_cutoff=dyn_min_cutoff,
                        beta=0.02,
                        d_cutoff=1.0,
                    )
                    smoothed_box = raw_arr.copy()
                else:
                    box_filter.min_cutoff = dyn_min_cutoff
                    euro_out = np.asarray(box_filter(raw_arr, dt=dt), dtype=np.float64)
                    alpha = 0.25 + 0.75 * conf_weight
                    smoothed_box = (1.0 - alpha) * smoothed_box + alpha * euro_out

                final_box = [round(float(v), 2) for v in smoothed_box.tolist()]

            await websocket.send_json(
                {
                    "num_people": len(boxes_xyxy),
                    "boxes_xyxy": boxes_xyxy,
                    "boxes_conf": boxes_conf,
                    "final_box": final_box,
                    "final_conf": merged_conf,
                }
            )
        except Exception as e:
            await websocket.send_json({"error": str(e)})


if __name__ == "__main__":
    app.state.model, app.state.device = load_yolo26(backend)
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=4545,
        access_log=False,
        reload=False,
        ssl_keyfile=directory.joinpath("base_keypair").joinpath("server.key"),
        ssl_certfile=directory.joinpath("base_keypair").joinpath("server.crt"),
    )
