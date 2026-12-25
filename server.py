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

USE_FLOAT16 = True
YOLO_WEIGHTS = "yolo26n-pose.pt"
# n - nano
# s - small
# m - medium
# l - large
# x - xtra large


app = FastAPI()
app.state.active_ws = None
app.state.active_conn_id = None
directory = Path(__file__).resolve().parent
backend = "CPU"
with open(directory.joinpath("fbtHw.txt"), "r") as f:
    backend = f.read()
    print(f"server using {backend}")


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
        return f.read().replace("SENDRATEMS", "83")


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
    while True:
        image_bytes = await websocket.receive_bytes()
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

            results = model.predict(img, device=device, verbose=False, half=USE_FLOAT16)
            result = results[0]

            keypoints_xy = []
            keypoints_conf = []
            if result.keypoints is not None and len(result.keypoints) > 0:
                keypoints_xy = result.keypoints.xy.cpu().tolist()
            if result.keypoints.conf is not None:
                keypoints_conf = result.keypoints.conf.cpu().tolist()

            await websocket.send_json(
                {
                    "num_people": len(keypoints_xy),
                    "keypoints_xy": keypoints_xy,
                    "keypoints_conf": keypoints_conf,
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
