import time
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
import uvicorn
from pathlib import Path
from ultralytics import YOLO
import torch

app = FastAPI()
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


def load_yolo26(backend: str, weights: str = "yolo26n-pose.pt"):
    mode = backend.strip().upper()

    if mode == "VINO":
        return YOLO(get_openvino_model_path(weights)), resolve_vino_device()
    if mode in ("CUDA", "ROCM"):
        return YOLO(weights), 0
    if mode == "CPU":
        return YOLO(weights), "cpu"


@app.get("/", response_class=HTMLResponse)
async def root():
    with open(directory.joinpath("index.html"), "r") as f:
        return f.read().replace("SENDRATEMS", "83")


@app.websocket("/framepipe0")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    while True:
        image_bytes = await websocket.receive_bytes()


if __name__ == "__main__":
    app.state.model, app.state.device = load_yolo26(backend, weights="yolo26l-pose.pt")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=4545,
        access_log=False,
        reload=False,
        ssl_keyfile=directory.joinpath("base_keypair").joinpath("server.key"),
        ssl_certfile=directory.joinpath("base_keypair").joinpath("server.crt"),
    )
