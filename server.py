import time
import threading
from config import SENDRATEMS, YOLO_USE_FLOAT16, YOLO_WEIGHTS
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
import uvicorn
from pathlib import Path
from ultralytics import YOLO
import os
import warnings

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")
import torch
import io
from PIL import Image
import uuid
import numpy as np
from one_euro import OneEuroFilter
import asyncio
import os
from misc_processing import background_cropsave, merge_person_boxes
from misc_models import get_openvino_model_path, load_yolo26, resolve_vino_device
import shutil
import logging
import json
import sys
import traceback

forward_packet = "{}"

logging.getLogger("ultralytics").setLevel(logging.ERROR)
logging.getLogger("rtmpose3d").setLevel(logging.WARNING)
logging.getLogger("mmengine").setLevel(logging.WARNING)
logging.getLogger("mmpose").setLevel(logging.WARNING)

app = FastAPI()
app.state.active_ws = None
app.state.active_conn_id = None

directory = Path(__file__).resolve().parent

# xtcocotools shim for rtmpose3d
sys.path.insert(0, str(directory.joinpath("lib2").absolute()))
import xtcocotools

print("Loading RTMPose3D...")
from rtmpose3d import RTMPose3DInference #todo: switch to transformer api isntead of legacy
import cv2
print("done!")

backend = "CPU"
with open(directory.joinpath("fbtHw.txt"), "r") as f:
    backend = f.read()
    print(f"server using {backend}")


@app.get("/", response_class=HTMLResponse)
async def root():
    with open(directory.joinpath("index.html"), "r") as f:
        return f.read().replace("SENDRATEMS", str(SENDRATEMS))


@app.websocket("/ipcpipe0")
async def websocket_ipc(websocket: WebSocket):
    global forward_packet
    await websocket.accept()
    while True:
        txt = None
        try:
            txt = await websocket.receive_text()
        except Exception as e:
            print(f"server receive failed: {e}")
            await asyncio.sleep(1)
            continue
        forward_packet = txt

        # packet = json.loads()


@app.websocket("/statepipe0")
async def websocket_statesync(websocket: WebSocket):
    global forward_packet
    await websocket.accept()
    while True:
        await asyncio.sleep(0.25)
        await websocket.send_text(forward_packet)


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

    #model = websocket.app.state.model
    #device = websocket.app.state.device
    rtm_model = websocket.app.state.rtm_model

    crops_dir = Path(directory).joinpath("crops")
    try:
        shutil.rmtree(crops_dir)
    except:
        pass
    try:
        os.mkdir(crops_dir)
    except:
        pass

    box_filter = None
    smoothed_box = None
    dt = float(SENDRATEMS) / 1000.0
    frame_idx = 0

    while True:
        ft = time.perf_counter()
        image_bytes = np.asarray(bytearray(await websocket.receive_bytes()), dtype="uint8")
        img = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        dec_timespend = time.perf_counter() - ft
        results = rtm_model(img, single_person=True, bbox_thr=0.5)
        bboxes = results.get("bboxes")
        kpts_2d = results.get("keypoints_2d")
        scores = results.get("scores")
        frame_idx += 1
        render_timespend = time.perf_counter() - ft

        packet = {
            "bboxes": bboxes.tolist(),
            "kpts_2d": kpts_2d.tolist(),
            "scores": scores.tolist(),
            "render_timespend": render_timespend - dec_timespend,
            "dec_timespend": dec_timespend,
        }
        packet["total_timespend"] = time.perf_counter() - ft
        packet["serialize_timespend"] = packet["total_timespend"] - render_timespend
        await websocket.send_json(packet)
        #except Exception as e:
        #    await websocket.send_json({"error": str(e), "type": type(e).__name__, "traceback": traceback.format_exc()})


if __name__ == "__main__":
    try:
        shutil.rmtree(directory.joinpath("crops"))
    except:
        pass
    try:
        os.mkdir(directory.joinpath("crops"))
    except:
        pass
    #app.state.model, app.state.device = load_yolo26(backend)
    app.state.rtm_model = RTMPose3DInference(model_size="l", device="cuda:0")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=4545,
        access_log=False,
        reload=False,
        ssl_keyfile=directory.joinpath("base_keypair").joinpath("server.key"),
        ssl_certfile=directory.joinpath("base_keypair").joinpath("server.crt"),
    )
