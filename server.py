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
forward_packet = "{}"

logging.getLogger("ultralytics").setLevel(logging.ERROR)

app = FastAPI()
app.state.active_ws = None
app.state.active_conn_id = None

directory = Path(__file__).resolve().parent

#xtcocotools shim for rtmpose3d
sys.path.insert(0, str(directory.joinpath("lib2").absolute()))
import xtcocotools
print("Loading RTMPose3D...")
import rtmpose3d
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
        
        #packet = json.loads()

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

    model = websocket.app.state.model
    device = websocket.app.state.device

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
        image_bytes = await websocket.receive_bytes()
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            st_time = time.perf_counter()
            results = model.predict(
                img,
                device=device,
                verbose=False,
                half=YOLO_USE_FLOAT16,
            )
            print(f"YOLO26 spend: {(time.perf_counter()-st_time):2f}")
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

            threading.Thread(target=background_cropsave, args=(img, final_box, crops_dir, frame_idx), daemon=True).start()

            frame_idx += 1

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
    try:
        shutil.rmtree(directory.joinpath("crops"))
    except:
        pass
    try:
        os.mkdir(directory.joinpath("crops"))
    except:
        pass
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
