import time
import threading
from config import (
    SENDRATEMS,
    YOLO_USE_FLOAT16,
    YOLO_WEIGHTS,
    RES_SCALE,
    ENABLE_PRETRAINED_SKELETON,
    PRETRAINED_SKELETON_PATH,
    RTMW3D_MODEL_VARIANT,
    RTMW3D_DEVICE,
    CAM_DFOV,
    CAM_ZOFFSET
)
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from pathlib import Path
from ultralytics import YOLO
import os
import warnings

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")
import torch
import io
from PIL import Image
import uuid
import numpy as np
from one_euro import OneEuroFilter, lerp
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
from rtmpose3d import (
    RTMPose3DInference,
)  # todo: switch to transformer api isntead of legacy
import cv2

print("done!")

import jax
import jax.numpy as jnp
import optimistix as optx

backend = "CPU"
with open(directory.joinpath("fbtHw.txt"), "r") as f:
    backend = f.read()
    print(f"server using {backend}")


@app.get("/", response_class=HTMLResponse)
async def root():
    with open(directory.joinpath("webgui").joinpath("index.html"), "r") as f:
        return (
            f.read()
            .replace("SENDRATEMS", str(SENDRATEMS))
            .replace("RES_SCALE", str(RES_SCALE))
        )


app.mount("/static", StaticFiles(directory="webgui"), name="webgui")

@app.websocket("/ipcpipe0")
async def websocket_ipc(websocket: WebSocket):
    log = app.state.log
    global forward_packet
    await websocket.accept()
    while True:
        txt = None
        try:
            txt = await websocket.receive_text()
        except Exception as e:
            log(f"server receive failed: {e}")
            await asyncio.sleep(1)
            continue
        forward_packet = txt
        try:
            while len(app.state.cli2blend) > 0:
                await websocket.send_text(app.state.cli2blend[0])
                app.state.cli2blend.pop(0)
        except Exception as e:
            log("ipcLL"+str(e))

@app.websocket("/statepipe0")
async def websocket_statesync(websocket: WebSocket):
    global forward_packet
    await websocket.accept()
    while True:
        await asyncio.sleep(0.31)
        try:
            msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.02)
            app.state.cli2blend.append(msg)
        except TimeoutError:
            pass
        except Exception as e:
            log("stateLL"+str(e))
            pass
        await websocket.send_text(forward_packet)


from misc_postprocessing import build_bone_arrays, solve_3d_pose_jit, extract_bone_quaternions, compute_unit, get_dfov_intrinsics

@app.websocket("/framepipe0")
async def websocket_endpoint(websocket: WebSocket):
    log = app.state.log
    log("aaaaaaaaaaaaaaa")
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

    # model = websocket.app.state.model
    # device = websocket.app.state.device
    rtm_model = websocket.app.state.rtm_model
    bone_dicts = websocket.app.state.skeleton

    start_idx, end_idx, bone_lengths, bone_weights = build_bone_arrays(
        bone_dicts
    )  # format data for JAX solver as a bunch of n-dim arrays

    box_filter = None
    smoothed_box = None
    kpt_2d_filter = None
    p_prev1 = None
    p_prev2 = None
    prev_quats = None
    rest_dirs = None
    dt = float(SENDRATEMS) / 1000.0
    frame_idx = 0
    unit = -1.0
    zscale = np.asarray([1.0, 1.0, 1.3], dtype=np.float32)

    while True:
        ft = time.perf_counter()
        image_bytes = np.asarray(
            bytearray(await websocket.receive_bytes()), dtype="uint8"
        )
        img = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        dec_timespend = time.perf_counter() - ft

        img_height, img_width = img.shape[:2]
        fx, fy, cx, cy = get_dfov_intrinsics(img_width, img_height, CAM_DFOV)

        results = rtm_model(img, single_person=True, bbox_thr=0.5)
        bboxes = results.get("bboxes")
        
        if len(bboxes) != 1:
            packet = {
                "bboxes": [],
                "kpts_2d": [],
                "kpts_3d_raw": [],
                "kpts_3d_solved": [],
                "scores": [],
                "render_timespend": 0,
                "dec_timespend": 0,
                "serialize_timespend": 0,
                "total_timespend": 0
            }
            await websocket.send_json(packet)
            continue
        
        kpts_2d = np.asarray(results.get("keypoints_2d"), dtype=np.float32)[0]
        kpts_3d = np.asarray(results.get("keypoints_3d"), dtype=np.float32)[0]
        scores = np.asarray(results.get("scores"), dtype=np.float32)[0]
        raw_unit = compute_unit(kpts_3d, scores, min_score=0.35)
        if unit == -1.0:
            unit = raw_unit
        unit = lerp(unit, raw_unit, 0.2) #todo: deltatime
        kpts_2d_filtered = None
        if kpt_2d_filter is None:
            kpt_2d_filter = OneEuroFilter(
                kpts_2d, min_cutoff=1.2, beta=0.02, d_cutoff=1.0
            )
            kpts_2d_filtered = kpts_2d.copy()
        else:
            kpts_2d_filtered = kpt_2d_filter(kpts_2d, dt=dt).astype(np.float32)

        init_vecs = None
        if p_prev1 is None:
            p_prev1 = kpts_3d.copy()
            p_prev2 = kpts_3d.copy()
            if len(start_idx) > 0:
                init_vecs = (
                    p_prev1[np.asarray(end_idx)] - p_prev1[np.asarray(start_idx)]
                )
                norms = np.linalg.norm(init_vecs, axis=-1, keepdims=True) + 1e-8
                rest_dirs = init_vecs / norms  # normalise direction vecs

        p_init = None
        if len(start_idx) > 0:
            p_init = p_prev1 + 0.7 * (p_prev1 - p_prev2)
            args = (
                jnp.asarray(kpts_3d),
                jnp.asarray(kpts_2d_filtered),
                jnp.asarray(scores),
                jnp.asarray(p_prev1),
                jnp.asarray(p_prev2),
                start_idx,
                end_idx,
                bone_lengths,
                bone_weights,
                unit,
                fx,
                fy,
                cx,
                cy,
                CAM_ZOFFSET,
                6.0, #w_data
                3.0, #w_bone
                0.125, #w_2d
                0.25, #w_vel
                0.7,
            )
            p_solved_jnp, result, nsteps = solve_3d_pose_jit(jnp.asarray(p_init), args)
            p_solved = np.asarray(p_solved_jnp)
            log(f"Result code: {result}; in {nsteps} steps")
            quats = extract_bone_quaternions(
                p_solved,
                start_idx,
                end_idx,
                rest_dirs,
                prev_quats=prev_quats,
                smooth_t=0.4,
            )
            p_prev2 = p_prev1
            p_prev1 = p_solved
            prev_quats = quats
        else:
            p_solved = kpts_3d
            quats = np.zeros((0, 4), dtype=np.float32)

        frame_idx += 1
        render_timespend = time.perf_counter() - ft

        packet = {
            "bboxes": [bboxes.tolist()],
            "kpts_2d": [kpts_2d_filtered.tolist()],
            "kpts_3d_raw": [kpts_3d.tolist()],
            "kpts_3d_solved": [p_solved.tolist()],
            "scores": [scores.tolist()],
            "render_timespend": render_timespend - dec_timespend,
            "dec_timespend": dec_timespend,
        }
        packet["total_timespend"] = time.perf_counter() - ft
        packet["serialize_timespend"] = packet["total_timespend"] - render_timespend
        await websocket.send_json(packet)
        # except Exception as e:
        #    await websocket.send_json({"error": str(e), "type": type(e).__name__, "traceback": traceback.format_exc()})


if __name__ == "__main__":
    # app.state.model, app.state.device = load_yolo26(backend)
    app.state._logf = open("serverlogs.log", "w")
    def _log(txt):
        app.state._logf.write(txt + "\n")
        app.state._logf.flush()
    app.state.log = _log
    app.state.cli2blend = []
    log = app.state.log
    app.state.rtm_model = RTMPose3DInference(model_size=RTMW3D_MODEL_VARIANT, device=RTMW3D_DEVICE)
    if ENABLE_PRETRAINED_SKELETON:
        try:
            log(f"[SK] Loading skeleton...")
            app.state.skeleton = json.load(open(PRETRAINED_SKELETON_PATH, "r"))
            log(f"[SK] Loaded skeleton!")
        except:
            app.state.skeleton = []
            log(f"[SK] Failed to load skeleton!")
    else:
        app.state.skeleton = []
        log(f"[SK] Not using skeleton")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=4545,
        access_log=False,
        reload=False,
        ssl_keyfile=directory.joinpath("base_keypair").joinpath("server.key"),
        ssl_certfile=directory.joinpath("base_keypair").joinpath("server.crt"),
    )
