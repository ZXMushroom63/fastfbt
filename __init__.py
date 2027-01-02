# fastfbt
# Contributor(s): zxmushroom63 (https://github.com/zxmushroom63)
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTIBILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.

bl_info = {
    "name": "fastfbt",
    "description": "monocular pose tracking when you are bad at frame-by-frame",
    "author": "zxmushroom63",
    "version": (1, 0),
    "blender": (5, 4, 0),
    "location": "Properties > Object > fastfbt",
    "warning": "alpha build",
    "support": "COMMUNITY",
    "category": "Animation",
}

import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.append(str(root.absolute()))

import os
import queue
import subprocess
import threading
import bpy
from bpy.types import Operator, Panel
import lib.websockets.asyncio.client as websockets
import lib.websockets as websockets_base
import time
import asyncio
import ssl
import json
import tarfile
import traceback
import shutil
import re
from pull_blender_data import get_state_base, handle_cli_packet

fbt_thread: subprocess.Popen | None = None
_install_queue: queue.Queue[tuple[str, str]] = queue.Queue()
_install_worker: threading.Thread | None = None
_install_proc: subprocess.Popen | None = None
dead = False

ENUM_BACKENDS = [
    ("CUDA", "1. NVidia + CUDA", "", 0),
    #  ("CPU", "0. CPU", "", 1),
    #  ("ROCM", "2. AMD + ROCm", "", 2),
    #  ("VINO", "3. Intel GPU/XPU + OpenVINO", "", 3),
]

BASE_PACKAGES = [
    "fastapi",
    "uvicorn",
    "websockets",
    "numpy",
    "ultralytics",
    "pillow",
    "opencv-python",
    "json_tricks",
    "scipy",
    "chumpy",
    "matplotlib",
    "munkres",
    "mmengine>=0.7.0",
    "mmdet>=3.0.0",
]

BACKEND_PIP_ARGS = {
    "CUDA": [
        "--index-url",
        "https://download.pytorch.org/whl/cu130",
        "torch==2.13.0",
        "torchvision",
        "numpy",
        "tqdm",
        "--extra-index-url",
        "https://miropsota.github.io/torch_packages_builder/",
        "--extra-index-url",
        "https://pypi.org/simple",
        "mmcv==2.2.0+a8073c7pt2.13.0cu130",
        "jax[cuda13]",
        "optimistix",
    ],
}


def get_venv_dir(backend: str | None = None) -> Path:
    selected = backend or bpy.context.scene.FbtEnumHardwareBackend
    return (
        Path(bpy.utils.user_resource("DATAFILES"))
        / "fastfbt"
        / f"venv_{selected.lower()}"
    )


def get_venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def ensure_venv(venv_dir: Path) -> Path:
    venv_python = get_venv_python(venv_dir)
    if not venv_python.exists():
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    return venv_python


def build_venv_env(venv_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    scripts_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    env["VIRTUAL_ENV"] = str(venv_dir)
    env.pop("PYTHONHOME", None)
    current_path = env.get("PATH", "")
    env["PATH"] = (
        f"{scripts_dir}{os.pathsep}{current_path}" if current_path else str(scripts_dir)
    )
    return env


def _drain_queue_now():
    while not _install_queue.empty():
        try:
            _install_queue.get_nowait()
        except queue.Empty:
            break


def format_pip_progress(line, label):
    parts = line.strip().split()
    if len(parts) != 4 or parts[0] != "Progress" or parts[2] != "of":
        return line
    downloaded = int(parts[1])
    total = int(parts[3])
    dl_mib = downloaded / 1024 / 1024
    if total <= 0:
        return f"0.0% ({dl_mib:.1f} MiB) [{label}]"
    pct = (downloaded / total) * 100.0
    return f"{pct:.1f}% ({dl_mib:.1f} MiB) [{label}]"


def _run_pip_step(cmd: list[str], env: dict[str, str], step_label: str) -> int:
    global _install_proc
    _install_queue.put(("log", f"[{step_label}] Running: {' '.join(cmd)}"))

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    _install_proc = proc

    if proc.stdout is not None:
        for line in proc.stdout:
            cleaned = format_pip_progress(line.rstrip(), step_label)
            if cleaned:
                print(f"[fastfbt pip] {cleaned}")
                _install_queue.put(("log", cleaned))

    rc = proc.wait()
    _install_proc = None
    return rc


def _run_install_worker(install_type: str, pip_args: list[str], venv_dir: Path):
    global _install_proc
    try:
        _install_queue.put(("log", f"Preparing venv at {venv_dir}..."))
        venv_python = str(ensure_venv(venv_dir))

        env = build_venv_env(venv_dir)
        env["PYTHONUNBUFFERED"] = "1"

        backend_cmd = [
            venv_python,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--progress-bar",
            "raw",
            "--no-build-isolation",
            *pip_args,
        ]
        rc = _run_pip_step(backend_cmd, env, f"{install_type}")
        if rc != 0:
            _install_queue.put(
                (
                    "error",
                    f"backend install failed for {install_type} (exit code {rc}).",
                )
            )
            return

        base_cmd = [
            venv_python,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--no-build-isolation",
            "--progress-bar",
            "raw",
            "--index-url",
            "https://pypi.org/simple",
            *BASE_PACKAGES,
        ]
        rc = _run_pip_step(base_cmd, env, "BASE_PACKAGES")
        if rc != 0:
            _install_queue.put(
                (
                    "error",
                    f"base packages install failed for {install_type} (exit code {rc}).",
                )
            )
            return

        _install_queue.put(("info", f"Installing mmpose w/out deps..."))
        subprocess.run(
            [
                venv_python,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
                "mmpose>=1.0.0",
            ]
        )

        _install_queue.put(("info", f"Installing rtmpose3d w/out deps..."))
        subprocess.run(
            [
                venv_python,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
                "rtmpose3d @ git+https://github.com/b-arac/rtmpose3d.git",
            ]
        )

        _install_queue.put(("info", f"Downgrading setuptools..."))
        subprocess.run(
            [
                venv_python,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--force-reinstall",
                "setuptools<82",
            ]
        )
        _install_queue.put(("info", f"Finished installing patched packages."))
        _install_queue.put(("done", f"install succeeded for  {install_type} backend"))
    except Exception as exc:
        _install_proc = None
        print(f"install error ({install_type}): {exc}")
        _install_queue.put(("error", f"install error: {exc}"))


def start_server():
    global fbt_thread

    if fbt_thread is not None and fbt_thread.poll() is None:
        return "server is alive @ https://127.0.0.1:4545"

    venv_dir = get_venv_dir()
    server_script = Path(root).joinpath("server.py").resolve()

    try:
        venv_python = ensure_venv(venv_dir)
        fbt_thread = subprocess.Popen(
            [str(venv_python), str(server_script)],
            cwd=str(root),
            env=build_venv_env(venv_dir),
            bufsize=-1,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            shell=False,
        )
    except Exception as e:
        print(e)
        return str(e)
    return "server will at some point start @ https://127.0.0.1:4545"


def kill_server():
    global fbt_thread
    if fbt_thread is not None:
        fbt_thread.terminate()
        try:
            sys.stdout.flush()
            fbt_thread.wait(timeout=1)
        except subprocess.TimeoutExpired:
            fbt_thread.kill()
        fbt_thread = None
        return "Killed server."
    return "Server is not active"


def _redraw_panels(context):
    for area in context.window.screen.areas:
        if area.type == "PROPERTIES":
            area.tag_redraw()


class FbtOpInstallDeps(Operator):
    bl_idname = "fbt.fetchdeps"
    bl_label = "Install Button"

    _timer = None
    _tail_lines: list[str] = []

    def invoke(self, context, event):
        kill_server()
        global _install_worker

        if context.scene.FbtIsInstalling:
            self.report({"WARNING"}, "Installation is already running.")
            return {"CANCELLED"}

        install_type = context.scene.FbtEnumHardwareBackend
        with open(root.joinpath("fbtHw.txt"), "w") as f:
            f.write(install_type.upper())
        pip_args = BACKEND_PIP_ARGS.get(install_type)
        if not pip_args:
            self.report({"ERROR"}, f"unknown hardware backend: {install_type}")
            return {"CANCELLED"}

        _drain_queue_now()
        self._tail_lines = []
        context.scene.FbtIsInstalling = True
        context.scene.FbtInstallStatus = f"Installing {install_type}..."
        context.scene.FbtInstallLog = ""

        venv_dir = get_venv_dir(install_type)
        _install_worker = threading.Thread(
            target=_run_install_worker,
            args=(install_type, pip_args, venv_dir),
            daemon=True,
        )
        _install_worker.start()

        wm = context.window_manager
        self._timer = wm.event_timer_add(0.15, window=context.window)
        wm.modal_handler_add(self)
        _redraw_panels(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        updated = False
        while not _install_queue.empty():
            kind, payload = _install_queue.get_nowait()
            updated = True
            if kind == "log":
                self._tail_lines.append(payload)
                self._tail_lines = self._tail_lines[-6:]
                context.scene.FbtInstallStatus = payload[:100]
                context.scene.FbtInstallLog = "\n".join(self._tail_lines)
            elif kind == "done":
                context.scene.FbtInstallStatus = payload
                self.report({"INFO"}, payload)
                self._finish(context)
                return {"FINISHED"}
            elif kind == "error":
                context.scene.FbtInstallStatus = payload
                self.report({"ERROR"}, payload)
                self._finish(context)
                return {"FINISHED"}

        if updated:
            _redraw_panels(context)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        global _install_proc
        if _install_proc is not None and _install_proc.poll() is None:
            _install_proc.terminate()
        context.scene.FbtInstallStatus = "Install cancelled."
        self._finish(context)

    def _finish(self, context):
        context.scene.FbtIsInstalling = False
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        _redraw_panels(context)


class FbtBeginSession(bpy.types.Operator):
    bl_idname = "fbt.begin"
    bl_label = "Start FBT"

    def execute(self, context):
        self.report({"INFO"}, "not implemented")
        return {"FINISHED"}


def draw_fbt_button(self, context):
    layout = self.layout
    row = layout.row(align=True)
    row.operator("fbt.begin", text="", icon="KEYTYPE_EXTREME_VEC")


class FbtOpStartSvc(Operator):
    bl_idname = "fbt.startsvc"
    bl_label = "Start Service"

    def execute(self, context):
        self.report({"INFO"}, start_server())
        return {"FINISHED"}


class FbtOpStopSvc(Operator):
    bl_idname = "fbt.stopsvc"
    bl_label = "Stop Service"

    def execute(self, context):
        self.report({"INFO"}, kill_server())
        return {"FINISHED"}


class FbtRunnerPanel(Panel):
    bl_label = "fastfbt"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"

    def draw(self, context):
        scene = context.scene
        row = self.layout.row()
        box = row.box()
        box.prop_menu_enum(
            scene,
            "FbtEnumHardwareBackend",
            text="Hardware Backend",
            icon="NODE_COMPOSITING",
        )

        install_row = box.row()
        install_row.enabled = not scene.FbtIsInstalling
        install_row.operator("fbt.fetchdeps")

        if scene.FbtIsInstalling or scene.FbtInstallStatus:
            status_box = box.box()
            status_box.label(text=scene.FbtInstallStatus, icon="INFO")
            if scene.FbtInstallLog:
                for line in scene.FbtInstallLog.splitlines():
                    status_box.label(text=line)

        row = self.layout.row()
        row.operator("fbt.startsvc")
        row.operator("fbt.stopsvc")


_loop = None
_task = None


# i hate python so much. how do you make a language worse than javascript
async def comms_loop():
    global dead
    nossl = ssl.create_default_context()
    nossl.check_hostname = False
    nossl.verify_mode = ssl.CERT_NONE
    while not dead:
        await asyncio.sleep(4)
        try:
            async with websockets.connect(
                "wss://127.0.0.1:4545/ipcpipe0", ssl=nossl
            ) as wsocket:
                while not dead:
                    try:
                        msg = await asyncio.wait_for(wsocket.recv(), timeout=0.33)
                        handle_cli_packet(msg)
                    except TimeoutError:
                        pass
                    except Exception as e:
                        traceback.print_exc(e)
                        break
                    await wsocket.send(json.dumps(get_state_base()))
        except ConnectionRefusedError:
            pass
        except Exception as e:
            print(f"{type(e).__name__} CLIENT ERROR: {e}")
            print(traceback.format_exc())
            pass


def _step_asyncio():
    global _loop, _task
    if dead or _loop is None:
        return None
    _loop.call_soon(_loop.stop)
    _loop.run_forever()
    if _task is not None and _task.done():
        return None
    return 0.05


def start_main_thread_comms():
    global _loop, _task
    if _loop is None or _loop.is_closed():
        _loop = asyncio.new_event_loop()
    asyncio.set_event_loop(_loop)
    if _task is None or _task.done():
        _task = _loop.create_task(comms_loop())
    if not bpy.app.timers.is_registered(_step_asyncio):
        bpy.app.timers.register(_step_asyncio, persistent=True)


def stop_main_thread_comms():
    global _loop, _task
    if bpy.app.timers.is_registered(_step_asyncio):
        bpy.app.timers.unregister(_step_asyncio)
    if _task is not None and not _task.done():
        _task.cancel()
        if _loop is not None and not _loop.is_closed():
            _loop.call_soon(_loop.stop)
            _loop.run_forever()
    if _loop is not None and not _loop.is_closed():
        _loop.close()
    _loop = None
    _task = None


def register():
    bpy.utils.register_class(FbtRunnerPanel)
    bpy.utils.register_class(FbtOpStartSvc)
    bpy.utils.register_class(FbtOpStopSvc)
    bpy.utils.register_class(FbtOpInstallDeps)
    bpy.utils.register_class(FbtBeginSession)
    bpy.types.Scene.FbtEnumHardwareBackend = bpy.props.EnumProperty(items=ENUM_BACKENDS)
    bpy.types.Scene.FbtIsInstalling = bpy.props.BoolProperty(default=False)
    bpy.types.Scene.FbtInstallStatus = bpy.props.StringProperty(default="")
    bpy.types.Scene.FbtInstallLog = bpy.props.StringProperty(default="")
    bpy.types.DOPESHEET_HT_header.prepend(draw_fbt_button)
    bpy.types.Armature.fbt_mapping = bpy.props.StringProperty(
        name="FBT Bone Mapping",
        description="json string of bone mapping data, used to define how bones react to body motion",
        default="",
    )
    start_main_thread_comms()


def unregister():
    global dead
    bpy.types.DOPESHEET_HT_header.remove(draw_fbt_button)
    bpy.utils.unregister_class(FbtBeginSession)
    bpy.utils.unregister_class(FbtRunnerPanel)
    bpy.utils.unregister_class(FbtOpStartSvc)
    bpy.utils.unregister_class(FbtOpStopSvc)
    bpy.utils.unregister_class(FbtOpInstallDeps)
    del bpy.types.Scene.FbtEnumHardwareBackend
    del bpy.types.Scene.FbtIsInstalling
    del bpy.types.Scene.FbtInstallStatus
    del bpy.types.Scene.FbtInstallLog
    del bpy.types.Armature.fbt_mapping

    kill_server()
    dead = True
    stop_main_thread_comms()


if __name__ == "__main__":
    register()
