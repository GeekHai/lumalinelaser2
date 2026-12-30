"""Windows integration test. Launch a private simulator; never control an existing endpoint."""
import base64
import ctypes
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import tempfile
from pathlib import Path
from ctypes import wintypes


def rpc(method, params=None, error=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    body = json.dumps(dict(id=42, jsonrpc="2.0", method=method, params=params))
    conn.request("POST", "/jsonrpc", body, {"Content-Type": "application/json", "Authorization": "Bearer " + token})
    response = conn.getresponse()
    assert response.status == 200, response.status
    obj = json.loads(response.read())
    conn.close()
    assert obj["id"] == 42
    if error:
        assert obj["error"]["code"] == error, obj
    else:
        return obj["result"]


def window(pid):
    user = ctypes.windll.user32
    windows = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, param):
        owner = wintypes.DWORD()
        user.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user.IsWindowVisible(hwnd):
            windows.append(hwnd)
        return True

    user.EnumWindows(visit, 0)
    return windows[0] if windows else None


def verify_camera_source():
    p = rpc("sensor.preview")
    f = p["frame"]
    source = "unconfigured" if mode in ("missing", "invalid") else "daheng"
    assert p["status"]["cameraSource"] == source
    failed = mode in ("empty", "mismatch", "disconnect", "missing", "invalid", "unknown-sn", "no-sdk")
    result = subprocess.run([customer, "127.0.0.1", str(port)], env=env, capture_output=True, timeout=8)
    print(result.stdout.decode("utf-8"))
    assert f"rpc=online source={source}".encode() in result.stdout
    assert result.returncode == (2 if failed else 0)
    if failed:
        assert p["status"]["fault"] and not p["status"]["acquiring"]
        if mode == "no-sdk":
            assert "GxIAPI.dll" in p["status"]["fault"]
            verify_portable_modules()
        assert not f["left"] and not f["right"]
        assert b"state=fault" in result.stdout and b"frame=" not in result.stdout
        rpc("camera.enable", [True], -32603)
        rpc("calibration.capture", None, -32603)
        assert not rpc("calibration.status")["busy"]
    else:
        assert p["status"]["acquiring"] and not p["status"]["fault"]
        assert b"state=acquiring" in result.stdout and b"frame=" in result.stdout
        assert f["mono"] == (mode == "mono")
        if mode == "packed":
            assert (f["width"], f["height"]) == (1280, 1024)
        assert base64.b64decode(f["left"])[0] == (200 if mode == "reverse" else 40)
        assert f["right"] == "" if f["mono"] else base64.b64decode(f["right"])[0] == (40 if mode == "reverse" else 200)
        rpc("camera.enable", [False])
        rpc("camera.configure", [2500, 4, 15])
        rpc("camera.enable", [True])
        rpc("camera.configure", [4000, 3, 90])
        assert rpc("sensor.status")["camera"]["fps"] == 90
        scaled = rpc("sensor.previewScaled", [160])["frame"]
        scaled_height = 128 if mode == "packed" else 120
        assert scaled["width"] == 160 and scaled["height"] == scaled_height
        assert len(base64.b64decode(scaled["left"])) == 160 * scaled_height
        assert bool(scaled["right"]) == (mode != "mono")
        if mode == "mono":
            options = dict(mode="stereo", pattern="chessboard", columns=9, rows=6,
                           requiredSamples=3, spacingMm=20.)
            rpc("calibration.configure", [options])
            for _ in range(100):
                if not rpc("calibration.status")["busy"]:
                    break
                time.sleep(.02)
            rpc("calibration.capture")
            for _ in range(100):
                calibration = rpc("calibration.status")
                if not calibration["busy"]:
                    break
                time.sleep(.02)
            assert calibration["error"] and calibration["samples"] == 0
    if os.getenv("LUMA_SCREENSHOT"):
        time.sleep(.35)
        from PyQt5.QtWidgets import QApplication
        qt = QApplication([])
        assert qt.primaryScreen().grabWindow(window(app.pid)).save(os.environ["LUMA_SCREENSHOT"])


def verify_portable_modules():
    # A system-wide VC runtime can hide missing DLLs in the release package.
    output = subprocess.check_output([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        f"[Console]::OutputEncoding=[Text.Encoding]::UTF8; (Get-Process -Id {app.pid}).Modules.FileName"
    ], encoding="utf-8", timeout=10)
    modules = {Path(line).name.lower(): Path(line) for line in output.splitlines()}
    assert "gxiapi.dll" not in modules
    for name in ("qt5widgets.dll", "qwindows.dll", "msvcp140.dll", "msvcp140_1.dll",
                 "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll"):
        assert modules[name].is_relative_to(dst), modules[name]
    assert any(name.startswith("opencv_world") and path.is_relative_to(dst)
               for name, path in modules.items())
    print("PASS: Qt, OpenCV and VC runtimes loaded from portable package")


def verify_rs485_motor():
    s = rpc("sensor.status")
    ms = s["motorState"]
    assert ms["source"] == "rs485" and not ms["connected"] and not ms["running"] and ms["stage"] == "idle", ms
    assert s["acquiring"] and not s["fault"], s
    ports = rpc("motor.ports")
    assert any(p["portName"] == "COM_TEST" and p["ch340"] for p in ports), ports
    # Simulator motor.configure must be rejected in rs485 mode
    rpc("motor.configure", [8, 0.25], -32602)
    # Invalid RS485 parameters must return -32602
    bad_cfg = dict(portName="COM_TEST", baudRate=115200, deviceAddress=33,
                   speedDegPerSec=90.0, startAngleDeg=0.0, endAngleDeg=90.0, testAngleDeg=45.0)
    rpc("motor.configureRs485", [bad_cfg], -32602)
    rpc("motor.moveTo", [400.0], -32602)
    # Valid configuration, connect, and persistence to motor.ini
    cfg = dict(portName="COM_TEST", baudRate=115200, deviceAddress=1,
               speedDegPerSec=360.0, startAngleDeg=10.0, endAngleDeg=46.0, testAngleDeg=25.0)
    rpc("motor.configureRs485", [cfg])
    assert (dst / "config" / "motor.ini").exists()
    rpc("motor.connect")
    ms = rpc("motor.status")
    assert ms["connected"] and not ms["running"] and ms["rs485"]["portName"] == "COM_TEST", ms
    # Single-point move + stop
    rpc("motor.moveTo", [25.0])
    assert rpc("motor.status")["stage"] == "move"
    rpc("motor.stop")
    assert rpc("motor.status")["stage"] == "idle"
    # Full scan: outward -> auto fast return -> idle
    rpc("motor.start")
    started = rpc("motor.status")
    assert started["running"] and started["scanning"] and started["stage"] == "outward", started
    time.sleep(0.35)
    finished = rpc("motor.status")
    assert not finished["running"] and not finished["scanning"] and finished["stage"] == "idle", finished
    # Fast return + disconnect
    rpc("motor.returnToStartFast")
    time.sleep(0.05)
    rpc("motor.disconnect")
    assert not rpc("motor.status")["connected"]
    frames = [line.strip() for line in (dst / "motor_frames.log").read_text(encoding="ascii").splitlines() if line.strip()]
    # Expected: moveTo(0xA6 fwd), stop(0x81), start outward(0xA6 fwd), auto fast-return(0xA6 rev), returnToStartFast(0xA6 rev)
    assert len(frames) == 5, frames
    assert frames[0].startswith("3E A6 01 08 ED 00"), frames
    assert frames[1] == "3E 81 01 00 C0", frames
    assert frames[2].startswith("3E A6 01 08 ED 00"), frames
    assert frames[3].startswith("3E A6 01 08 ED 01"), frames
    assert frames[4].startswith("3E A6 01 08 ED 01"), frames
    print("PASS: RS485 motor RPC, persistence, and protocol frames")


def make_sim_stereo_yaml(width=480, height=288, focal=500.0, baseline_mm=60.0):
    cx, cy = width * 0.5, height * 0.5
    return f"""%YAML:1.0
---
format_version: 2
calibration_mode: stereo
board_columns: 9
board_rows: 6
square_size_mm: 20.0
pattern_type: chessboard
image_width: {width}
image_height: {height}
sample_count: 10
left_rms: 0.1
right_rms: 0.1
stereo_rms: 0.1
left_camera_matrix: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [ {focal}, 0., {cx}, 0., {focal}, {cy}, 0., 0., 1. ]
left_dist_coeffs: !!opencv-matrix
   rows: 1
   cols: 5
   dt: d
   data: [ 0., 0., 0., 0., 0. ]
right_camera_matrix: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [ {focal}, 0., {cx}, 0., {focal}, {cy}, 0., 0., 1. ]
right_dist_coeffs: !!opencv-matrix
   rows: 1
   cols: 5
   dt: d
   data: [ 0., 0., 0., 0., 0. ]
R: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]
T: !!opencv-matrix
   rows: 3
   cols: 1
   dt: d
   data: [ {-baseline_mm}, 0., 0. ]
E: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [ 0., 0., 0., 0., 0., {-baseline_mm}, 0., {baseline_mm}, 0. ]
F: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [ 0., 0., 0., 0., 0., 0., 0., 0., 0. ]
"""


def verify_reconstruction():
    s = rpc("sensor.status")
    assert not s["algorithmReady"] and not s["reconstruction"]["calibrationLoaded"], s
    algos = rpc("reconstruction.algorithms")
    algo_names = {a["name"] for a in algos}
    assert {"intensity_centroid", "steger"}.issubset(algo_names), algos
    rpc("reconstruction.configureCenterline", [dict(algorithm="unknown_algo", grayThreshold=40,
                                                    gaussianKernelSize=1, minimumBrightPixels=1)], -32602)
    rpc("reconstruction.configureCenterline", [dict(algorithm="intensity_centroid", grayThreshold=180,
                                                    gaussianKernelSize=3, minimumBrightPixels=1)])
    assert (dst / "config" / "reconstruction.ini").exists()
    # Load matching 480x288 stereo calibration YAML
    rpc("reconstruction.loadCalibration", [make_sim_stereo_yaml()])
    rs = rpc("reconstruction.status")
    assert rs["calibrationLoaded"] and rs["calibrationWidth"] == 480 and rs["calibrationHeight"] == 288, rs
    assert rpc("sensor.status")["algorithmReady"]
    # Connect virtual RS485 motor and run a 0.4s outward scan while simulator camera is acquiring
    cfg = dict(portName="COM_TEST", baudRate=115200, deviceAddress=1,
               speedDegPerSec=180.0, startAngleDeg=0.0, endAngleDeg=72.0, testAngleDeg=20.0)
    rpc("motor.configureRs485", [cfg])
    rpc("motor.connect")
    rpc("motor.start")
    time.sleep(0.65)
    for _ in range(50):
        rs = rpc("reconstruction.status")
        if not rs["active"] and not rs["processing"]:
            break
        time.sleep(0.05)
    assert rs["processedFrames"] > 0 and rs["totalPoints"] > 0, rs
    preview = rpc("sensor.preview")
    assert len(preview["cloud"]) > 0, preview["status"]
    full = rpc("reconstruction.cloud")
    assert full["format"] == "XYZ32F" and full["count"] == rs["totalPoints"], full
    raw = base64.b64decode(full["data"], validate=True)
    assert len(raw) == full["count"] * 12
    # Switch to Steger algorithm and verify scan reconstruction also produces 3D points
    rpc("reconstruction.configureCenterline", [dict(algorithm="steger", grayThreshold=160,
                                                    gaussianKernelSize=5, minimumBrightPixels=1)])
    assert rpc("reconstruction.status")["centerline"]["algorithm"] == "steger"
    rpc("motor.start")
    time.sleep(0.65)
    for _ in range(50):
        rs2 = rpc("reconstruction.status")
        if not rs2["active"] and not rs2["processing"]:
            break
        time.sleep(0.05)
    assert rs2["processedFrames"] > 0 and rs2["totalPoints"] > 0, rs2
    rpc("reconstruction.clear")
    assert rpc("reconstruction.status")["totalPoints"] == 0
    print(f"PASS: async centerline + 3D reconstruction (centroid={full['count']} pts, steger={rs2['totalPoints']} pts)")


def verify():
    for _ in range(80):
        assert app.poll() is None, app.returncode
        try:
            s = rpc("sensor.status")
            break
        except ConnectionError:
            time.sleep(.1)
    else:
        raise RuntimeError("No response")
    rpc("camera.select", ["simulator"], -32601)
    for _ in range(100):
        if window(app.pid):
            break
        time.sleep(.05)
    assert window(app.pid), "No visible Qt window"
    time.sleep(.5)
    if mode == "calibration":
        from calibration_scenarios import verify_calibration
        verify_calibration(rpc, dst, app.pid)
        print("PASS: calibration integration")
        return
    if mode == "motor":
        verify_rs485_motor()
        return
    if mode == "reconstruction":
        verify_reconstruction()
        return
    if mode:
        verify_camera_source()
        print("PASS: Galaxy fixture", mode)
        return
    assert s["cameraSource"] == "simulator" and s["acquiring"] and s["sweeping"] and not s["algorithmReady"], s
    if os.getenv("LUMA_SCREENSHOT"):
        from PyQt5.QtWidgets import QApplication
        qt = QApplication([])
        image = qt.primaryScreen().grabWindow(window(app.pid))
        assert image.save(os.environ["LUMA_SCREENSHOT"])
    a = rpc("sensor.preview")
    assert a["frame"]["sequence"] > s["sequence"] and a["cloud"] == []
    left, right = [base64.b64decode(a["frame"][eye], validate=True) for eye in ("left", "right")]
    assert len(left) == len(right) == 480*288 and left != right
    scaled = rpc("sensor.previewScaled", [320])["frame"]
    assert scaled["width"] == 320 and scaled["height"] == 192
    assert len(base64.b64decode(scaled["left"])) == len(base64.b64decode(scaled["right"])) == 320 * 192
    rpc("sensor.previewScaled", [0], -32602)
    rpc("sensor.previewScaled", [1921], -32602)
    assert rpc("sensor.preview")["frame"]["width"] == 480
    rpc("camera.enable", {"enabled": False})
    paused = rpc("sensor.status")
    time.sleep(.16)
    assert rpc("sensor.status")["sequence"] == paused["sequence"]
    rpc("motor.enable", {"enabled": False})
    assert rpc("sensor.status")["angleDeg"] == 0
    rpc("camera.configure", [20000, 2, 60], -32602)
    rpc("motor.configure", [4, 6], -32602)
    rpc("camera.enable", ["false"], -32602)
    rpc("unknown", None, -32601)
    assert rpc("sensor.status")["camera"] == s["camera"]
    rpc("camera.configure", {"exposureUs": 2500, "gainDb": 4, "fps": 15})
    rpc("motor.configure", {"amplitudeDeg": 4, "frequencyHz": 1})
    rpc("camera.enable", [True])
    assert rpc("sensor.preview")["frame"]["angleDeg"] == 0
    rpc("motor.enable", [True])
    time.sleep(.2)
    b = rpc("sensor.preview")
    assert b["frame"]["left"] != a["frame"]["left"] and b["status"]["camera"]["fps"] == 15
    assert 0 < abs(b["status"]["angleDeg"]) <= 4 and b["status"]["motor"]["frequencyHz"] == 1
    if len(sys.argv) > 2:
        output = subprocess.check_output([sys.argv[2], "127.0.0.1", str(port)], env=env, timeout=8)
        print(output.decode())
        assert b"fps=15" in output and b"left=138240 right=138240 points=0" in output
    if os.getenv("LUMA_PERF"):
        rpc("camera.configure", [12000, 2, 90], -32602)
        rpc("camera.configure", [4000, 3, 91], -32602)
        rpc("camera.configure", [4000, 3, 90])
        before = rpc("sensor.status")["sequence"]
        started = time.perf_counter()
        time.sleep(4)
        current = rpc("sensor.status")
        elapsed = time.perf_counter() - started
        print("MEASURED engine FPS:", (current["sequence"] - before) / elapsed,
              "reported capture FPS:", current["captureFps"])
        assert current["camera"]["fps"] == 90 and current["captureFps"] > 0
        measurements = (dst / "metrics.txt").read_text().splitlines()
        samples = [dict(part.split("=") for part in line.split()) for line in measurements[-2:]]
        print("MEASURED UI (unique frames, not monitor refresh):", samples)
        assert samples and all(float(s["preview"]) > 0 and float(s["paint"]) > 0 for s in samples)
        if os.getenv("LUMA_SCREENSHOT"):
            from PyQt5.QtWidgets import QApplication
            qt = QApplication.instance() or QApplication([])
            assert qt.primaryScreen().grabWindow(window(app.pid)).save(os.environ["LUMA_SCREENSHOT"])
    print("PASS: camera, motor, preview, invalid inputs, RPC")


with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
token = os.urandom(18).hex()
env = dict(os.environ, LUMA_PORT=str(port), LUMA_BIND="127.0.0.1", LUMA_TOKEN=token)
exe = Path(sys.argv[1]).resolve()
mode = os.getenv("LUMA_FIXTURE")
temp = tempfile.TemporaryDirectory()
dst = Path(temp.name)
if os.getenv("LUMA_PERF"):
    env["LUMA_METRICS_FILE"] = str(dst / "metrics.txt")
for pattern in ("Qt5*.dll", "opencv_world*.dll", "qt.conf", "msvcp140*.dll",
                "vcruntime140*.dll", "concrt140.dll"):
    for dll in exe.parent.glob(pattern):
        shutil.copy2(dll, dst)
shutil.copytree(exe.parent / "platforms", dst / "platforms")
(dst / "config").mkdir()
ini = dst / "config" / "camera.ini"
source = "invalid" if mode == "invalid" else "simulator" if mode in (None, "motor", "reconstruction") else "daheng"
serials = "leftSerial=TEST-B\nrightSerial=TEST-A\n" if mode == "reverse" else "leftSerial=NOT-FOUND\n" if mode == "unknown-sn" else ""
if mode != "missing":
    layout = "" if mode == "packed" else "layout=mono\n" if mode == "mono" else "layout=separate\n"
    motor_section = "\n[motor]\nsource=rs485\n" if mode in ("motor", "reconstruction") else ""
    ini.write_text(f"[camera]\nsource={source}\n{serials}{layout}{motor_section}", encoding="ascii")
customer = exe.with_name("customer.exe")
if mode in ("motor", "reconstruction"):
    env["LUMA_MOTOR_FIXTURE"] = "1"
    env["LUMA_MOTOR_FRAME_LOG"] = str(dst / "motor_frames.log")
elif mode == "no-sdk":
    # Run the release package without Galaxy, development PATHs or an external Qt plugin directory.
    env = {k: v for k, v in env.items() if not k.upper().startswith(("QT_", "QML", "OPENCV", "GENICAM", "GALAXY"))}
    env["PATH"] = os.path.join(os.environ["SystemRoot"], "System32")
    shutil.copy2(exe.parent / "config" / "camera.ini", ini)
    customer = Path(shutil.copy2(customer, dst))
elif mode:
    assert mode in ("empty", "mono", "packed", "stereo", "mismatch", "disconnect", "reverse", "missing", "invalid", "unknown-sn", "calibration")
    fixture = Path(sys.argv[2]).resolve()
    assert fixture.name == "GalaxyFixture.dll"
    # Never overwrite the production driver or test against a physical device.
    shutil.copy2(fixture, dst / "GxIAPI.dll")
    if mode == "calibration":
        from calibration_scenarios import generate_boards
        generate_boards(dst)
        env["LUMA_CALIBRATION_DIR"] = str(dst)
exe = Path(shutil.copy2(exe, dst))
app = subprocess.Popen([str(exe)], env=env, cwd=dst)
try:
    verify()
    if os.getenv("LUMA_UI_VERIFY"):
        ui_env = dict(env, LUMA_CALIBRATION_TEST_YAML=str(dst / "test-result.yml"))
        result = subprocess.run([os.environ["LUMA_UI_VERIFY"]], env=ui_env, timeout=30)
        assert result.returncode == 0, result.returncode
finally:
    hwnd = window(app.pid)
    if hwnd:
        ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)
    try:
        app.wait(timeout=6)
    except subprocess.TimeoutExpired:
        app.kill()
        app.wait()
        raise
assert app.returncode == 0, app.returncode
temp.cleanup()
print("PASS: clean shutdown")
