"""Synthetic-camera integration: real board detection, OpenCV solve, RPC and YAML.

All images and device DLLs are isolated by smoke.py. No production camera is used.
"""
import base64
import json
import math
import os
import time
from pathlib import Path
import cv2
import numpy as np


def generate_boards(folder):
    tile = 80
    board = np.full((7 * tile, 10 * tile), 255, np.uint8)
    for row in range(7):
        for col in range(10):
            if (row + col) % 2 == 0:
                board[row*tile:(row+1)*tile, col*tile:(col+1)*tile] = 0
    k = np.array([[700., 0, 320], [0, 700., 240], [0, 0, 1.]])
    outer = np.array([[-20., -20, 0], [180., -20, 0],
                      [180., 120, 0], [-20., 120, 0]])
    source = np.float32([[0, 0], [799, 0], [799, 559], [0, 559]])
    for index in range(10):
        r = np.array([.27 * math.sin(index * .9), .32 * math.cos(index * .7),
                      .14 * math.sin(index * .6)])
        t = np.array([-65. + 35 * math.sin(index), -45. + 20 * math.cos(index * .8),
                      560. + 22 * index])
        for eye in ("left", "right"):
            translation = t.copy()
            if eye == "right":
                translation[0] -= 80
            projected, _ = cv2.projectPoints(outer, r, translation, k, None)
            transform = cv2.getPerspectiveTransform(source, projected.reshape(4, 2).astype(np.float32))
            image = cv2.warpPerspective(board, transform, (640, 480),
                                       flags=cv2.INTER_LINEAR, borderValue=190)
            assert cv2.findChessboardCorners(image, (9, 6))[0], (index, eye)
            assert cv2.imwrite(str(folder / f"{eye}{index}.pgm"), image)
    for eye in ("left", "right"):
        assert cv2.imwrite(str(folder / f"{eye}-1.pgm"), np.full((480, 640), 190, np.uint8))
    for offset, pattern, cols, rows in ((20, "symmetric_circles", 9, 6),
                                        (30, "asymmetric_circles", 4, 11)):
        for index in range(3):
            r = np.array([.15 + index * .11, -.18 + index * .16, .04 * index])
            t = np.array([-70. + 15 * index, -70., 600. + 40 * index])
            for eye in ("left", "right"):
                translation = t.copy()
                if eye == "right":
                    translation[0] -= 80
                image = np.full((480, 640), 230, np.uint8)
                for row in range(rows):
                    for col in range(cols):
                        x = (2 * col + row % 2 if pattern == "asymmetric_circles" else col) * 20.
                        ring = np.array([[x + 6 * math.cos(a), row * 20. + 6 * math.sin(a), 0]
                                         for a in np.linspace(0, 2 * math.pi, 40)])
                        polygon, _ = cv2.projectPoints(ring, r, translation, k, None)
                        cv2.fillConvexPoly(image, np.rint(polygon.reshape(-1, 2)).astype(np.int32), 0,
                                          lineType=cv2.LINE_AA)
                flags = cv2.CALIB_CB_ASYMMETRIC_GRID if pattern == "asymmetric_circles" else cv2.CALIB_CB_SYMMETRIC_GRID
                assert cv2.findCirclesGrid(image, (cols, rows), flags=flags)[0], (pattern, index, eye)
                assert cv2.imwrite(str(folder / f"{eye}{offset + index}.pgm"), image)
    (folder / "control.txt").write_text("0", encoding="ascii")


def verify_calibration(rpc, folder, pid):
    def wait(error=False):
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            state = rpc("calibration.status")
            if not state["busy"]:
                assert bool(state["error"]) == error, state
                return state
            # Camera/status RPC must remain usable during calibration jobs.
            assert rpc("sensor.status")["acquiring"]
            time.sleep(.05)
        raise AssertionError("Calibration job timed out")

    def select(index):
        (folder / "control.txt").write_text(str(index), encoding="ascii")
        time.sleep(.14)

    assert not rpc("calibration.status")["busy"]
    options = dict(mode="stereo", pattern="chessboard", columns=9, rows=6,
                   requiredSamples=10, spacingMm=20.)
    rpc("calibration.configure", [{"mode": "stereo"}], -32602)
    rpc("calibration.configure", [dict(options, columns=1)], -32602)
    rpc("camera.configure", [4000, 3, 10])
    records = []
    for mode in ("mono_left", "mono_right", "stereo"):
        rpc("calibration.configure", [dict(options, mode=mode)])
        assert wait()["samples"] == 0
        select(-1)
        rpc("calibration.capture")
        assert wait(error=True)["samples"] == 0
        for index in range(10):
            select(index)
            rpc("calibration.capture")
            state = wait()
            assert state["samples"] == index + 1
        rpc("calibration.run")
        state = wait()
        assert state["hasResult"] and state["samples"] == 10
        r = state["result"]
        assert r["width"] == 640 and r["height"] == 480
        for side in ("left", "right"):
            if mode == f"mono_{'right' if side == 'left' else 'left'}":
                assert r[side + "CameraMatrix"]["data"] == []
                continue
            assert r[side + "Rms"] < 1, r
            assert abs(r[side + "CameraMatrix"]["data"][0] - 700) < 70, r
        if mode == "stereo":
            assert r["stereoRms"] < 1 and abs(r["baselineMm"] - 80) < 5, r
            assert r["Q"]["rows"] == r["Q"]["cols"] == 4
        corrected = rpc("calibration.preview")["frame"]
        assert len(base64.b64decode(corrected["left"])) == 640 * 480
        assert bool(corrected["right"]) == (mode == "stereo")
        records.append(dict(mode=mode, leftRms=r["leftRms"], rightRms=r["rightRms"],
                            stereoRms=r["stereoRms"], baselineMm=r["baselineMm"]))
        yaml = r["yaml"]
        if mode == "stereo":
            (folder / "test-result.yml").write_text(yaml, encoding="utf-8")
        rpc("calibration.import", ["invalid yaml"])
        assert wait(error=True)["hasResult"]  # Invalid import preserves prior result and samples.
        rpc("calibration.import", [yaml])
        loaded = wait()
        assert loaded["samples"] == 0 and loaded["hasResult"]
        assert loaded["options"]["mode"] == mode
        assert loaded["result"]["yaml"] == yaml
        assert rpc("calibration.preview")["frame"]["left"] == ""
        if mode == "stereo":
            legacy = "\n".join(line for line in yaml.splitlines()
                               if not line.startswith("calibration_mode:"))
            rpc("calibration.import", [legacy])
            assert wait()["options"]["mode"] == "stereo"
            legacy_demo = legacy.replace("sample_count: 10", "sample_count: 1")
            rpc("calibration.import", [legacy_demo])
            assert wait()["result"]["samples"] == 1
        rpc("calibration.clear")
        assert not wait()["hasResult"]
        select(0)
        rpc("calibration.capture")
        assert wait()["samples"] == 1
        rpc("calibration.removeLast")
        assert wait()["samples"] == 0
        rpc("calibration.run")
        assert not wait(error=True)["hasResult"]
    for offset, pattern, cols, rows in ((20, "symmetric_circles", 9, 6),
                                        (30, "asymmetric_circles", 4, 11)):
        rpc("calibration.configure", [dict(options, mode="stereo", pattern=pattern,
                                           columns=cols, rows=rows, requiredSamples=3)])
        wait()
        for index in range(3):
            select(offset + index)
            rpc("calibration.capture")
            assert wait()["samples"] == index + 1
        rpc("calibration.run")
        state = wait()
        assert state["hasResult"] and state["result"]["stereoRms"] < 1
        print("PASS pattern:", pattern, "RMS:", state["result"]["stereoRms"])
    select(0)
    print("PASS synthetic calibration:", json.dumps(records))
    rpc("calibration.clear")
    wait()
    artifact = os.getenv("LUMA_CALIBRATION_REPORT")
    if artifact:
        Path(artifact).write_text(json.dumps(records, indent=2), encoding="utf-8")
