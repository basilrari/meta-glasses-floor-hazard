"""Reference inference, CPU, no Android required.

  --mobile    what the phone runs: YOLO only (rug, wet patch, step)
  --desktop   SegFormer floor, then YOLO and OpenCV cable detection

Usage:
    python infer.py --mobile frame.jpg [out.png]
    python infer.py --desktop frame.jpg [out.png]

A single frame is intentionally unfiltered: this prints raw per-frame decisions, not the app's
verdict. The step head fires on any raised edge in one frame, which is why production applies a
corridor test, a 3-of-5 debounce and a 4 s cooldown before anything reaches the HUD.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
SIZE = 416
NAMES = {0: "walkable_floor", 1: "cable(muted)", 2: "rug_mat", 3: "wet_patch"}
POSE_NAMES = {0: "step_edge_convex", 1: "step_edge_concave"}


def session(path):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 4
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def letterbox(frame, size=SIZE):
    h, w = frame.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    canvas = np.full((size, size, 3), 114, np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = canvas[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), (r, x0, y0)


def to_frame(box, meta, frame):
    r, x0, y0 = meta
    cx, cy, bw, bh = box
    return ((cx - bw / 2 - x0) / r, (cy - bh / 2 - y0) / r,
            bw / r, bh / r)


def yolo(frame, sess):
    """Stage 2 on the phone: rug, wet patch, step. Cable class inside this file stays off."""
    tensor, meta = letterbox(frame)
    out = sess.run(None, {"images": tensor})
    seg, proto, pose = out[0][0], out[1][0], out[2][0]

    assert seg.shape == (40, 3549), f"seg rows changed: {seg.shape}"
    assert pose.shape == (12, 3549), f"pose rows changed: {pose.shape}"

    boxes, classes, coeffs = seg[0:4].T, seg[4:8].T, seg[8:40].T   # [3549, n]
    found = []
    for cls in (2, 3):                       # rug_mat, wet_patch (0 floor, 1 cable unused)
        scores = classes[:, cls]
        keep = scores > 0.35
        top = np.nonzero(keep)[0]
        top = top[np.argsort(-scores[top])][:1]
        for i in top:
            found.append({"kind": NAMES[cls], "score": float(scores[i]),
                          "box": to_frame(boxes[i], meta, frame),
                          "coeff": coeffs[i], "proto": proto})

    kp_scores = pose[4:6].T
    for cls in (0, 1):
        scores = kp_scores[:, cls]
        keep = scores > 0.40
        top = np.nonzero(keep)[0]
        top = top[np.argsort(-scores[top])][:1]
        for i in top:
            kp = pose[6:12, i].reshape(2, 3)
            pts = [((kp[k][0] - meta[1]) / meta[0], (kp[k][1] - meta[2]) / meta[0]) for k in range(2)]
            found.append({"kind": POSE_NAMES[cls], "score": float(scores[i]),
                          "box": to_frame(pose[0:4, i], meta, frame), "keypoints": pts})
    return found


def cables(frame):
    """Desktop only. SegFormer floor mask, then OpenCV. Returns cable boxes, no floor tint."""
    sys.path.insert(0, str(ROOT / "cable"))
    from floor_segmenter import FloorSegmenter
    from cable_detector import CableDetector

    floor = FloorSegmenter(folder=str(ROOT / "models"))
    det = CableDetector(frame.shape, floor_segmenter=floor)
    result = det.process(frame)
    found = []
    for candidate in result["candidates"]:
        found.append({"kind": "cable", "box": candidate["bbox"]})
    return found


def draw(frame, dets):
    for d in dets:
        if "keypoints" in d:
            p = [(int(x), int(y)) for x, y in d["keypoints"]]
            cv2.line(frame, p[0], p[1], (0, 200, 255), 3)
            for q in p:
                cv2.circle(frame, q, 5, (0, 0, 255), -1)
            cv2.putText(frame, f'{d["kind"]} {d["score"]:.2f}', (p[0][0], p[0][1] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        else:
            x, y, w, h = [int(v) for v in d["box"]]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = d["kind"] if "score" not in d else f'{d["kind"]} {d["score"]:.2f}'
            cv2.putText(frame, label, (x, max(y - 8, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return frame


def main():
    ap = argparse.ArgumentParser(description="Floor hazard inference")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mobile", action="store_true",
                      help="phone: YOLO only, no SegFormer, no OpenCV")
    mode.add_argument("--desktop", action="store_true",
                      help="desktop: SegFormer floor, YOLO, and OpenCV cable")
    ap.add_argument("image")
    ap.add_argument("out", nargs="?", default="out.png")
    args = ap.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"cannot read {args.image}")

    name = "mobile" if args.mobile else "desktop"
    dets = yolo(frame, session(ROOT / "models" / "hazard_step_rug_wet.onnx"))
    if args.desktop:
        dets.extend(cables(frame))
    print(f"{name}: {len(dets)} detections")
    for d in dets:
        score = f'{d["score"]:.3f}' if "score" in d else "-"
        print(f'  {d["kind"]:20} {score}')
    cv2.imwrite(args.out, draw(frame, dets))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
