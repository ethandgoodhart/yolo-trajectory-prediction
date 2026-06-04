#!/usr/bin/env python3
"""YOLO detection with multi-object tracking, monocular distance, and trajectory prediction.
Designed for batting cage use: tracks ball + batter, draws trail and predicted flight path.

Usage:
  python scripts/batting_cage_detect.py --video path/to/video.mp4
  python scripts/batting_cage_detect.py --cam 0
  python scripts/batting_cage_detect.py --video v.mp4 --out result.mp4 --headless
"""
from __future__ import annotations

import argparse
import collections
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
from depth_bev import PredDetection

# ── Classes of interest ──────────────────────────────────────────────────────
BATTING_CLASSES = {0, 32, 34, 35}  # person, sports ball, baseball bat, glove
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0:  (60,  60,  255),   # person     — red
    1:  (0,   165, 255),   # bicycle    — orange
    2:  (50,  150, 255),   # car        — light orange
    3:  (0,   255, 255),   # motorcycle — yellow
    5:  (200, 100, 255),   # bus        — pink
    7:  (50,  220,  50),   # truck      — green
    9:  (250, 170,  30),   # traffic light — blue-ish
    11: (50,   50, 255),   # stop sign  — red
    15: (180, 105, 255),   # cat        — salmon
    16: (147, 20,  255),   # dog        — magenta
    32: (0,   220, 255),   # ball       — yellow
    34: (50,  200,  50),   # bat        — green
    35: (255, 140,  50),   # glove      — orange
}

# Real-world sizes used for monocular distance estimation (meters)
# Ball uses diameter; person uses height; bat uses length; glove uses width.
REAL_SIZE_M: dict[int, float] = {
    0:  1.70,   # person height
    32: 0.073,  # baseball diameter
    34: 0.86,   # bat length
    35: 0.28,   # glove width
}
# Which bbox dimension to use as the apparent size denominator
USE_HEIGHT_FOR = {0, 34}  # person, bat: measure bbox height

# ── Tracking config ──────────────────────────────────────────────────────────
TRAIL_LEN    = 60   # max past positions kept per track
PRED_FRAMES  = 30   # frames to extrapolate forward
MIN_FIT_PTS  = 6    # minimum history points before attempting Kalman prediction
MIN_MOTION_PX = 20  # object must have moved at least this many pixels
ACCEL_DAMPING = 0.08 # dampen acceleration to prevent wild curvature


class Track:
    """Wraps a YOLO/BoT-SORT tracked object with position history and Kalman-based prediction."""

    def __init__(self, track_id: int, det: PredDetection) -> None:
        self.id = track_id
        self.cls_id  = det.cls_id
        self.name    = det.name
        self.history: collections.deque[tuple[float, float]] = collections.deque(maxlen=TRAIL_LEN)
        self.dists:   collections.deque[float]               = collections.deque(maxlen=TRAIL_LEN)
        self.missed  = 0
        self.last    = det
        self.kalman_vx = 0.0
        self.kalman_vy = 0.0
        self._absorb(det)

    def _absorb(self, det: PredDetection) -> None:
        cx = 0.5 * (det.x1 + det.x2)
        cy = 0.5 * (det.y1 + det.y2)
        self.history.append((cx, cy))
        if det.depth_m > 0:
            self.dists.append(det.depth_m)
        self.last   = det
        self.missed = 0

    def update(self, det: PredDetection, vx: float = 0.0, vy: float = 0.0) -> None:
        self._absorb(det)
        self.kalman_vx = vx
        self.kalman_vy = vy

    def mark_missed(self) -> None:
        self.missed += 1

    @property
    def center(self) -> tuple[float, float]:
        return self.history[-1]

    @property
    def dist_m(self) -> float:
        if not self.dists:
            return 0.0
        return float(np.median(list(self.dists)[-6:]))

    def predict_trajectory(self, n_frames: int) -> list[tuple[int, int]]:
        """Kalman-informed trajectory prediction with smoothed velocity."""
        pts = list(self.history)
        n = len(pts)
        if n < MIN_FIT_PTS:
            return []

        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)

        displacement = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
        if displacement < MIN_MOTION_PX:
            return []

        cx, cy = pts[-1]

        # Empirical velocity from recent positions (weighted toward recent)
        window = min(n, 12)
        emp_vx = (xs[-1] - xs[-window]) / window
        emp_vy = (ys[-1] - ys[-window]) / window

        # Blend Kalman velocity (responsive) with empirical (stable)
        kvx, kvy = self.kalman_vx, self.kalman_vy
        kalman_speed = math.hypot(kvx, kvy)
        emp_speed = math.hypot(emp_vx, emp_vy)

        if kalman_speed > 0.1 and emp_speed > 0.1:
            vx = 0.6 * kvx + 0.4 * emp_vx
            vy = 0.6 * kvy + 0.4 * emp_vy
        elif kalman_speed > 0.1:
            vx, vy = kvx, kvy
        else:
            vx, vy = emp_vx, emp_vy

        # Dampened acceleration from recent history
        ax, ay = 0.0, 0.0
        if n >= 10:
            recent = min(n, 20)
            t = np.arange(recent, dtype=np.float64)
            px = np.polyfit(t, xs[-recent:], 2)
            py = np.polyfit(t, ys[-recent:], 2)
            ax = 2.0 * px[0] * ACCEL_DAMPING
            ay = 2.0 * py[0] * ACCEL_DAMPING

        future = []
        for i in range(1, n_frames + 1):
            fx = cx + vx * i + 0.5 * ax * i * i
            fy = cy + vy * i + 0.5 * ay * i * i
            future.append((int(fx), int(fy)))
        return future


class Tracker:
    """Bridges Ultralytics built-in BoT-SORT/ByteTrack with our Track objects."""

    def __init__(self) -> None:
        self.tracks: dict[int, Track] = {}

    def update(self, dets: list[PredDetection], kalman_states: dict[int, tuple[float, float]]) -> list[Track]:
        seen_ids: set[int] = set()

        for d in dets:
            tid = d.track_id
            if tid < 0:
                continue
            seen_ids.add(tid)
            vx, vy = kalman_states.get(tid, (0.0, 0.0))
            if tid in self.tracks:
                self.tracks[tid].update(d, vx, vy)
            else:
                self.tracks[tid] = Track(tid, d)
                self.tracks[tid].kalman_vx = vx
                self.tracks[tid].kalman_vy = vy

        for tid in list(self.tracks):
            if tid not in seen_ids:
                self.tracks[tid].mark_missed()
                if self.tracks[tid].missed > 10:
                    del self.tracks[tid]

        return list(self.tracks.values())


def estimate_distance(det: PredDetection, frame_w: int, fov_deg: float) -> float:
    """Monocular distance from apparent bbox size vs known real-world size."""
    real = REAL_SIZE_M.get(det.cls_id)
    if real is None:
        return 0.0
    f_px = frame_w / (2.0 * math.tan(math.radians(fov_deg / 2.0)))
    if det.cls_id in USE_HEIGHT_FOR:
        apparent = max(1, det.y2 - det.y1)
    else:
        apparent = max(1, det.x2 - det.x1)
    return (f_px * real) / apparent


def _dist_color(dist_m: float) -> tuple[int, int, int]:
    """BGR color: green (far) → yellow → red (close/incoming)."""
    if dist_m <= 0:
        return (180, 180, 180)
    t = max(0.0, min(1.0, 1.0 - (dist_m - 1.0) / 8.0))  # 1 m → red, 9 m → green
    r = int(t * 255)
    g = int((1 - t) * 255)
    return (0, g, r)


def draw_tracks(frame: np.ndarray, tracks: list[Track]) -> np.ndarray:
    out = frame.copy()
    h_frame, w_frame = out.shape[:2]

    for trk in tracks:
        if trk.missed > 0:
            continue
        d     = trk.last
        color = CLASS_COLORS.get(d.cls_id, (180, 180, 180))
        dcol  = _dist_color(trk.dist_m)

        # ── Bounding box ─────────────────────────────────────────────────────
        cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), color, 2)

        # ── Label ────────────────────────────────────────────────────────────
        dist_txt = f"{trk.dist_m:.1f}m" if trk.dist_m > 0 else "?"
        label    = f"#{trk.id} {d.name} {d.conf:.2f}  {dist_txt}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ly = max(0, d.y1 - th - 6)
        cv2.rectangle(out, (d.x1, ly), (d.x1 + tw + 6, d.y1), color, -1)
        cv2.putText(out, label, (d.x1 + 3, d.y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # ── Distance ring on the bounding box ────────────────────────────────
        cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), dcol, 1)

        # ── Trail (fading dots) ───────────────────────────────────────────────
        pts = list(trk.history)
        for k, (px, py) in enumerate(pts):
            alpha = (k + 1) / len(pts)
            r     = max(2, int(2 + alpha * 5))
            c     = tuple(int(v * alpha * 0.9) for v in color)
            cv2.circle(out, (int(px), int(py)), r, c, -1, cv2.LINE_AA)
        # solid dot at current position
        if pts:
            cv2.circle(out, (int(pts[-1][0]), int(pts[-1][1])), 5, color, -1, cv2.LINE_AA)

        # ── Trajectory prediction ─────────────────────────────────────────────
        future = trk.predict_trajectory(PRED_FRAMES)
        if len(future) >= 2:
            # clip to frame bounds
            future = [
                (max(0, min(w_frame - 1, x)), max(0, min(h_frame - 1, y)))
                for x, y in future
            ]
            # dashed prediction curve: draw every other segment
            for k in range(0, len(future) - 1, 2):
                alpha = 1.0 - k / len(future)
                c     = tuple(int(v * alpha) for v in color)
                cv2.line(out, future[k], future[k + 1], c, 2, cv2.LINE_AA)
            # arrowhead at predicted endpoint
            tip_idx = min(len(future) - 1, PRED_FRAMES - 1)
            tail_idx = max(0, tip_idx - 6)
            if future[tail_idx] != future[tip_idx]:
                cv2.arrowedLine(out, future[tail_idx], future[tip_idx],
                                color, 2, cv2.LINE_AA, tipLength=0.5)

    # ── HUD ──────────────────────────────────────────────────────────────────
    n_live = sum(1 for t in tracks if t.missed == 0)
    cv2.putText(out, f"tracking={n_live}", (8, h_frame - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 2, cv2.LINE_AA)
    return out


# ── BEV rendering ────────────────────────────────────────────────────────────

BEV_SIZE      = 500
BEV_RANGE_FWD = 60.0   # meters forward
BEV_RANGE_SIDE = 30.0  # meters left/right


def _image_to_ground(
    u: float, v: float,
    frame_w: int, frame_h: int, fov_deg: float,
    cam_height: float = 1.3,
) -> tuple[float, float] | None:
    """Project an image pixel to ground plane (fwd, left) using pinhole + flat ground."""
    f_px = frame_w / (2.0 * math.tan(math.radians(fov_deg / 2.0)))
    cx, cy = frame_w / 2.0, frame_h / 2.0

    dx = u - cx
    dy = v - cy

    # Ray in camera frame (camera points forward, y-down, z-forward)
    ray_x = dx / f_px
    ray_y = dy / f_px
    ray_z = 1.0

    # Pitch ~8 deg down
    pitch = math.radians(8.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    ry = ray_y * cp - ray_z * sp
    rz = ray_y * sp + ray_z * cp

    if ry >= -0.01:
        return None

    t = cam_height / (-ry)
    fwd_m = t * rz
    left_m = t * (-ray_x)

    if fwd_m < 0.5 or fwd_m > BEV_RANGE_FWD:
        return None
    return fwd_m, left_m


def _ground_to_bev(fwd: float, left: float) -> tuple[int, int]:
    bx = int((left / BEV_RANGE_SIDE * 0.5 + 0.5) * BEV_SIZE)
    by = int((1.0 - fwd / BEV_RANGE_FWD) * BEV_SIZE)
    return bx, by


def draw_bev(tracks: list, frame_h: int, frame_w: int, fov_deg: float) -> np.ndarray:
    """Render a bird's-eye view with tracked objects and their predicted trajectories."""
    img = np.full((BEV_SIZE, BEV_SIZE, 3), 30, dtype=np.uint8)

    # Grid lines
    for fwd_m in range(5, int(BEV_RANGE_FWD) + 1, 5):
        by = int((1.0 - fwd_m / BEV_RANGE_FWD) * BEV_SIZE)
        if 0 <= by < BEV_SIZE:
            cv2.line(img, (0, by), (BEV_SIZE, by), (50, 48, 45), 1)
            cv2.putText(img, f"{fwd_m}m", (4, max(12, by - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, (120, 120, 120), 1, cv2.LINE_AA)
    for side_m in range(-int(BEV_RANGE_SIDE), int(BEV_RANGE_SIDE) + 1, 5):
        bx = int((side_m / BEV_RANGE_SIDE * 0.5 + 0.5) * BEV_SIZE)
        if 0 <= bx < BEV_SIZE:
            cv2.line(img, (bx, 0), (bx, BEV_SIZE), (50, 48, 45), 1)

    # Ego triangle at bottom center
    ex, ey = BEV_SIZE // 2, BEV_SIZE - 8
    cv2.fillPoly(img, [np.array([[ex, ey - 14], [ex - 7, ey], [ex + 7, ey]])], (255, 255, 255))

    # Title
    cv2.putText(img, "Bird's Eye View", (BEV_SIZE // 2 - 60, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

    for trk in tracks:
        if trk.missed > 0:
            continue
        color = CLASS_COLORS.get(trk.cls_id, (180, 180, 180))
        d = trk.last

        # Project detection foot point to ground
        foot_u = 0.5 * (d.x1 + d.x2)
        foot_v = float(d.y2)
        gnd = _image_to_ground(foot_u, foot_v, frame_w, frame_h, fov_deg)
        if gnd is None:
            continue

        fwd, left = gnd
        bx, by = _ground_to_bev(fwd, left)
        if not (0 <= bx < BEV_SIZE and 0 <= by < BEV_SIZE):
            continue

        # Draw object dot
        cv2.circle(img, (bx, by), 8, color, -1, cv2.LINE_AA)
        cv2.circle(img, (bx, by), 9, (255, 255, 255), 1, cv2.LINE_AA)

        # Label
        dist_txt = f"{trk.dist_m:.0f}m" if trk.dist_m > 0 else ""
        label = f"#{trk.id} {d.name[:5]} {dist_txt}"
        cv2.putText(img, label, (bx + 10, by + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)

        # Trail on BEV — project each history point to ground
        pts = list(trk.history)
        half_h = 0.5 * (d.y2 - d.y1)
        bev_trail_pts = []
        for px, py in pts:
            g = _image_to_ground(px, py + half_h, frame_w, frame_h, fov_deg)
            if g is not None:
                bev_trail_pts.append(_ground_to_bev(g[0], g[1]))
        for k, pt in enumerate(bev_trail_pts):
            alpha = (k + 1) / max(1, len(bev_trail_pts))
            c = tuple(int(v * alpha * 0.7) for v in color)
            cv2.circle(img, pt, 2, c, -1, cv2.LINE_AA)

        # Predicted trajectory on BEV — extrapolate in ground coordinates
        if len(bev_trail_pts) >= 4:
            # Compute ground-space velocity from last few BEV trail positions
            recent = bev_trail_pts[-min(8, len(bev_trail_pts)):]
            n_r = len(recent)
            gvx = (recent[-1][0] - recent[0][0]) / n_r
            gvy = (recent[-1][1] - recent[0][1]) / n_r

            bev_future = []
            last_bx, last_by = recent[-1]
            for i in range(1, PRED_FRAMES + 1):
                fx = int(last_bx + gvx * i)
                fy = int(last_by + gvy * i)
                if 0 <= fx < BEV_SIZE and 0 <= fy < BEV_SIZE:
                    bev_future.append((fx, fy))
                else:
                    break

            for k in range(0, len(bev_future) - 1, 2):
                alpha = 1.0 - k / max(1, len(bev_future))
                c = tuple(int(v * alpha) for v in color)
                cv2.line(img, bev_future[k], bev_future[k + 1], c, 2, cv2.LINE_AA)

            if len(bev_future) >= 4:
                cv2.arrowedLine(img, bev_future[-4], bev_future[-1],
                                color, 2, cv2.LINE_AA, tipLength=0.5)

    return img


def _extract_kalman_velocities(model: YOLO) -> dict[int, tuple[float, float]]:
    """Pull Kalman velocity (vx, vy) from the internal BoT-SORT/ByteTrack state."""
    states: dict[int, tuple[float, float]] = {}
    try:
        for trk_inst in model.predictor.trackers:
            for strack in trk_inst.tracked_stracks:
                # mean[4]=vx, mean[5]=vy for both XYAH and XYWH Kalman filters
                vx = float(strack.mean[4])
                vy = float(strack.mean[5])
                states[strack.track_id] = (vx, vy)
    except (AttributeError, IndexError):
        pass
    return states


def run_loop(
    args: argparse.Namespace,
    model: YOLO,
    cap: cv2.VideoCapture,
) -> int:
    tracker = Tracker()
    writer: cv2.VideoWriter | None = None
    window = "Batting Cage  (q=quit)"

    if not args.headless:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    fps_ema = 0.0
    t_prev  = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            h, w = frame.shape[:2]

            # Run YOLO with built-in BoT-SORT tracker
            track_kwargs = dict(
                imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                persist=True, verbose=False,
            )
            if args.classes:
                track_kwargs["classes"] = args.classes
            results = model.track(frame, **track_kwargs)
            result = results[0]
            names = result.names or {}

            dets: list[PredDetection] = []
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes
                ids = boxes.id
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[i].cpu().numpy()]
                    cid = int(boxes.cls[i].cpu().item())
                    conf = float(boxes.conf[i].cpu().item())
                    tid = int(ids[i].cpu().item()) if ids is not None else -1
                    dets.append(PredDetection(
                        cls_id=cid, conf=conf,
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        name=str(names.get(cid, cid)),
                        track_id=tid,
                    ))

            # Monocular distance for each detection
            for d in dets:
                d.depth_m = estimate_distance(d, w, args.fov)

            # Extract Kalman velocities from the internal tracker
            kalman_states = _extract_kalman_velocities(model)

            # Update our tracker wrapper
            tracks = tracker.update(dets, kalman_states)

            # Draw camera view
            cam_vis = draw_tracks(frame, tracks)

            # Build BEV if requested
            if args.bev:
                bev_img = draw_bev(tracks, h, w, args.fov)
                bev_resized = cv2.resize(bev_img, (h, h))
                vis = np.hstack([cam_vis, bev_resized])
            else:
                vis = cam_vis

            # FPS overlay
            now     = time.time()
            inst    = 1.0 / max(1e-6, now - t_prev)
            fps_ema = 0.9 * fps_ema + 0.1 * inst
            t_prev  = now
            cv2.putText(vis, f"{fps_ema:.1f} fps",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2, cv2.LINE_AA)

            out_w, out_h = vis.shape[1], vis.shape[0]
            if writer is None and args.out:
                out_p = Path(args.out).expanduser().resolve()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_fps = args.fps if args.fps > 0 else (cap.get(cv2.CAP_PROP_FPS) or 30.0)
                writer = cv2.VideoWriter(str(out_p.with_suffix(".tmp.mp4")), fourcc, out_fps, (out_w, out_h))
            if writer:
                writer.write(vis)

            if not args.headless:
                cv2.imshow(window, vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if args.out and writer:
        tmp  = Path(args.out).with_suffix(".tmp.mp4")
        out  = Path(args.out).expanduser().resolve()
        print(f"[encode] → {out}")
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(tmp),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out)],
            capture_output=True, check=False,
        )
        tmp.unlink(missing_ok=True)
        print(f"[done] {out}")

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--cam",   type=int,  default=None)
    src.add_argument("--video", type=Path, default=None)
    ap.add_argument("--model",  type=Path, default=Path("yolo11n.pt"))
    ap.add_argument("--conf",   type=float, default=0.20)
    ap.add_argument("--iou",    type=float, default=0.45)
    ap.add_argument("--imgsz",  type=int,   default=640)
    ap.add_argument("--fov",    type=float, default=70.0,
                    help="Camera horizontal FOV in degrees (default 70).")
    ap.add_argument("--out",    type=Path, default=None)
    ap.add_argument("--fps",    type=float, default=0.0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--bev", action="store_true",
                    help="Show side-by-side bird's-eye view.")
    ap.add_argument("--classes", type=int, nargs="+", default=[0, 2],
                    help="COCO class IDs to detect (default: 0=person, 2=car).")
    args = ap.parse_args()

    model_path = args.model.expanduser().resolve()
    print(f"[yolo] loading {model_path}")
    model = YOLO(str(model_path))

    if args.video is not None:
        cap = cv2.VideoCapture(str(args.video.expanduser().resolve()))
    else:
        cam = 0 if args.cam is None else args.cam
        cap = cv2.VideoCapture(cam)

    if not cap.isOpened():
        print("ERROR: could not open video source", file=sys.stderr)
        return 1

    return run_loop(args, model, cap)


if __name__ == "__main__":
    sys.exit(main())
