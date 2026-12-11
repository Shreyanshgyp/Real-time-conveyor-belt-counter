"""
Real-time conveyor counter: object count, per-object speed, belt speed.

Pipeline (all time comes from frame timestamps, never an assumed FPS)
  1. BELT SPEED   global motion of the belt texture (phase correlation between
                  consecutive frames). Works with an empty belt, and detects STOP.
  2. SEGMENTATION "what is not belt?"  The belt colour model is re-measured EVERY frame
                  from reference lanes at the belt edges -> immune to slow light drift,
                  sudden shadows, auto-exposure. Hysteresis threshold for low-contrast items.
  3. SPLITTING    touching objects are cut along seams (internal edges that span the blob),
                  else concavity->watershed, else (last resort) area / typical-area.
  4. TRACKING     Hungarian matching on positions PREDICTED BY THE BELT MOTION, so tracks
                  survive speed changes and stops.
  5. COUNT        once per track, when it crosses the counting line. Independent "flux"
                  estimate (foreground area crossing the line / typical object area) is a
                  sanity check that does not care whether blobs merged.
  6. OBJECT SPEED slope of a short least-squares fit to the track's (time, x).
Segmentation + splitting run at half resolution (DS) for speed.
"""
import argparse, csv, time
from collections import deque
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

DS = 0.5          # processing scale for segmentation/splitting


# --------------------------------------------------------------------------- belt speed
class BeltMotion:
    def __init__(self, roi, scale=0.5):
        x0, y0, x1, y1 = roi
        self.roi, self.scale = roi, scale
        self.win = cv2.createHanningWindow((int((x1 - x0) * scale), int((y1 - y0) * scale)), cv2.CV_32F)
        self.prev = self.t_prev = None
        self.hist = deque(maxlen=5)
        self.v = 0.0          # smoothed px/s, positive = rightwards
        self.pos = 0.0        # integrated belt displacement, px

    def update(self, gray, t):
        x0, y0, x1, y1 = self.roi
        g = cv2.resize(gray[y0:y1, x0:x1], None, fx=self.scale, fy=self.scale,
                       interpolation=cv2.INTER_AREA).astype(np.float32)
        g = (g - g.mean()) / (g.std() + 1e-3)               # light-invariant
        if self.prev is not None and t > self.t_prev:
            (dx, _), resp = cv2.phaseCorrelate(self.prev, g, self.win)
            dt = t - self.t_prev
            inst = dx / self.scale / dt if resp >= 0.05 else self.v   # featureless -> hold
            self.hist.append(inst)
            self.v = 0.6 * self.v + 0.4 * float(np.median(self.hist))
            self.pos += self.v * dt
        self.prev, self.t_prev = g, t
        return self.v


# --------------------------------------------------------------------------- segmentation
class Segmenter:
    def __init__(self, roi, lane_frac=0.12, k=3.5, edge_thr=1.6):
        self.roi, self.k, self.edge_thr, self.lane_frac = roi, k, edge_thr, lane_frac
        self.lane = None
        self.mu = self.sd = None
        self.edge = None
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def __call__(self, frame):
        x0, y0, x1, y1 = self.roi
        small = cv2.resize(frame[y0:y1, x0:x1], None, fx=DS, fy=DS, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(cv2.GaussianBlur(small, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        if self.lane is None:
            self.lane = np.zeros(lab.shape[:2], bool)
            lh = max(3, int(lab.shape[0] * self.lane_frac))
            self.lane[:lh] = self.lane[-lh:] = True
        ref = lab[self.lane]
        mu = np.median(ref, 0)
        sd = np.maximum(1.4826 * np.median(np.abs(ref - mu), 0), 2.5)
        if self.mu is None:
            self.mu, self.sd = mu, sd
        else:                                              # fast enough to follow shadows
            self.mu = 0.5 * self.mu + 0.5 * mu
            self.sd = 0.9 * self.sd + 0.1 * sd
        gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3)
        self.edge = ((np.sqrt(gx * gx + gy * gy) / (4 * self.sd)).max(2) > self.edge_thr).astype(np.uint8)
        d = np.sqrt((((lab - self.mu) / self.sd) ** 2).sum(2))
        strong = d > self.k * 1.5
        weak = (d > self.k * 0.8).astype(np.uint8)
        n, cc = cv2.connectedComponents(weak, connectivity=8)       # hysteresis
        good = np.zeros(n, bool)
        good[np.unique(cc[strong])] = True
        good[0] = False
        mask = good[cc].astype(np.uint8) * 255
        mask[self.lane] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(mask, cnts, -1, 255, -1)                   # fill holes (labels, glare)
        return mask


class Splitter:
    """binary mask (half-res) -> list of (cx, cy, area, (bx, by, bw, bh)) in half-res px"""
    def __init__(self, min_area=150):
        self.min_area = min_area
        self.areas = deque(maxlen=60)
        self.unit = None
        self.k_seed = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _learn(self, area, solidity, inside):
        if inside and solidity > 0.95 and (self.unit is None or 0.55 < area / self.unit < 1.45):
            self.areas.append(area)
            self.unit = float(np.median(self.areas))

    def __call__(self, mask, edge):
        dets = []
        n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.min_area:
                continue
            comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)       # crop only
            ed = edge[y:y + h, x:x + w]
            cnt = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
            solidity = area / (cv2.contourArea(cv2.convexHull(cnt)) + 1e-6)
            inside = x > 1 and (x + w) < mask.shape[1] - 1
            parts = self._seam_split(comp, ed)
            if not parts and solidity < 0.93:
                parts = self._watershed(comp)
            if not parts:
                k = 1
                if self.unit and inside and area > 2.3 * self.unit:
                    k = int(round(area / self.unit))
                if k > 1:                                              # last resort: slice along belt
                    for j in range(k):
                        xs, xe = j * w // k, (j + 1) * w // k
                        mo = cv2.moments(comp[:, xs:xe], True)
                        if mo["m00"] > 0:
                            parts.append((mo["m10"] / mo["m00"] + xs, mo["m01"] / mo["m00"], mo["m00"], (xs, 0, xe - xs, h)))
                else:
                    self._learn(area, solidity, inside)
                    parts = [(cents[i][0] - x, cents[i][1] - y, area, (0, 0, w, h))]
            for cx, cy, a, (bx, by, bw, bh) in parts:
                dets.append((cx + x, cy + y, a, (bx + x, by + y, bw, bh)))
        return dets

    def _seam_split(self, comp, ed):
        """Cut along internal edges. Only seams that fully separate the blob give >1 seed,
        so labels/tape/texture on ONE object do not split it."""
        core = cv2.erode(comp, self.k_seed)
        seeds = core & (1 - cv2.dilate(ed, np.ones((3, 3), np.uint8)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(seeds, connectivity=4)
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 120]
        if len(keep) < 2:
            return []
        parts = []
        for i in keep:
            sub = cv2.dilate((lab == i).astype(np.uint8), np.ones((5, 5), np.uint8)) & comp
            mo = cv2.moments(sub, True)
            parts.append((mo["m10"] / mo["m00"], mo["m01"] / mo["m00"], mo["m00"], cv2.boundingRect(sub)))
        return parts

    def _watershed(self, comp):
        pad = cv2.copyMakeBorder(comp, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
        dist = cv2.distanceTransform(pad, cv2.DIST_L2, 5)
        peaks = (dist > 0.6 * dist.max()).astype(np.uint8)
        m, markers = cv2.connectedComponents(peaks)
        if m <= 2:
            return []
        markers = markers + 1
        markers[(pad > 0) & (peaks == 0)] = 0
        markers[pad == 0] = 1
        ws = cv2.watershed(cv2.cvtColor(pad * 255, cv2.COLOR_GRAY2BGR), markers.astype(np.int32))[2:-2, 2:-2]
        parts = []
        for k in range(2, m + 1):
            sub = (ws == k).astype(np.uint8)
            mo = cv2.moments(sub, True)
            if mo["m00"] > self.min_area * 0.5:
                parts.append((mo["m10"] / mo["m00"], mo["m01"] / mo["m00"], mo["m00"], cv2.boundingRect(sub)))
        return parts if len(parts) > 1 else []


# --------------------------------------------------------------------------- tracking
class Track:
    _id = 0

    def __init__(self, det, t, belt_pos, partial):
        Track._id += 1
        self.id = Track._id
        self.x, self.y, self.bbox = det[0], det[1], det[3]
        self.belt_pos, self.prev_x = belt_pos, det[0]
        self.pts = deque(maxlen=14)
        if not partial:
            self.pts.append((t, self.x))
        self.hits, self.missed, self.counted, self.speed_px = 1, 0, False, None

    def predict(self, belt_pos):
        return self.x + (belt_pos - self.belt_pos), self.y       # move WITH the belt

    def update(self, det, t, belt_pos, partial):
        self.prev_x = self.x
        self.x, self.y, self.bbox = det[0], det[1], det[3]
        self.belt_pos, self.hits, self.missed = belt_pos, self.hits + 1, 0
        if not partial:                       # centroid of a half-visible object is biased
            self.pts.append((t, self.x))
        if len(self.pts) >= 6:
            ts, xs = np.array(self.pts).T
            if ts[-1] - ts[0] > 0.2:
                self.speed_px = float(np.polyfit(ts - ts[0], xs, 1)[0])


class Tracker:
    def __init__(self, gate=45, max_missed=12):
        self.tracks, self.gate, self.max_missed = [], gate, max_missed

    def step(self, dets, partial, t, belt_pos):
        preds = [tr.predict(belt_pos) for tr in self.tracks]
        mt, md = set(), set()
        if self.tracks and dets:
            cost = np.array([[np.hypot(p[0] - d[0], p[1] - d[1]) for d in dets] for p in preds])
            for r, c in zip(*linear_sum_assignment(cost)):
                if cost[r, c] < self.gate:
                    self.tracks[r].update(dets[c], t, belt_pos, partial[c])
                    mt.add(r); md.add(c)
        for r, tr in enumerate(self.tracks):
            if r not in mt:                   # coast with the belt (stopped belt -> stays put)
                tr.missed += 1
                tr.x, tr.y = preds[r]
                tr.belt_pos = belt_pos
        for c, d in enumerate(dets):
            if c not in md:
                self.tracks.append(Track(d, t, belt_pos, partial[c]))
        self.tracks = [tr for tr in self.tracks if tr.missed <= self.max_missed]
        return self.tracks


def overlap_small(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, min(a[2] * a[3], b[2] * b[3]))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="file path, RTSP url, or camera index")
    ap.add_argument("--out", default="annotated.mp4", help="annotated video ('' to disable)")
    ap.add_argument("--csv", default="results")
    ap.add_argument("--roi", type=int, nargs=4, default=[0, 140, 960, 440], metavar=("X0", "Y0", "X1", "Y1"),
                    help="belt region; objects must leave ~12%% of the belt height free at both edges")
    ap.add_argument("--line", type=float, default=0.7, help="counting line, fraction of ROI width")
    ap.add_argument("--px-per-cm", type=float, default=5.0, help="calibration at the belt plane")
    ap.add_argument("--rtl", action="store_true", help="belt moves right-to-left (mirror the frame)")
    ap.add_argument("--stop-cm-s", type=float, default=1.0)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    src = int(a.video) if a.video.isdigit() else a.video
    live = not isinstance(src, str) or a.video.startswith(("rtsp", "http"))
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    x0, y0, x1, y1 = a.roi
    line_x, ppc = int(x0 + a.line * (x1 - x0)), a.px_per_cm
    inv = 1 / DS

    motion, seg, split, trk = BeltMotion(a.roi), Segmenter(a.roi), Splitter(), Tracker()
    writer, count, flux_area = None, 0, 0.0
    events, perframe, last_txt = [], [], ""
    fi, t0 = 0, time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.rtl:
            frame = cv2.flip(frame, 1)
        t = (time.perf_counter() - t0) if live else fi / fps
        belt_v = motion.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), t)
        belt_cm = belt_v / ppc
        stopped = abs(belt_cm) < a.stop_cm_s

        mask = seg(frame)
        dets, partial = [], []
        for cx, cy, ar, (bx, by, bw, bh) in split(mask, seg.edge):
            dets.append((cx * inv + x0, cy * inv + y0, ar * inv * inv,
                         (int(bx * inv) + x0, int(by * inv) + y0, int(bw * inv), int(bh * inv))))
            partial.append(bx <= 1)
        tracks = trk.step(dets, partial, t, motion.pos)

        for tr in tracks:
            if tr.hits >= 4 and not tr.counted and tr.prev_x < line_x <= tr.x:
                tr.counted = True
                if any(o is not tr and o.counted and overlap_small(o.bbox, tr.bbox) > 0.5 for o in tracks):
                    continue                              # fragment of an already counted object
                count += 1
                sp = tr.speed_px / ppc if tr.speed_px is not None else float("nan")
                events.append((count, tr.id, round(t, 3), round(sp, 2)))
                last_txt = f"#{count}: {sp:.0f} cm/s"

        # independent flux estimate across the line (cross-check)
        cx_ = int((line_x - x0) * DS)
        col = mask[:, max(0, cx_ - 1):cx_ + 2].mean(axis=1) > 127
        if belt_v > 0 and split.unit:
            flux_area += (col.sum() * inv) * (belt_v / fps) * inv * inv * DS * DS * 1.0
        flux = flux_area / (split.unit * inv * inv) if split.unit else 0.0
        perframe.append((fi, round(t, 3), round(belt_cm, 2), count, round(flux, 1)))

        if a.out or a.show:
            vis = frame
            m_full = cv2.resize(mask, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0
            roi_v = vis[y0:y1, x0:x1]
            roi_v[m_full] = (0.65 * roi_v[m_full] + 0.35 * np.array((0, 255, 0))).astype(np.uint8)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 200, 0), 1)
            cv2.line(vis, (line_x, y0), (line_x, y1), (0, 0, 255), 2)
            for tr in tracks:
                if tr.missed:
                    continue
                bx, by, bw, bh = tr.bbox
                colr = (0, 0, 255) if tr.counted else (255, 255, 0)
                cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), colr, 2)
                sp = f"{tr.speed_px / ppc:.0f}cm/s" if tr.speed_px is not None else "..."
                cv2.putText(vis, f"id{tr.id} {sp}", (bx, by - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colr, 1, cv2.LINE_AA)
            cv2.rectangle(vis, (0, 0), (440, 62), (0, 0, 0), -1)
            lines = [f"COUNT: {count}    (flux check: {flux:.0f})",
                     f"BELT: {belt_cm:5.1f} cm/s   {'** STOPPED **' if stopped else 'running'}",
                     f"last {last_txt}    t={t:5.1f}s"]
            for i, s in enumerate(lines):
                cv2.putText(vis, s, (8, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (60, 60, 255) if (stopped and i == 1) else (255, 255, 255), 1, cv2.LINE_AA)
            if a.out:
                if writer is None:
                    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if a.show:
                cv2.imshow("belt", vis)
                if cv2.waitKey(1) == 27:
                    break
        fi += 1

    cap.release()
    if writer:
        writer.release()
    el = time.perf_counter() - t0
    with open(a.csv + "_objects.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["n", "track_id", "t_s", "speed_cm_s"]); w.writerows(events)
    with open(a.csv + "_belt.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["frame", "t_s", "belt_cm_s", "count", "flux_count"]); w.writerows(perframe)
    print(f"frames={fi}  processing speed={fi / el:.0f} fps  final count={count}  flux={flux:.1f}")


if __name__ == "__main__":
    main()
