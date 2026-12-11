"""
Real-time conveyor counter: object count, per-object speed, belt speed.

Design in one paragraph
-----------------------
The belt moves, so classic background subtraction fails. Instead:
  1. BELT SPEED  = global motion of the belt texture (phase correlation between
     consecutive frames). Independent of objects, so it still works with no objects
     on the belt, and tells us instantly when the belt STOPS.
  2. SEGMENTATION = "what is not belt?" The belt colour model is re-measured every
     frame from reference lanes at the belt edges, so slow light drift, sudden
     shadows and auto-exposure do not break it. Touching objects are split
     (concavity -> watershed; flat merged blobs -> area / typical-object-area).
  3. TRACKING = Hungarian matching against positions PREDICTED BY THE BELT MOTION
     (not by constant pixel velocity), so tracks survive speed changes and stops.
  4. COUNT = a track is counted once when it crosses the counting line. A second,
     independent "flux" estimate (foreground area flowing through the line / typical
     object area) is shown as a sanity check: it does not care whether blobs merged.
  5. OBJECT SPEED = slope of a short least-squares fit to the track's (time, x).
Time always comes from frame timestamps, never an assumed FPS.
"""
import argparse, csv, time
from collections import deque
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


# --------------------------------------------------------------------------- belt speed
class BeltMotion:
    def __init__(self, roi, scale=0.5):
        x0, y0, x1, y1 = roi
        self.roi, self.scale = roi, scale
        w, h = int((x1 - x0) * scale), int((y1 - y0) * scale)
        self.win = cv2.createHanningWindow((w, h), cv2.CV_32F)
        self.prev, self.t_prev = None, None
        self.hist = deque(maxlen=5)
        self.v = 0.0                 # smoothed px/s (positive = rightwards)
        self.resp = 0.0
        self.pos = 0.0               # integrated belt displacement in px (since start)

    def update(self, gray, t):
        x0, y0, x1, y1 = self.roi
        g = cv2.resize(gray[y0:y1, x0:x1], None, fx=self.scale, fy=self.scale,
                       interpolation=cv2.INTER_AREA).astype(np.float32)
        g = (g - g.mean()) / (g.std() + 1e-3)          # light-invariant
        if self.prev is not None and t > self.t_prev:
            (dx, dy), self.resp = cv2.phaseCorrelate(self.prev, g, self.win)
            dt = t - self.t_prev
            inst = dx / self.scale / dt
            if self.resp < 0.05:                       # texture unreliable -> keep last
                inst = self.v
            self.hist.append(inst)
            med = float(np.median(self.hist))
            self.v = 0.6 * self.v + 0.4 * med
            self.pos += self.v * dt
        self.prev, self.t_prev = g, t
        return self.v


# --------------------------------------------------------------------------- segmentation
class Segmenter:
    def __init__(self, roi, lane_frac=0.12, k=3.5, edge_thr=1.6):
        self.roi, self.k, self.edge_thr = roi, k, edge_thr
        self.edge = None
        x0, y0, x1, y1 = roi
        self.lane = np.zeros((y1 - y0, x1 - x0), bool)
        lh = max(4, int((y1 - y0) * lane_frac))
        self.lane[:lh] = True
        self.lane[-lh:] = True
        self.mu = self.sd = None
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def __call__(self, frame):
        x0, y0, x1, y1 = self.roi
        lab = cv2.cvtColor(cv2.GaussianBlur(frame[y0:y1, x0:x1], (7, 7), 0),
                           cv2.COLOR_BGR2LAB).astype(np.float32)
        ref = lab[self.lane]
        mu = np.median(ref, 0)
        sd = np.maximum(1.4826 * np.median(np.abs(ref - mu), 0), 2.5)
        if self.mu is None:
            self.mu, self.sd = mu, sd
        else:                                          # EMA: fast enough for shadows
            self.mu = 0.5 * self.mu + 0.5 * mu
            self.sd = 0.9 * self.sd + 0.1 * sd
        gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3)
        g = (np.sqrt(gx ** 2 + gy ** 2) / (4 * self.sd)).max(2)
        self.edge = (g > self.edge_thr).astype(np.uint8)
        d = np.sqrt((((lab - self.mu) / self.sd) ** 2).sum(2))
        strong = (d > self.k * 1.5).astype(np.uint8)
        weak = (d > self.k * 0.8).astype(np.uint8)
        # hysteresis: keep weak regions only if they contain strong pixels
        n, lab = cv2.connectedComponents(weak, connectivity=8)
        good = np.zeros(n, bool)
        good[np.unique(lab[strong > 0])] = True
        good[0] = False
        mask = good[lab].astype(np.uint8) * 255
        mask[self.lane] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(mask, cnts, -1, 255, -1)      # fill holes (printed labels, glare)
        return mask


class Splitter:
    """Turns a binary mask into one detection per object, splitting touching ones."""
    def __init__(self, min_area=600):
        self.min_area = min_area
        self.areas = deque(maxlen=60)       # areas of 'clean' single objects
        self.unit = None

    def _update_unit(self, area, solidity, inside=True):
        if inside and solidity > 0.95:
            if self.unit is None or 0.55 < area / self.unit < 1.45:
                self.areas.append(area)
                self.unit = float(np.median(self.areas))
            elif self.unit is None:
                self.areas.append(area)

    def __call__(self, mask, edge=None):
        dets = []
        n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.min_area:
                continue
            comp = (lab == i).astype(np.uint8)
            cnt = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
            hull = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
            solidity = area / hull
            parts = self._seam_split(comp, edge) if edge is not None else []
            inside = x > 2 and (x + w) < mask.shape[1] - 2
            if not parts and solidity < 0.93:         # concave neck -> watershed split
                parts = self._watershed(comp, x, y, w, h)
            if not parts:
                if self.unit is None:
                    self._update_unit(area, solidity, inside)
                k = 1
                if self.unit and inside and area > 2.3 * self.unit:
                    k = int(round(area / self.unit))
                if k > 1:                             # flat merged blob: slice along belt
                    for j in range(k):
                        xs, xe = x + j * w // k, x + (j + 1) * w // k
                        sub = comp[y:y + h, xs:xe]
                        m = cv2.moments(sub, True)
                        if m["m00"] > 0:
                            parts.append((xs + m["m10"] / m["m00"], y + m["m01"] / m["m00"],
                                          m["m00"], (xs, y, xe - xs, h)))
                else:
                    self._update_unit(area, solidity, inside)
                    parts = [(cents[i][0], cents[i][1], area, (x, y, w, h))]
            dets.extend(parts)
        return dets

    def _seam_split(self, comp, edge):
        """Cut the blob along internal edge lines (seams between touching objects).
        Only seams that fully separate the blob yield >1 seed, so printed labels,
        tape and texture on a single object do not cause splits."""
        core = cv2.erode(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        seam = cv2.dilate(edge, np.ones((3, 3), np.uint8))
        seeds = core & (1 - seam)
        n, lab, st, ce = cv2.connectedComponentsWithStats(seeds, connectivity=4)
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 500]
        if len(keep) < 2:
            return []
        parts = []
        for i in keep:
            sub = cv2.dilate((lab == i).astype(np.uint8), np.ones((9, 9), np.uint8)) & comp
            mo = cv2.moments(sub, True)
            bx, by, bw, bh = cv2.boundingRect(sub)
            parts.append((mo["m10"] / mo["m00"], mo["m01"] / mo["m00"], mo["m00"], (bx, by, bw, bh)))
        return parts

    def _watershed(self, comp, x, y, w, h):
        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
        peaks = (dist > 0.6 * dist.max()).astype(np.uint8)
        m, markers = cv2.connectedComponents(peaks)
        if m <= 2:
            return []
        markers = markers + 1
        markers[(comp > 0) & (peaks == 0)] = 0
        markers[comp == 0] = 1
        ws = cv2.watershed(cv2.cvtColor(comp * 255, cv2.COLOR_GRAY2BGR), markers.astype(np.int32))
        parts = []
        for k in range(2, m + 1):
            sub = (ws == k).astype(np.uint8)
            mo = cv2.moments(sub, True)
            if mo["m00"] > self.min_area * 0.5:
                bx, by, bw, bh = cv2.boundingRect(sub)
                parts.append((mo["m10"] / mo["m00"], mo["m01"] / mo["m00"], mo["m00"], (bx, by, bw, bh)))
        return parts if len(parts) > 1 else []


# --------------------------------------------------------------------------- tracking
class Track:
    _id = 0

    def __init__(self, det, t, belt_pos, partial):
        Track._id += 1
        self.id = Track._id
        self.x, self.y = det[0], det[1]
        self.bbox = det[3]
        self.belt_pos = belt_pos
        self.pts = deque(maxlen=14)
        if not partial:
            self.pts.append((t, self.x))
        self.hits, self.missed = 1, 0
        self.counted, self.speed_px = False, None
        self.prev_x = self.x

    def predict(self, belt_pos):
        return self.x + (belt_pos - self.belt_pos), self.y

    def update(self, det, t, belt_pos, partial):
        self.prev_x = self.x
        self.x, self.y, self.bbox = det[0], det[1], det[3]
        self.belt_pos = belt_pos
        self.hits += 1
        self.missed = 0
        if not partial:
            self.pts.append((t, self.x))
        if len(self.pts) >= 6:
            ts, xs = np.array(self.pts).T
            if ts[-1] - ts[0] > 0.2:
                self.speed_px = float(np.polyfit(ts - ts[0], xs, 1)[0])


class Tracker:
    def __init__(self, gate=45, max_missed=12):
        self.tracks, self.gate, self.max_missed = [], gate, max_missed

    def step(self, dets, t, belt_pos, roi_x0):
        partial = [d[3][0] <= 1 for d in dets]       # touches left ROI edge: still entering
        preds = [tr.predict(belt_pos) for tr in self.tracks]
        matched_t, matched_d = set(), set()
        if self.tracks and dets:
            cost = np.array([[np.hypot(p[0] - d[0], p[1] - d[1]) for d in dets] for p in preds])
            for r, c in zip(*linear_sum_assignment(cost)):
                if cost[r, c] < self.gate:
                    self.tracks[r].update(dets[c], t, belt_pos, partial[c])
                    matched_t.add(r); matched_d.add(c)
        for r, tr in enumerate(self.tracks):
            if r not in matched_t:
                tr.missed += 1
                tr.x, tr.y = preds[r]                # coast with the belt
                tr.belt_pos = belt_pos
        for c, d in enumerate(dets):
            if c not in matched_d:
                self.tracks.append(Track(d, t, belt_pos, partial[c]))
        self.tracks = [tr for tr in self.tracks if tr.missed <= self.max_missed]
        return self.tracks


def overlap_small(a, b):
    """intersection / area of the smaller box"""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, min(a[2] * a[3], b[2] * b[3]))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="file path or camera index (e.g. 0)")
    ap.add_argument("--out", default="annotated.mp4")
    ap.add_argument("--csv", default="results")
    ap.add_argument("--roi", type=int, nargs=4, default=[0, 140, 960, 440], metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--line", type=float, default=0.7, help="counting line, fraction of ROI width")
    ap.add_argument("--px-per-cm", type=float, default=5.0, help="calibration (px per cm at belt plane)")
    ap.add_argument("--rtl", action="store_true", help="belt moves right-to-left (frame is mirrored)")
    ap.add_argument("--stop-cm-s", type=float, default=1.0)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    src = int(a.video) if a.video.isdigit() else a.video
    live = isinstance(src, int)
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    x0, y0, x1, y1 = a.roi
    line_x = int(x0 + a.line * (x1 - x0))
    ppc = a.px_per_cm

    motion, seg, split, trk = BeltMotion(a.roi), Segmenter(a.roi), Splitter(), Tracker()
    writer = None
    count, flux_area, t0 = 0, 0.0, time.perf_counter()
    events, perframe = [], []
    last_speed_txt = ""
    fi, proc_t = 0, time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.rtl:
            frame = cv2.flip(frame, 1)
        t = (time.perf_counter() - t0) if live else fi / fps
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        belt_v = motion.update(gray, t)
        belt_cm = belt_v / ppc
        stopped = abs(belt_cm) < a.stop_cm_s

        mask = seg(frame)
        dets = [(d[0] + x0, d[1] + y0, d[2], (d[3][0] + x0, d[3][1] + y0, d[3][2], d[3][3])) for d in split(mask, seg.edge)]
        # tracker works in absolute x/y; bbox x is kept ROI-relative (for the 'partial' test)
        dets_p = [(d[0], d[1], d[2], (d[3][0] - x0, d[3][1], d[3][2], d[3][3])) for d in dets]
        tracks = trk.step(dets_p, t, motion.pos, x0)

        # ---- counting
        for tr in tracks:
            if tr.hits >= 4 and not tr.counted and tr.prev_x < line_x <= tr.x:
                tr.counted = True
                if any(o is not tr and o.counted and overlap_small(o.bbox, tr.bbox) > 0.5 for o in tracks):
                    continue                      # fragment of an object already counted
                count += 1
                sp = tr.speed_px / ppc if tr.speed_px is not None else float("nan")
                events.append((count, tr.id, round(t, 3), round(sp, 2)))
                last_speed_txt = f"#{count}: {sp:.0f} cm/s"
        # flux cross-check
        col = mask[:, max(0, line_x - x0 - 2):line_x - x0 + 3].mean(axis=1) > 127
        if belt_v > 0 and split.unit:
            flux_area += col.sum() * (motion.v / fps if not live else motion.v * 0.033)
        flux_cnt = flux_area / split.unit if split.unit else 0.0

        perframe.append((fi, round(t, 3), round(belt_cm, 2), count, round(flux_cnt, 1)))

        # ---- draw
        vis = frame
        ov = vis[y0:y1, x0:x1].copy()
        ov[mask > 0] = (0.6 * ov[mask > 0] + 0.4 * np.array((0, 255, 0))).astype(np.uint8)
        vis[y0:y1, x0:x1] = ov
        cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 200, 0), 1)
        cv2.line(vis, (line_x, y0), (line_x, y1), (0, 0, 255), 2)
        for tr in tracks:
            if tr.missed:
                continue
            bx, by, bw, bh = tr.bbox
            bx += x0
            colr = (0, 0, 255) if tr.counted else (255, 255, 0)
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), colr, 2)
            sp = f"{tr.speed_px / ppc:.0f}cm/s" if tr.speed_px is not None else "..."
            cv2.putText(vis, f"id{tr.id} {sp}", (bx, by - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colr, 1, cv2.LINE_AA)
        panel = [f"COUNT: {count}   (flux check: {flux_cnt:.0f})",
                 f"BELT: {belt_cm:5.1f} cm/s  {'** STOPPED **' if stopped else 'running'}",
                 f"last: {last_speed_txt}   t={t:5.1f}s"]
        cv2.rectangle(vis, (0, 0), (430, 62), (0, 0, 0), -1)
        for i, s in enumerate(panel):
            cv2.putText(vis, s, (8, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 255) if (stopped and i == 1) else (255, 255, 255), 1, cv2.LINE_AA)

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
    elapsed = time.perf_counter() - proc_t
    with open(a.csv + "_objects.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["n", "track_id", "t_s", "speed_cm_s"]); w.writerows(events)
    with open(a.csv + "_belt.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["frame", "t_s", "belt_cm_s", "count", "flux_count"]); w.writerows(perframe)
    print(f"frames={fi}  processing speed={fi / elapsed:.0f} fps  final count={count}  flux={flux_cnt:.1f}")


if __name__ == "__main__":
    main()
