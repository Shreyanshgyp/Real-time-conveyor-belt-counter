"""
Synthetic conveyor-belt "CCTV" generator + ground truth.

Reproduces what really happens on a line:
  * objects with random sizes/colours, touching or overlapping-gap spacing
  * belt that speeds up, slows down, STOPS for ~8 s, then restarts
  * drifting light + a sudden shadow (someone walks past) + sensor noise
  * one or two objects that slide slightly slower than the belt

Output: <out>.mp4 (raw frames) and <out>_gt.json (ground truth).
"""
import argparse, json
import cv2
import numpy as np

W, H, FPS = 960, 540, 30
BELT_Y0, BELT_Y1 = 140, 440
LINE_X = 672                      # ground-truth counting line (70 % of width)
PX_PER_CM = 5.0

KNOTS_T = [0, 12, 18, 25, 28, 36, 39, 60, 65, 70]
KNOTS_V = [180, 180, 90, 90, 0, 0, 240, 240, 150, 150]   # px/s

COLORS = [(70, 110, 150), (60, 60, 190), (180, 90, 40), (60, 150, 70),
          (200, 200, 205), (40, 170, 210), (90, 90, 95), (150, 70, 150)]


def belt_speed(t):
    return float(np.interp(t, KNOTS_T, KNOTS_V))


def make_belt_texture(rng):
    tile = rng.normal(0, 1, (BELT_Y1 - BELT_Y0, W)).astype(np.float32)
    tile = cv2.GaussianBlur(tile, (0, 0), 1.6) * 28
    for x in range(0, W, 48):                       # belt ribs
        tile[:, x:x + 3] -= 14
    # a few scuffs so phase-correlation has features
    for _ in range(80):
        cx, cy = rng.integers(0, W), rng.integers(0, tile.shape[0])
        cv2.circle(tile, (int(cx), int(cy)), int(rng.integers(2, 6)), float(rng.normal(0, 12)), -1)
    return tile


def gen_objects(rng, total_dist):
    objs, offset = [], 0.0
    prev_gap = 0
    while offset < total_dist + 300:
        w, h = int(rng.integers(50, 95)), int(rng.integers(50, 90))
        r = rng.random()
        gap = 0 if r < 0.25 else (int(rng.integers(3, 12)) if r < 0.4 else int(rng.integers(40, 260)))
        offset += gap + w
        objs.append(dict(x=-offset + w / 2, w=w, h=h, gap_before=gap, gap_after=None,
                         y=int(rng.integers(225, 355)), color=COLORS[int(rng.integers(len(COLORS)))],
                         round=bool(rng.random() < 0.2), slip=1.0, counted=False, id=len(objs)))
        if len(objs) > 1:
            objs[-2]["gap_after"] = gap
    # a couple of objects slide on the belt (only if well separated)
    for o in objs[1:-1]:
        if o["gap_before"] > 150 and (o["gap_after"] or 0) > 150 and rng.random() < 0.3:
            o["slip"] = 0.9
    return objs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="belt_demo")
    ap.add_argument("--seconds", type=float, default=70)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    n = int(a.seconds * FPS)
    dt = 1 / FPS
    ts = np.arange(n) * dt
    total_dist = sum(belt_speed(t) * dt for t in ts)
    tex = make_belt_texture(rng)
    objs = gen_objects(rng, total_dist)

    # static background (floor + rails)
    bg = np.full((H, W, 3), (62, 60, 58), np.uint8)
    bg[:BELT_Y0] = (150, 150, 155)
    bg[BELT_Y1:] = (140, 140, 145)
    cv2.line(bg, (0, BELT_Y0 - 3), (W, BELT_Y0 - 3), (90, 90, 95), 6)
    cv2.line(bg, (0, BELT_Y1 + 3), (W, BELT_Y1 + 3), (90, 90, 95), 6)
    bg = (bg.astype(np.float32) + rng.normal(0, 2, bg.shape)).clip(0, 255).astype(np.uint8)

    vw = cv2.VideoWriter(a.out + "_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    belt_pos, gt_belt, gt_events = 0.0, [], []
    base = np.array((112, 114, 110), np.float32)

    for i, t in enumerate(ts):
        v = belt_speed(t)
        dx = v * dt
        belt_pos += dx
        M = np.float32([[1, 0, belt_pos % W], [0, 1, 0]])
        shifted = cv2.warpAffine(tex, M, (W, tex.shape[0]), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_WRAP)
        frame = bg.astype(np.float32)
        frame[BELT_Y0:BELT_Y1] = base + shifted[..., None]

        shadow = np.zeros((H, W), np.float32)
        for o in objs:
            m = 0.9 if (o["slip"] < 1 and o["x"] > 50) else 1.0
            prev_x = o["x"]
            o["x"] += dx * (o["slip"] if o["x"] > 50 else 1.0)
            if not o["counted"] and prev_x < LINE_X <= o["x"]:
                o["counted"] = True
                gt_events.append(dict(t=float(t), id=o["id"],
                                      speed_cm_s=float(v * (o["slip"] if prev_x > 50 else 1.0) / PX_PER_CM)))
            if o["x"] + o["w"] < -5 or o["x"] - o["w"] > W + 5:
                continue
            x0, x1 = int(o["x"] - o["w"] / 2), int(o["x"] + o["w"] / 2)
            y0, y1 = int(o["y"] - o["h"] / 2), int(o["y"] + o["h"] / 2)
            if o["round"]:
                cv2.ellipse(shadow, (int(o["x"]) + 6, o["y"] + 8), (o["w"] // 2, o["h"] // 2), 0, 0, 360, 1, -1)
            else:
                cv2.rectangle(shadow, (x0 + 6, y0 + 8), (x1 + 6, y1 + 8), 1, -1)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 5)
        frame[BELT_Y0:BELT_Y1] *= (1 - 0.12 * shadow[BELT_Y0:BELT_Y1])[..., None]

        for o in objs:
            if o["x"] + o["w"] < -5 or o["x"] - o["w"] > W + 5:
                continue
            x0, x1 = int(o["x"] - o["w"] / 2), int(o["x"] + o["w"] / 2)
            y0, y1 = int(o["y"] - o["h"] / 2), int(o["y"] + o["h"] / 2)
            col = tuple(int(c) for c in o["color"])
            if o["round"]:
                cv2.ellipse(frame, (int(o["x"]), o["y"]), (o["w"] // 2, o["h"] // 2), 0, 0, 360, col, -1)
                cv2.ellipse(frame, (int(o["x"]), o["y"]), (o["w"] // 2, o["h"] // 2), 0, 0, 360,
                            tuple(int(c * 0.6) for c in col), 2)
            else:
                cv2.rectangle(frame, (x0, y0), (x1, y1), col, -1)
                cv2.rectangle(frame, (x0, y0), (x1, y1), tuple(int(c * 0.6) for c in col), 2)

        # lighting: slow drift, sudden shadow 45-47 s, flicker, noise
        gain = 1 + 0.10 * np.sin(2 * np.pi * t / 20)
        if 44 < t < 56:
            gain *= 1 - 0.35 * np.clip(min(t - 44, 56 - t, 1.5) / 1.5, 0, 1)
        gain *= 1 + rng.normal(0, 0.01)
        frame = frame * gain + rng.normal(0, 3, frame.shape)
        vw.write(frame.clip(0, 255).astype(np.uint8))
        gt_belt.append(v / PX_PER_CM)

    vw.release()
    json.dump(dict(fps=FPS, px_per_cm=PX_PER_CM, line_x=LINE_X, total=len(gt_events),
                   belt_cm_s=gt_belt, events=gt_events), open(a.out + "_gt.json", "w"))
    print(f"wrote {a.out}_raw.mp4  frames={n}  true count={len(gt_events)}")


if __name__ == "__main__":
    main()
