"""Creative project 2 -- Hand to Particle Universe.

Eighteen thousand particles orbit a drifting core. Your hands bend the forces
acting on them, and the field settles back once you stop.

    python c02_particle_universe/particle_universe.py
    python c02_particle_universe/particle_universe.py --demo 900

    open palm ...... push particles away
    fist ........... drag everything toward your hand
    pinch / peace .. stir them into a vortex
    two hands ...... two centres of influence at once

Colour comes from speed rather than being chosen: slow particles sit dark at
the edges, anything you whip up turns bright. The picture is showing you the
physics.

Keys:  q / ESC quit  |  s save PNG  |  b burst  |  r reset  |  p palette
       |  h hide overlay  |  d debug

Saved pictures land in the `c02_particle_universe/output` folder.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from universe import PALETTE_NAMES, Universe, force_for  # noqa: E402

from common import gestures as G  # noqa: E402
from common.camera import CameraStream  # noqa: E402
from common.filters import OneEuro  # noqa: E402
from common.hands import HandTracker  # noqa: E402
from common.hud import (FpsMeter, GREEN, GREY, WHITE, lines, panel, save_shot, status_bar,  # noqa: E402
                        text)

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="A particle universe you can stir")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--particles", type=int, default=18000)
    ap.add_argument("--palette", default="nebula", choices=PALETTE_NAMES)
    ap.add_argument("--every", type=int, default=2, metavar="N",
                    help="track hands every Nth frame; physics runs every frame")
    ap.add_argument("--demo", type=int, default=0, metavar="FRAMES")
    ap.add_argument("--out", help="where the demo PNG goes")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--selftest", type=int, default=0, metavar="N")
    ap.add_argument("--shot", metavar="PATH",
                    help="save one composed frame, overlay included, to PATH and exit")
    args = ap.parse_args(argv)
    # --shot reuses the selftest path, which builds exactly the frame imshow
    # would receive; 30 frames lets meters and state text settle first.
    if args.shot:
        args.selftest = args.selftest or 30
        if "camera" in vars(args):
            args.camera = -1     # synthetic backdrop: no webcam, nobody's room
    return args


def save(image, directory=OUTPUT_DIR) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / f"universe-{time.strftime('%Y%m%d-%H%M%S')}.png"
    cv2.imwrite(str(out), image)
    return out


def demo_hands(frame_index: int, width: int, height: int):
    """Two scripted hands circling the frame, cycling through the gestures."""
    t = frame_index / 60.0
    phase = int(t / 2.5) % 3
    gesture = ("pinch", "open_palm", "fist")[phase]

    left = np.array([width * (0.5 + 0.30 * np.cos(t * 0.8)),
                     height * (0.5 + 0.28 * np.sin(t * 0.8))], dtype=np.float32)
    right = np.array([width * (0.5 - 0.26 * np.cos(t * 1.1 + 1.0)),
                      height * (0.5 - 0.24 * np.sin(t * 1.1 + 1.0))], dtype=np.float32)
    return [(left, gesture), (right, "pinch" if phase != 2 else "fist")]


def run_demo(args) -> int:
    universe = Universe(args.width, args.height, count=args.particles,
                        palette=args.palette)
    dt = 1 / 60
    previous: dict[int, np.ndarray] = {}

    for index in range(args.demo):
        forces = []
        for slot, (point, gesture) in enumerate(demo_hands(index, args.width,
                                                           args.height)):
            last = previous.get(slot)
            speed = 0.0 if last is None else float(
                np.linalg.norm(point - last)) / args.width / dt
            previous[slot] = point
            forces.append(force_for(gesture, speed, 0.4, point))
        universe.step(forces, dt)

    image = universe.render()
    out = Path(args.out) if args.out else None
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), image)
        path = out
    else:
        path = save(image)
    print(f"rendered {args.demo} frames of {args.palette} -> {path}")
    print(f"mean particle speed {universe.mean_speed:.0f} px/s")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.demo:
        return run_demo(args)

    palette_index = PALETTE_NAMES.index(args.palette)
    show_overlay = True
    debug = args.debug
    fps_meter = FpsMeter()
    universe = None

    smooth = [OneEuro(min_cutoff=1.8, beta=0.03) for _ in range(4)]
    previous: dict[int, np.ndarray] = {}
    hands: list = []
    saved = ("", 0.0)
    last_time = time.time()

    with CameraStream(args.camera, args.width, args.height) as cam, \
            HandTracker(max_hands=2) as tracker:
        window = "Particle Universe"
        if not args.selftest:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1120, 630)

        rendered = 0
        while True:
            frame = cam.read()
            if frame is None:
                continue
            h, w = frame.shape[:2]
            if universe is None:
                universe = Universe(w, h, count=args.particles,
                                    palette=PALETTE_NAMES[palette_index])

            now = time.time()
            dt = min(0.05, max(1e-3, now - last_time))
            last_time = now
            fps = fps_meter.tick()

            if rendered % max(1, args.every) == 0:
                hands = tracker.process(frame)

            forces = []
            for slot, hand in enumerate(hands[:2]):
                raw = hand.center
                point = np.array([smooth[slot * 2](float(raw[0]), fps),
                                  smooth[slot * 2 + 1](float(raw[1]), fps)],
                                 dtype=np.float32)
                last = previous.get(slot)
                speed = 0.0 if last is None else float(
                    np.linalg.norm(point - last)) / w / dt
                previous[slot] = point
                forces.append(force_for(G.classify(hand), speed, hand.pinch(), point))
            if not hands:
                previous.clear()

            universe.step(forces, dt)
            art = universe.render()

            if show_overlay:
                for force in forces:
                    cv2.circle(art, (int(force.point[0]), int(force.point[1])),
                               int(force.radius * 0.25), (255, 255, 255), 1,
                               cv2.LINE_AA)
                panel(art, 0, 0, 300, 74, alpha=0.35)
                kinds = "  ".join(f.kind for f in forces) or "drifting"
                text(art, kinds.upper(), (16, 40), 0.8, WHITE, 2)
                text(art, f"{PALETTE_NAMES[palette_index]}   "
                          f"{args.particles:,} particles", (16, 64), 0.45, GREY)
                if not hands:
                    for i, (s, sc) in enumerate((
                            ("raise a hand to bend the particles", 0.9),
                            ("open palm: push   fist: pull   pinch: stir", 0.6))):
                        tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)[0][0]
                        text(art, s, ((w - tw) // 2, h // 2 + i * 36), sc, WHITE)

                note, when = saved
                if note and now - when < 2.5:
                    text(art, note, (16, h - 60), 0.6, GREEN)

                if debug:
                    lines(art, [
                        f"mean speed {universe.mean_speed:6.0f} px/s",
                        f"hands      {len(hands)}",
                        f"dt         {dt * 1000:5.1f} ms",
                    ], x=w - 250, y=h - 110, scale=0.45, line_h=18, color=GREY)

                status_bar(art, fps, "s save   b burst   r reset   p palette   h overlay")

            rendered += 1
            if args.selftest:
                if rendered >= args.selftest:
                    print(f"selftest ok: {rendered} frames, {fps:.1f} FPS, "
                          f"hands={len(hands)}, "
                          f"mean speed {universe.mean_speed:.0f} px/s")
                    if args.shot:
                        save_shot(args.shot, art)
                    break
                continue

            cv2.imshow(window, art)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                # Render again: `art` has the overlay drawn on it.
                path = save(universe.render()).relative_to(OUTPUT_DIR.parent.parent)
                saved = (f"saved to {path.as_posix()}", now)
            if key == ord("b"):
                universe.burst()
            if key == ord("r"):
                universe.reset()
            if key == ord("p"):
                palette_index = (palette_index + 1) % len(PALETTE_NAMES)
                universe.palette = PALETTE_NAMES[palette_index]
            if key == ord("h"):
                show_overlay = not show_overlay
            if key == ord("d"):
                debug = not debug
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
