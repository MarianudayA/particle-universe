# Particle Universe

Eighteen thousand particles orbit a drifting core. Your hands bend the forces
acting on them, and the field settles back once you stop.

## Try it — no coding needed (Windows)

1. Install [Python 3.12](https://www.python.org/downloads/release/python-31210/).
   During install, tick **"Add python.exe to PATH"**.
2. On this page, click **Code → Download ZIP**, then unzip it.
3. Double-click **`Start.bat`**. The first run sets everything up (a few
   minutes, once); after that it opens straight away.

You need a webcam. Everything runs on your computer — nothing is uploaded.

## Setup for developers (any OS)

```
git clone https://github.com/MarianudayA/particle-universe.git
cd particle-universe
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py hand_landmarker.task
python c02_particle_universe/particle_universe.py
```

Tests: `pip install pytest && pytest -q`

## About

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

## The interface

<img src="c02_particle_universe/output/ui.png" width="640" alt="Creative project 2 — Hand to Particle Universe on screen">

Captured with `--shot`, which renders the real display over a
synthetic backdrop — no camera, and nobody's room in the frame.
Point it at a live session with `--camera 0 --shot mine.png`.

## What it produces

<img src="c02_particle_universe/output/demo-nebula.png" width="640" alt="Creative project 2 — Hand to Particle Universe output">

## Run

```
python c02_particle_universe/particle_universe.py
```

<details><summary>Options</summary>

```
usage: particle_universe.py [-h] [--camera CAMERA] [--width WIDTH]
                            [--height HEIGHT] [--particles PARTICLES]
                            [--palette {nebula,solar,toxic,ice}] [--every N]
                            [--demo FRAMES] [--out OUT] [--debug]
                            [--selftest N] [--shot PATH]

A particle universe you can stir

options:
  -h, --help            show this help message and exit
  --camera CAMERA
  --width WIDTH
  --height HEIGHT
  --particles PARTICLES
  --palette {nebula,solar,toxic,ice}
  --every N             track hands every Nth frame; physics runs every frame
  --demo FRAMES
  --out OUT             where the demo PNG goes
  --debug
  --selftest N
  --shot PATH           save one composed frame, overlay included, to PATH and
                        exit
```

</details>

## Files

| File | Role |
| --- | --- |
| `particle_universe.py` | Creative project 2 — Hand to Particle Universe |
| `universe.py` | The simulation behind the particle universe |

## License

MIT — see [LICENSE](LICENSE).
