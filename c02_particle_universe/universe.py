"""The simulation behind the particle universe.

Unlike the painting in project 1, nothing here is emitted or destroyed. A fixed
population of particles orbits a core and keeps orbiting; the hands only bend
the forces acting on it. That difference is what makes it read as a *place*
rather than a brush stroke -- you are disturbing something that was already
there and settles back once you stop.

Three forces do all the work:

* gravity toward the core, with a tangential component so the field spins
  instead of collapsing into a dot;
* whatever the hands are doing -- pushing, pulling, or stirring;
* a soft boundary that returns strays rather than deleting them.

Colour comes from speed, so the picture shows the physics: slow particles sit
dark and cold at the edges, and anything whipped up by a hand turns bright.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.color import ramp
from common.particles import GlowCanvas, ParticleField

# What each gesture does to the field.
PUSH = "push"           # open palm shoves particles away
PULL = "pull"           # fist drags everything in
STIR = "stir"           # pinch spins them around the hand
DRIFT = "drift"         # nothing in particular

GESTURE_FORCES = {
    "open_palm": PUSH,
    "fist": PULL,
    "pinch": STIR,
    "ok": STIR,
    "peace": STIR,
}

PALETTES = {
    "nebula": (0.55, 0.92),
    "solar": (0.02, 0.16),
    "toxic": (0.20, 0.45),
    "ice": (0.45, 0.62),
}
PALETTE_NAMES = tuple(PALETTES)


@dataclass
class HandForce:
    """One hand's influence on the field."""

    point: np.ndarray
    kind: str = DRIFT
    strength: float = 1.0       # scales with how fast the hand is moving
    radius: float = 380.0


def force_for(gesture: str, speed: float, pinch: float,
              point: np.ndarray) -> HandForce:
    """Read a hand's gesture and motion as a force on the universe."""
    kind = GESTURE_FORCES.get(gesture, DRIFT)
    energy = float(np.clip(speed / 1.2, 0.0, 1.0))
    # A tight pinch reaches less far but hits harder, like a small strong magnet.
    closeness = float(np.clip(1.0 - (pinch - 0.2) / 0.8, 0.0, 1.0))
    return HandForce(
        point=np.asarray(point, dtype=np.float32),
        kind=kind,
        strength=0.45 + 0.55 * energy + 0.4 * closeness,
        radius=260.0 + 260.0 * (1.0 - closeness),
    )


class Universe:
    """A persistent orbiting particle field that hands can disturb."""

    # These are velocity increments per frame at 60 fps, not accelerations per
    # second -- a distinction worth stating, because getting it wrong by a
    # factor of sixty turns a galaxy into uniform dust. For a circular orbit at
    # radius r the pull has to be about v^2/r, which at the scale of a 720p
    # frame lands in single digits per frame, not hundreds.
    IMMORTAL = 1e9          # particles here never expire
    CORE_GRAVITY = 2.4
    CORE_SPIN = 0.5
    ORBIT_SPEED = 210.0     # the circulation the field relaxes back toward
    RELAX = 0.02            # how insistently it returns to that circulation
    # Drag is per frame, so it compounds sixty times a second: 0.985 leaves
    # only 40% of an orbit's speed after one second and the whole field spirals
    # into the core within seconds. Almost none is needed here, because the
    # hands steer toward bounded target speeds rather than piling on force.
    DRAG = 0.9992
    MAX_SPEED = 700.0

    def __init__(self, width: int, height: int, count: int = 18000,
                 palette: str = "nebula", seed: int = 0):
        self.width = width
        self.height = height
        self.palette = palette
        self.particles = ParticleField(count, width, height, seed=seed)
        self.canvas = GlowCanvas(width, height, decay=0.80, scale=2)
        self.core = np.array([width / 2, height / 2], dtype=np.float32)
        self.elapsed = 0.0
        self._seed_disc(seed)

    def _seed_disc(self, seed: int) -> None:
        """Start the particles in a rotating disc, so it spins from frame one."""
        rng = np.random.default_rng(seed)
        n = self.particles.count
        angle = rng.uniform(0, 2 * np.pi, size=n)
        radius = np.sqrt(rng.uniform(0.02, 1.0, size=n)) * min(self.width,
                                                               self.height) * 0.45
        offset = np.stack([np.cos(angle) * radius, np.sin(angle) * radius], axis=1)
        self.particles.pos = (self.core + offset).astype(np.float32)

        # Tangential launch speed chosen so the disc is already in orbit:
        # circular motion needs v = sqrt(pull * r), so v grows as sqrt(r).
        tangent = np.stack([-np.sin(angle), np.cos(angle)], axis=1)
        speed = 9.0 * np.sqrt(np.maximum(radius, 20.0))
        self.particles.vel = (tangent * speed[:, None]).astype(np.float32)
        # This field is permanent: nothing is emitted or retired, so the
        # lifetime is set far beyond any session rather than counting down.
        self.particles.life[:] = self.IMMORTAL
        self.particles.max_life[:] = self.IMMORTAL

    def step(self, hands: list[HandForce], dt: float) -> None:
        self.elapsed += dt
        particles = self.particles
        scale = dt * 60.0

        # The core drifts slowly so the composition never sits still.
        self.core = np.array([
            self.width * (0.5 + 0.06 * np.sin(self.elapsed * 0.21)),
            self.height * (0.5 + 0.05 * np.cos(self.elapsed * 0.17)),
        ], dtype=np.float32)

        reach = max(self.width, self.height)
        particles.attract(self.core, self.CORE_GRAVITY * scale, radius=reach,
                          swirl=self.CORE_SPIN * scale)
        # A slow pull back toward circular motion around the core. This is the
        # field's home state: without it, anything a hand gathers stays
        # gathered forever, because almost nothing damps the motion otherwise.
        particles.steer(self.core, reach, self.ORBIT_SPEED, "around",
                        self.RELAX * scale)

        # Hands set a target velocity rather than pushing: see `steer`. The
        # speeds below are the fastest that hand can ever drive a particle,
        # which is what keeps a held gesture from boiling the whole field.
        for hand in hands:
            rate = 0.12 * scale * hand.strength
            if hand.kind == PUSH:
                particles.steer(hand.point, hand.radius, 420.0, "out", rate)
            elif hand.kind == PULL:
                particles.steer(hand.point, hand.radius * 1.6, 380.0, "in", rate)
                # Gathering needs energy removed, not just force applied --
                # otherwise particles fall in, overshoot and orbit forever.
                particles.damp_near(hand.point, hand.radius, 1.0 - 0.05 * scale)
            elif hand.kind == STIR:
                particles.steer(hand.point, hand.radius, 480.0, "around", rate)
            else:
                particles.steer(hand.point, hand.radius, 120.0, "around", rate * 0.4)

        # A tight, stiff boundary shows up as straight lines of particles
        # stacked along the frame edge. A wide, gentle one bends them back
        # before they get there, and the edge stops being visible. It has to
        # run before the integrator, so the speed cap is the last word.
        particles.contain(margin=110.0, strength=26.0 * scale)
        particles.step(dt, drag=self.DRAG, max_speed=self.MAX_SPEED, bounds="free")
        self._recolour()

        self.canvas.fade()
        self.canvas.splat(particles.pos, particles.color, np.full(particles.count, 0.5))

    def _recolour(self) -> None:
        """Speed decides the colour, so the image shows the physics."""
        speed = np.linalg.norm(self.particles.vel, axis=1)
        low, high = PALETTES.get(self.palette, PALETTES["nebula"])
        heat = np.clip(speed / 260.0, 0.0, 1.0)
        self.particles.color = ramp(heat, low, high,
                                    saturation=0.95 - 0.55 * heat,
                                    value=0.35 + 0.65 * heat)

    def burst(self, strength: float = 260.0) -> None:
        """Kick everything outward -- the 'explosion' the open palm builds to."""
        delta = self.particles.pos - self.core
        distance = np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1.0)
        self.particles.vel += (delta / distance) * strength

    def reset(self, seed: int = 0) -> None:
        self._seed_disc(seed)
        self.canvas.clear()

    def render(self) -> np.ndarray:
        return self.canvas.render(bloom=0.85)

    @property
    def mean_speed(self) -> float:
        return float(np.linalg.norm(self.particles.vel, axis=1).mean())
