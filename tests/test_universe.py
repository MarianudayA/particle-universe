"""Tests for the particle universe.

A simulation is easy to get subtly wrong in ways that still produce a picture,
so these check the physics behaves: the field keeps orbiting, hands push and
pull in the directions they claim, and energy does not run away.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "c02_particle_universe"))

from universe import (DRIFT, PALETTE_NAMES, PULL, PUSH, STIR, HandForce,  # noqa: E402
                      Universe, force_for)

W, H = 640, 480
DT = 1 / 60


def universe(count=2000, **kw) -> Universe:
    return Universe(W, H, count=count, **kw)


def run(sim: Universe, forces=(), frames=120) -> None:
    for _ in range(frames):
        sim.step(list(forces), DT)


def spread(sim: Universe) -> float:
    """Mean distance from the core -- how far the field extends."""
    return float(np.linalg.norm(sim.particles.pos - sim.core, axis=1).mean())


# -- gesture to force ----------------------------------------------------
@pytest.mark.parametrize("gesture, kind", [
    ("open_palm", PUSH),
    ("fist", PULL),
    ("pinch", STIR),
    ("point", DRIFT),
])
def test_gestures_map_to_forces(gesture, kind):
    assert force_for(gesture, 0.0, 0.5, (10, 10)).kind == kind


def test_moving_faster_hits_harder():
    slow = force_for("fist", 0.0, 0.5, (0, 0))
    fast = force_for("fist", 1.5, 0.5, (0, 0))
    assert fast.strength > slow.strength


def test_a_tight_pinch_is_small_and_strong():
    """Reach and force trade off, so a precise gesture is not also a weak one."""
    tight = force_for("pinch", 0.0, 0.2, (0, 0))
    open_hand = force_for("pinch", 0.0, 1.0, (0, 0))
    assert tight.radius < open_hand.radius
    assert tight.strength > open_hand.strength


# -- the field on its own ------------------------------------------------
def test_the_disc_starts_in_motion():
    sim = universe()
    assert sim.mean_speed > 20


def test_the_field_keeps_orbiting_rather_than_collapsing():
    """Gravity without spin would pull everything into a single point."""
    sim = universe()
    before = spread(sim)
    run(sim, frames=240)
    assert spread(sim) > before * 0.4
    assert sim.mean_speed > 10


def test_the_field_stays_in_frame():
    sim = universe()
    run(sim, frames=300)
    inside = ((sim.particles.pos[:, 0] > -200) & (sim.particles.pos[:, 0] < W + 200)
              & (sim.particles.pos[:, 1] > -200) & (sim.particles.pos[:, 1] < H + 200))
    assert inside.mean() > 0.97


def test_nothing_is_created_or_destroyed():
    """Unlike the painting, the population here is fixed."""
    sim = universe(count=1500)
    run(sim, frames=180)
    assert sim.particles.alive_count == 1500


def test_speeds_stay_finite_and_bounded():
    sim = universe()
    run(sim, [HandForce(point=np.array([320.0, 240.0]), kind=PULL, strength=1.4)],
        frames=400)
    speeds = np.linalg.norm(sim.particles.vel, axis=1)
    assert np.isfinite(speeds).all()
    assert speeds.max() <= Universe.MAX_SPEED + 1


def test_energy_does_not_run_away():
    """The bug this guards: forces so strong the field becomes uniform dust.

    Stirring hard for ten seconds should stir it, not boil it.
    """
    sim = universe()
    hand = HandForce(point=np.array([320.0, 240.0]), kind=STIR, strength=1.4)
    run(sim, [hand], frames=600)
    assert sim.mean_speed < 400, "mean speed should stay in the same order as the orbit"


# -- hands act -----------------------------------------------------------
def test_a_palm_pushes_particles_away():
    sim = universe()
    hand = HandForce(point=sim.core.copy(), kind=PUSH, strength=1.2, radius=400)
    before = spread(sim)
    run(sim, [hand], frames=90)
    assert spread(sim) > before


def test_a_fist_pulls_particles_in():
    sim = universe()
    hand = HandForce(point=np.array([120.0, 120.0]), kind=PULL, strength=1.4,
                     radius=600)
    before = float(np.linalg.norm(sim.particles.pos - hand.point, axis=1).mean())
    run(sim, [hand], frames=150)
    after = float(np.linalg.norm(sim.particles.pos - hand.point, axis=1).mean())
    assert after < before


def test_stirring_speeds_the_field_up():
    calm = universe()
    run(calm, frames=120)
    stirred = universe()
    run(stirred, [HandForce(point=stirred.core.copy(), kind=STIR, strength=1.4)],
        frames=120)
    assert stirred.mean_speed > calm.mean_speed


def test_two_hands_both_act():
    sim = universe()
    left = HandForce(point=np.array([100.0, 240.0]), kind=PULL, strength=1.2,
                     radius=500)
    right = HandForce(point=np.array([540.0, 240.0]), kind=PULL, strength=1.2,
                      radius=500)
    run(sim, [left, right], frames=150)
    x = sim.particles.pos[:, 0]
    assert (x < 320).mean() > 0.2 and (x > 320).mean() > 0.2, "both sides attract"


def test_a_burst_throws_everything_outward():
    sim = universe()
    before = spread(sim)
    sim.burst()
    sim.step([], DT)
    assert spread(sim) > before


# -- appearance ----------------------------------------------------------
def test_faster_particles_are_brighter():
    """Colour is driven by speed, so the image reports the physics."""
    sim = universe(count=64)
    sim.particles.vel[:32] = 0.0
    sim.particles.vel[32:] = 300.0
    sim._recolour()
    assert sim.particles.color[32:].mean() > sim.particles.color[:32].mean()


@pytest.mark.parametrize("palette", PALETTE_NAMES)
def test_every_palette_renders(palette):
    sim = universe(count=500, palette=palette)
    run(sim, frames=10)
    image = sim.render()
    assert image.shape == (H, W, 3)
    assert image.dtype == np.uint8


def test_reset_restores_the_starting_disc():
    sim = universe()
    run(sim, [HandForce(point=sim.core.copy(), kind=PUSH, strength=1.4)], frames=200)
    disturbed = spread(sim)
    sim.reset()
    assert spread(sim) != pytest.approx(disturbed, rel=0.05)
    assert sim.canvas.buffer.max() == 0.0
