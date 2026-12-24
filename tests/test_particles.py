"""Tests for the particle engine and the glow canvas.

These are the physics and rendering that every creative project sits on, so
they are checked directly rather than through whatever they end up drawing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.particles import FlowField, GlowCanvas, ParticleField  # noqa: E402

W, H = 320, 240


@pytest.fixture
def field():
    f = ParticleField(200, W, H, seed=1)
    f.life[:] = 0.0             # start with everything dead and idle
    f.vel[:] = 0.0
    return f


# -- flow field ----------------------------------------------------------
def test_flow_field_is_reproducible():
    pos = np.array([[10.0, 20.0], [300.0, 200.0]], dtype=np.float32)
    a = FlowField(seed=7).angle_at(pos, 1.5)
    b = FlowField(seed=7).angle_at(pos, 1.5)
    assert a == pytest.approx(b)


def test_flow_field_varies_across_space():
    pos = np.array([[0.0, 0.0], [300.0, 220.0]], dtype=np.float32)
    angles = FlowField(seed=1).angle_at(pos, 0.0)
    assert abs(angles[0] - angles[1]) > 1e-3


def test_flow_field_drifts_over_time():
    pos = np.array([[100.0, 100.0]], dtype=np.float32)
    flow = FlowField(seed=1)
    assert flow.angle_at(pos, 0.0)[0] != pytest.approx(flow.angle_at(pos, 30.0)[0])


# -- emission ------------------------------------------------------------
def test_emit_revives_dead_particles(field):
    assert field.alive_count == 0
    emitted = field.emit((100, 100), 50, color=(1.0, 0.0, 0.0))
    assert emitted == 50
    assert field.alive_count == 50


def test_emit_never_exceeds_the_pool(field):
    """A fixed pool is what keeps the frame cost constant over a long session."""
    total = 0
    for _ in range(10):
        total += field.emit((100, 100), 100)
    assert total == field.count
    assert field.alive_count == field.count


def test_emit_places_particles_near_the_origin(field):
    field.emit((160, 120), 40, spread=10.0)
    alive = field.pos[field.alive]
    distance = np.linalg.norm(alive - np.array([160, 120]), axis=1)
    assert distance.max() <= 10.5


def test_emitted_particles_carry_the_colour(field):
    field.emit((50, 50), 20, color=(0.25, 0.5, 0.75))
    assert field.color[field.alive][0] == pytest.approx([0.25, 0.5, 0.75])


# -- forces --------------------------------------------------------------
def test_attraction_pulls_toward_the_point(field):
    field.emit((50, 120), 10, spread=0.0, speed=0.0)
    before = field.pos[field.alive].mean(axis=0)
    for _ in range(20):
        field.attract((300, 120), strength=40.0, radius=500.0)
        field.step(1 / 60, bounds="kill")
    after = field.pos[field.alive].mean(axis=0)
    assert after[0] > before[0]


def test_negative_strength_pushes_away(field):
    """This is what makes an open palm bloom outward instead of sucking in."""
    field.emit((160, 120), 10, spread=1.0, speed=0.0)
    origin = np.array([160.0, 120.0])
    before = np.linalg.norm(field.pos[field.alive] - origin, axis=1).mean()
    for _ in range(20):
        field.attract(origin, strength=-40.0, radius=500.0)
        field.step(1 / 60, bounds="kill")
    after = np.linalg.norm(field.pos[field.alive] - origin, axis=1).mean()
    assert after > before


def test_attraction_ignores_particles_beyond_its_radius(field):
    field.emit((10, 10), 10, spread=0.0, speed=0.0)
    field.vel[:] = 0.0
    field.attract((300, 200), strength=100.0, radius=50.0)
    # Forces are applied across the whole array, dead particles included --
    # masking them out costs more than it saves, and `emit` resets velocity
    # before a particle is ever drawn. Only the living ones are meaningful.
    assert np.allclose(field.vel[field.alive], 0.0)


def test_swirl_adds_sideways_motion(field):
    field.emit((100, 120), 10, spread=0.0, speed=0.0)
    field.vel[:] = 0.0
    field.attract((200, 120), strength=0.0, radius=400.0, swirl=50.0)
    assert np.abs(field.vel[field.alive][:, 1]).max() > 1.0


def test_a_particle_at_the_centre_does_not_explode(field):
    """Without a floor on the distance the force goes to infinity."""
    field.emit((160, 120), 5, spread=0.0, speed=0.0)
    field.vel[:] = 0.0
    field.attract((160, 120), strength=100.0, radius=400.0)
    assert np.isfinite(field.vel).all()
    assert np.abs(field.vel).max() < 1e4


# -- integration ---------------------------------------------------------
def test_drag_slows_particles_down(field):
    field.emit((160, 120), 10, speed=200.0)
    fast = np.linalg.norm(field.vel[field.alive], axis=1).mean()
    for _ in range(30):
        field.step(1 / 60, drag=0.9)
    slow = np.linalg.norm(field.vel[field.alive], axis=1).mean()
    assert slow < fast


def test_speed_is_capped(field):
    field.emit((160, 120), 10, speed=0.0)
    field.vel[:] = 5000.0
    field.step(1 / 60, drag=1.0, max_speed=300.0)
    assert np.linalg.norm(field.vel, axis=1).max() <= 300.0 + 1e-3


def test_life_runs_out(field):
    field.emit((160, 120), 10, life=0.2)
    for _ in range(30):
        field.step(1 / 60)
    assert field.alive_count == 0


def test_fade_goes_from_one_to_zero(field):
    field.emit((160, 120), 5, life=1.0)
    assert field.fade()[field.alive].mean() == pytest.approx(1.0, abs=0.01)
    for _ in range(30):
        field.step(1 / 60)
    assert field.fade()[field.alive].mean() < 0.6


def test_wrapping_keeps_particles_on_screen(field):
    field.emit((5, 5), 10, spread=0.0, speed=0.0)
    field.vel[:] = -500.0
    field.step(0.1, drag=1.0, bounds="wrap")
    assert (field.pos[:, 0] >= 0).all() and (field.pos[:, 0] < W).all()
    assert (field.pos[:, 1] >= 0).all() and (field.pos[:, 1] < H).all()


def test_without_wrapping_particles_leaving_the_frame_die(field):
    field.emit((5, 5), 10, spread=0.0, speed=0.0)
    field.vel[:] = -500.0
    field.step(0.1, drag=1.0, bounds="kill")
    assert field.alive_count == 0


# -- canvas --------------------------------------------------------------
def test_splat_adds_light_where_particles_are():
    canvas = GlowCanvas(W, H, scale=1)
    pos = np.array([[100.0, 50.0]], dtype=np.float32)
    colour = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
    canvas.splat(pos, colour)
    assert canvas.buffer[50, 100].sum() > 0
    assert canvas.buffer[0, 0].sum() == 0


def test_overlapping_particles_accumulate():
    """Fancy-index assignment would keep only the last one and lose the glow."""
    canvas = GlowCanvas(W, H, scale=1)
    pos = np.tile(np.array([[40.0, 40.0]], dtype=np.float32), (5, 1))
    colour = np.full((5, 3), 0.2, dtype=np.float32)
    canvas.splat(pos, colour)
    assert canvas.buffer[40, 40, 0] == pytest.approx(1.0, abs=1e-5)


def test_splat_ignores_particles_off_the_canvas():
    canvas = GlowCanvas(W, H, scale=1)
    pos = np.array([[-10.0, 5.0], [1000.0, 5.0], [10.0, 5.0]], dtype=np.float32)
    colour = np.full((3, 3), 0.5, dtype=np.float32)
    assert canvas.splat(pos, colour) == 1


def test_half_resolution_buffer_still_renders_full_size():
    canvas = GlowCanvas(W, H, scale=2)
    assert canvas.buffer.shape == (H // 2, W // 2, 3)
    assert canvas.render().shape == (H, W, 3)


def test_scaled_canvas_maps_positions_correctly():
    canvas = GlowCanvas(W, H, scale=2)
    canvas.splat(np.array([[100.0, 60.0]], dtype=np.float32),
                 np.array([[1.0, 1.0, 1.0]], dtype=np.float32))
    assert canvas.buffer[30, 50].sum() > 0


def test_fading_dims_the_canvas():
    canvas = GlowCanvas(W, H, scale=1, decay=0.5)
    canvas.splat(np.array([[10.0, 10.0]], dtype=np.float32),
                 np.array([[1.0, 1.0, 1.0]], dtype=np.float32))
    before = canvas.buffer[10, 10, 0]
    canvas.fade()
    assert canvas.buffer[10, 10, 0] == pytest.approx(before * 0.5)


def test_render_never_overflows():
    """Bright pixels must roll off to white, not wrap around to black."""
    canvas = GlowCanvas(W, H, scale=1)
    canvas.buffer[:] = 500.0
    out = canvas.render(bloom=0.0)
    assert out.dtype == np.uint8
    assert out.min() >= 250
