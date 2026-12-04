"""Animation math utilities, easing functions, Bézier helpers, and ambient particles."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pygame


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp a scalar value to the inclusive [low, high] range."""
    return max(low, min(high, value))


def smoothstep(t: float, edge0: float = 0.0, edge1: float = 1.0) -> float:
    """Hermite smoothstep interpolation mapped into [0, 1]."""
    if edge1 == edge0:
        return 1.0 if t >= edge1 else 0.0
    x = clamp((t - edge0) / (edge1 - edge0), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ease_in_out(t: float) -> float:
    """Cubic ease-in-out curve for smooth organic motion."""
    x = clamp(t, 0.0, 1.0)
    if x < 0.5:
        return 4.0 * x * x * x
    return 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def ease_out_back(t: float, overshoot: float = 1.15) -> float:
    """Gentle ease-out with subtle botanical spring overshoot."""
    x = clamp(t, 0.0, 1.0)
    c1 = overshoot
    c3 = c1 + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + c1 * ((x - 1.0) ** 2)


def sine_wave(
    time_sec: float,
    frequency: float = 0.5,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> float:
    """Compute a smooth sine-wave oscillation."""
    return amplitude * math.sin(2.0 * math.pi * frequency * time_sec + phase)


def lerp(a: float, b: float, t: float) -> float:
    """Linearly interpolate between two numbers."""
    return a + (b - a) * t


def lerp_color(
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    """Linearly interpolate between two RGB color tuples."""
    u = clamp(t, 0.0, 1.0)
    return (
        int(c1[0] + (c2[0] - c1[0]) * u),
        int(c1[1] + (c2[1] - c1[1]) * u),
        int(c1[2] + (c2[2] - c1[2]) * u),
    )


def sample_cubic_bezier(
    p0: Sequence[float],
    p1: Sequence[float],
    p2: Sequence[float],
    p3: Sequence[float],
    num_points: int = 40,
) -> np.ndarray:
    """Sample a 2D cubic Bézier curve into an (N, 2) NumPy array."""
    t = np.linspace(0.0, 1.0, num_points, dtype=np.float64)[:, None]
    omt = 1.0 - t
    pts = (
        (omt ** 3) * np.asarray(p0, dtype=np.float64)
        + 3.0 * (omt ** 2) * t * np.asarray(p1, dtype=np.float64)
        + 3.0 * omt * (t ** 2) * np.asarray(p2, dtype=np.float64)
        + (t ** 3) * np.asarray(p3, dtype=np.float64)
    )
    return pts


def sample_quadratic_bezier(
    p0: Sequence[float],
    p1: Sequence[float],
    p2: Sequence[float],
    num_points: int = 24,
) -> np.ndarray:
    """Sample a 2D quadratic Bézier curve into an (N, 2) NumPy array."""
    t = np.linspace(0.0, 1.0, num_points, dtype=np.float64)[:, None]
    omt = 1.0 - t
    pts = (
        (omt ** 2) * np.asarray(p0, dtype=np.float64)
        + 2.0 * omt * t * np.asarray(p1, dtype=np.float64)
        + (t ** 2) * np.asarray(p2, dtype=np.float64)
    )
    return pts


@dataclass
class Particle:
    """Lightweight floating background particle."""

    x: float
    y: float
    vx: float
    vy: float
    radius: float
    base_alpha: int
    phase: float
    color: tuple[int, int, int]


def create_particles(
    count: int,
    width: int,
    height: int,
    seed: int = 42,
) -> list[Particle]:
    """Generate a subtle field of ambient floating particles."""
    rng = random.Random(seed)
    palette = (
        (255, 228, 236),  # soft blush
        (240, 245, 235),  # warm white
        (210, 238, 208),  # pale sage
        (255, 210, 224),  # faint pink
    )
    particles: list[Particle] = []
    for _ in range(count):
        particles.append(
            Particle(
                x=rng.uniform(0.0, float(width)),
                y=rng.uniform(0.0, float(height)),
                vx=rng.uniform(-6.0, 6.0),
                vy=rng.uniform(-12.0, -3.5),
                radius=rng.uniform(1.0, 2.3),
                base_alpha=rng.randint(24, 72),
                phase=rng.uniform(0.0, math.tau),
                color=rng.choice(palette),
            )
        )
    return particles


def _build_particle_sprites(particles: Sequence[Particle]) -> dict[tuple[int, tuple[int, int, int]], pygame.Surface]:
    """Pre-render soft circular particle sprites keyed by quantized radius and color."""
    sprites: dict[tuple[int, tuple[int, int, int]], pygame.Surface] = {}
    for p in particles:
        r_px = max(2, int(round(p.radius * 2.0)))
        key = (r_px, p.color)
        if key in sprites:
            continue
        size = r_px * 2 + 2
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        center = size // 2
        pygame.draw.circle(surf, (*p.color, 65), (center, center), r_px)
        pygame.draw.circle(surf, (*p.color, 180), (center, center), max(1, r_px // 2))
        sprites[key] = surf
    return sprites


def draw_particles(
    surface: pygame.Surface,
    particles: list[Particle],
    elapsed: float,
    dt: float,
    width: int,
    height: int,
    sprite_cache: dict[tuple[int, tuple[int, int, int]], pygame.Surface] | None = None,
) -> None:
    """Update and draw subtle floating ambient particles."""
    if not particles:
        return

    global_fade = smoothstep(elapsed, 0.2, 2.5)
    if global_fade <= 0.0:
        return

    if sprite_cache is None:
        sprite_cache = _build_particle_sprites(particles)

    for p in particles:
        if dt > 0.0:
            drift = sine_wave(elapsed, frequency=0.18, amplitude=4.5, phase=p.phase)
            p.x += (p.vx + drift) * dt
            p.y += p.vy * dt

            if p.y < -10.0:
                p.y = height + 10.0
                p.x = (p.x + 73.0) % width
            if p.x < -10.0:
                p.x = width + 10.0
            elif p.x > width + 10.0:
                p.x = -10.0

        twinkle = 0.65 + 0.35 * math.sin(elapsed * 1.4 + p.phase)
        alpha = int(p.base_alpha * twinkle * global_fade)
        if alpha <= 2:
            continue

        r_px = max(2, int(round(p.radius * 2.0)))
        sprite = sprite_cache.get((r_px, p.color))
        if sprite is not None:
            sprite.set_alpha(alpha)
            surface.blit(sprite, (int(p.x - sprite.get_width() * 0.5), int(p.y - sprite.get_height() * 0.5)))
