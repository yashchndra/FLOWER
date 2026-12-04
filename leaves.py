"""Procedural botanical leaf geometry and unfolding animation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pygame

from animation import ease_in_out, lerp, sample_cubic_bezier, smoothstep


@dataclass(frozen=True)
class LeafSpec:
    """Configuration for a single leaf attached along the stem."""

    stem_t: float          # Normalized attachment height along stem [0, 1]
    side: int              # -1 for left, +1 for right
    length: float          # Full leaf length in pixels
    width: float           # Full leaf half-width control in pixels
    target_angle: float    # Resting angle in radians (0 = +x, -pi/2 = up)
    start_time: float      # Seconds when unfolding begins
    duration: float        # Seconds to unfold completely
    curvature: float       # Slight natural droop/arch factor
    base_color: tuple[int, int, int]
    shadow_color: tuple[int, int, int]
    vein_color: tuple[int, int, int]


def _build_leaf_unit_geometry(
    curvature: float,
    num_samples: int = 26,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build normalized (unit-length) upper/lower Bézier halves and midrib vein."""
    arch_y = curvature * 0.14
    upper_half = sample_cubic_bezier(
        (0.0, 0.0),
        (0.24, -0.26 + arch_y * 0.4),
        (0.68, -0.24 + arch_y),
        (1.0, arch_y * 0.65),
        num_points=num_samples,
    )
    lower_half = sample_cubic_bezier(
        (1.0, arch_y * 0.65),
        (0.68, 0.24 + arch_y),
        (0.24, 0.26 + arch_y * 0.4),
        (0.0, 0.0),
        num_points=num_samples,
    )
    vein = sample_cubic_bezier(
        (0.0, 0.0),
        (0.32, arch_y * 0.25),
        (0.70, arch_y * 0.55),
        (0.95, arch_y * 0.62),
        num_points=16,
    )
    return upper_half, lower_half, vein


# Precomputed cache of unit leaf shapes by quantized curvature to minimize per-frame work.
_LEAF_GEOM_CACHE: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_leaf_unit_geometry(curvature: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = round(curvature, 2)
    geom = _LEAF_GEOM_CACHE.get(key)
    if geom is None:
        geom = _build_leaf_unit_geometry(key)
        _LEAF_GEOM_CACHE[key] = geom
    return geom


def create_leaves(rng_seed: int = 101) -> list[LeafSpec]:
    """Create 6 natural alternating leaves at varied heights and angles."""
    import random

    rng = random.Random(rng_seed)
    # Bottom-to-top staggered appearance during Phase 2 (2.5s - 7.5s)
    configs = [
        # (stem_t, side, length, width, angle_deg, start_t, dur, curv)
        (0.22, -1, 118.0, 56.0, -142.0, 2.55, 1.85, -0.45),
        (0.31,  1, 128.0, 60.0,  -36.0, 3.15, 1.85,  0.40),
        (0.42, -1, 112.0, 52.0, -150.0, 3.85, 1.80, -0.35),
        (0.52,  1, 108.0, 50.0,  -30.0, 4.45, 1.80,  0.38),
        (0.63, -1,  94.0, 44.0, -138.0, 5.10, 1.75, -0.30),
        (0.72,  1,  84.0, 40.0,  -44.0, 5.65, 1.75,  0.28),
    ]

    leaves: list[LeafSpec] = []
    for idx, (stem_t, side, length, width, angle_deg, start_t, dur, curv) in enumerate(configs):
        jitter_len = length * rng.uniform(0.95, 1.05)
        jitter_ang = math.radians(angle_deg + rng.uniform(-4.5, 4.5))
        # Subtle green shade variation from lower (richer deep green) to upper (fresher sage)
        shade_shift = idx * 6
        base_color = (58 + shade_shift, 126 + shade_shift, 64 + shade_shift // 2)
        shadow_color = (38 + shade_shift // 2, 92 + shade_shift // 2, 46 + shade_shift // 3)
        vein_color = (126 + shade_shift, 178 + shade_shift // 2, 114 + shade_shift // 2)

        leaves.append(
            LeafSpec(
                stem_t=stem_t,
                side=side,
                length=jitter_len,
                width=width,
                target_angle=jitter_ang,
                start_time=start_t,
                duration=dur,
                curvature=curv,
                base_color=base_color,
                shadow_color=shadow_color,
                vein_color=vein_color,
            )
        )
    return leaves


def _transform_points(
    unit_pts: np.ndarray,
    origin: tuple[float, float],
    length: float,
    width: float,
    angle: float,
) -> list[tuple[int, int]]:
    """Scale, rotate, and translate unit leaf coordinates into screen space."""
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    xs = unit_pts[:, 0] * length
    ys = unit_pts[:, 1] * width
    rx = origin[0] + xs * cos_a - ys * sin_a
    ry = origin[1] + xs * sin_a + ys * cos_a
    return [(int(round(px)), int(round(py))) for px, py in zip(rx, ry)]


def draw_leaf(
    surface: pygame.Surface,
    origin: tuple[float, float],
    leaf: LeafSpec,
    elapsed: float,
    sway_angle: float = 0.0,
) -> None:
    """Draw a single unfolding botanical leaf with shaded halves and central vein."""
    raw_progress = smoothstep(elapsed, leaf.start_time, leaf.start_time + leaf.duration)
    if raw_progress <= 0.005:
        return

    eased = ease_in_out(raw_progress)

    # Start folded tightly upward along the stem, then unfurl to target_angle.
    folded_angle = -math.pi * 0.5 + leaf.side * 0.12
    current_angle = lerp(folded_angle, leaf.target_angle, eased) + sway_angle

    # Length expands smoothly; width unfurls slightly slower so bud-like leaf opens naturally.
    curr_length = leaf.length * (0.12 + 0.88 * eased)
    width_open = smoothstep(raw_progress, 0.12, 1.0)
    curr_width = leaf.width * (0.20 + 0.80 * ease_in_out(width_open))

    upper_unit, lower_unit, vein_unit = _get_leaf_unit_geometry(leaf.curvature)

    # Full leaf polygon (upper + lower halves)
    upper_pts = _transform_points(upper_unit, origin, curr_length, curr_width, current_angle)
    lower_pts = _transform_points(lower_unit, origin, curr_length, curr_width, current_angle)
    vein_pts = _transform_points(vein_unit, origin, curr_length, curr_width, current_angle)

    full_polygon = upper_pts + lower_pts[1:-1]
    if len(full_polygon) >= 3:
        pygame.draw.polygon(surface, leaf.base_color, full_polygon)

    # Shaded half (lower or outer side depending on orientation) for subtle botanical depth
    shaded_half = lower_pts + list(reversed(vein_pts[1:-1]))
    if len(shaded_half) >= 3:
        pygame.draw.polygon(surface, leaf.shadow_color, shaded_half)

    # Delicate outline for crisp minimalist botanical look
    if len(full_polygon) >= 3:
        outline_col = (
            min(255, leaf.base_color[0] + 18),
            min(255, leaf.base_color[1] + 22),
            min(255, leaf.base_color[2] + 14),
        )
        pygame.draw.aalines(surface, outline_col, True, full_polygon)

    # Central vein + short delicate petiole
    if len(vein_pts) >= 2:
        vein_width = 2 if curr_length > 65 else 1
        pygame.draw.lines(surface, leaf.vein_color, False, vein_pts, vein_width)

        # Delicate lateral veins kept cleanly inside the leaf blade
        if raw_progress > 0.55:
            lateral_alpha = smoothstep(raw_progress, 0.55, 0.95)
            for frac, side_sign in ((0.30, -1), (0.33, 1), (0.54, -1), (0.57, 1)):
                idx = min(len(vein_pts) - 1, max(1, int(frac * (len(vein_pts) - 1))))
                start_pt = vein_pts[idx]
                lat_angle = current_angle + side_sign * 0.42
                lat_len = curr_width * 0.19 * lateral_alpha
                end_pt = (
                    int(round(start_pt[0] + math.cos(lat_angle) * lat_len)),
                    int(round(start_pt[1] + math.sin(lat_angle) * lat_len)),
                )
                pygame.draw.aaline(surface, leaf.vein_color, start_pt, end_pt)
