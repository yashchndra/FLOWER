"""Procedural flowers, layered pink-white petals, buds, and blooming animation."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import pygame

from animation import (
    clamp,
    ease_in_out,
    lerp,
    lerp_color,
    sample_cubic_bezier,
    smoothstep,
)


@dataclass(frozen=True)
class PetalSpec:
    """Per-petal variation within a flower head."""

    base_angle: float       # Target resting angle around flower center (radians)
    length: float           # Full petal length
    width: float            # Full petal half-width
    stagger_offset: float   # Slight start offset during bloom
    tilt_bias: float        # Slight organic asymmetry


@dataclass(frozen=True)
class FlowerSpec:
    """Configuration for a flower head and its supporting pedicel."""

    stem_t: float                 # Attachment height along main stem [0, 1]
    pedicel_offset: tuple[float, float]  # Offset from stem attachment to flower head
    pedicel_bend: tuple[float, float]    # Control bend for curved pedicel
    scale: float
    num_petals: int
    bud_start: float              # Phase 3 start time (seconds)
    bud_duration: float           # Time for pedicel + bud appearance
    bloom_start: float            # Phase 4 start time (seconds)
    bloom_duration: float         # Time for full bloom expansion
    rotation_offset: float
    petals: tuple[PetalSpec, ...]


def _build_unit_petal(
    tip_sharpness: float = 0.14,
    num_samples: int = 20,
) -> np.ndarray:
    """Create a normalized petal polygon pointing along +X from (0, 0) to (1, 0)."""
    # Rounded body narrowing gently into a softly pointed botanical tip.
    upper = sample_cubic_bezier(
        (0.0, 0.0),
        (0.22, -0.46),
        (0.74, -0.40),
        (1.0, 0.0),
        num_points=num_samples,
    )
    lower = sample_cubic_bezier(
        (1.0, 0.0),
        (0.74, 0.40),
        (0.22, 0.46),
        (0.0, 0.0),
        num_points=num_samples,
    )
    # Slight tip elongation for a natural pointed petal tip
    upper[-1, 0] = 1.0 + tip_sharpness * 0.15
    lower[0, 0] = 1.0 + tip_sharpness * 0.15
    return np.vstack([upper, lower[1:-1]])


_UNIT_PETAL = _build_unit_petal()
_UNIT_MID_PETAL = _UNIT_PETAL * np.array([0.70, 0.74])
_UNIT_INNER_PETAL = _UNIT_PETAL * np.array([0.44, 0.50])
_UNIT_THROAT_PETAL = _UNIT_PETAL * np.array([0.23, 0.30])


def create_flowers(rng_seed: int = 202) -> list[FlowerSpec]:
    """Create a balanced cluster of 5 flower heads near the upper stem."""
    rng = random.Random(rng_seed)

    # 5 graceful blossoms forming a balanced botanical cluster at the top
    layout = [
        # (stem_t, pedicel_offset, pedicel_bend, scale, n_petals, bud_start, bloom_start, bloom_dur)
        (0.98, (   2.0, -72.0), (-12.0, -34.0), 1.05, 6, 6.40,  9.30, 5.20),  # Crown blossom
        (0.89, (-106.0, -44.0), (-60.0, -16.0), 0.93, 5, 6.80,  9.95, 5.10),  # Upper-left
        (0.86, ( 104.0, -52.0), ( 58.0, -20.0), 0.96, 6, 7.10, 10.45, 5.20),  # Upper-right
        (0.77, ( -86.0,  26.0), (-48.0,   2.0), 0.80, 5, 7.50, 11.15, 5.00),  # Mid-left
        (0.73, (  86.0,  24.0), ( 48.0,   0.0), 0.78, 5, 7.85, 11.75, 4.90),  # Mid-right
    ]

    flowers: list[FlowerSpec] = []
    for stem_t, offset, bend, scale, n_petals, bud_start, bloom_start, bloom_dur in layout:
        rot_offset = rng.uniform(-math.pi / n_petals, math.pi / n_petals)
        petal_list: list[PetalSpec] = []
        for i in range(n_petals):
            base_ang = rot_offset + (i * math.tau / n_petals) + rng.uniform(-0.07, 0.07)
            p_len = 58.0 * scale * rng.uniform(0.94, 1.06)
            p_wid = 39.0 * scale * rng.uniform(0.94, 1.06)
            stagger = (i / n_petals) * 0.22 + rng.uniform(0.0, 0.06)
            tilt_bias = rng.uniform(-0.12, 0.12)
            petal_list.append(
                PetalSpec(
                    base_angle=base_ang,
                    length=p_len,
                    width=p_wid,
                    stagger_offset=stagger,
                    tilt_bias=tilt_bias,
                )
            )

        flowers.append(
            FlowerSpec(
                stem_t=stem_t,
                pedicel_offset=offset,
                pedicel_bend=bend,
                scale=scale,
                num_petals=n_petals,
                bud_start=bud_start,
                bud_duration=1.65,
                bloom_start=bloom_start,
                bloom_duration=bloom_dur,
                rotation_offset=rot_offset,
                petals=tuple(petal_list),
            )
        )

    return flowers


def _transform_petal_points(
    unit_pts: np.ndarray,
    origin: tuple[float, float],
    length: float,
    width: float,
    angle: float,
) -> list[tuple[int, int]]:
    """Scale, rotate, and translate unit petal coordinates into screen space."""
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    xs = unit_pts[:, 0] * length
    ys = unit_pts[:, 1] * width
    rx = origin[0] + xs * cos_a - ys * sin_a
    ry = origin[1] + xs * sin_a + ys * cos_a
    return [(int(round(px)), int(round(py))) for px, py in zip(rx, ry)]


def draw_petal(
    surface: pygame.Surface,
    center: tuple[float, float],
    angle: float,
    length: float,
    width: float,
    open_progress: float,
    color_tint: float = 0.0,
) -> None:
    """Draw a white-to-pink layered petal at the given position, rotation, and opening."""
    if open_progress <= 0.01 or length <= 1.5 or width <= 1.0:
        return

    # Subtle radial offset as the petal pulls away from the flower center
    radial_push = lerp(1.5, 4.5, open_progress)
    petal_origin = (
        center[0] + math.cos(angle) * radial_push,
        center[1] + math.sin(angle) * radial_push,
    )

    # Outer white/blush palette softly warms as petal opens
    outer_col = lerp_color((248, 224, 234), (253, 248, 251), clamp(0.45 + 0.55 * open_progress))
    if color_tint != 0.0:
        outer_col = (
            clamp(outer_col[0] + int(color_tint * 6), 0, 255),
            clamp(outer_col[1] + int(color_tint * 4), 0, 255),
            clamp(outer_col[2] + int(color_tint * 4), 0, 255),
        )

    mid_col = lerp_color((244, 178, 202), (252, 214, 228), open_progress)
    inner_col = (240, 146, 180)
    throat_col = (218, 92, 138)
    edge_col = (232, 198, 212)

    outer_pts = _transform_petal_points(_UNIT_PETAL, petal_origin, length, width, angle)
    if len(outer_pts) >= 3:
        pygame.draw.polygon(surface, outer_col, outer_pts)
        pygame.draw.aalines(surface, edge_col, True, outer_pts)

    mid_pts = _transform_petal_points(_UNIT_MID_PETAL, petal_origin, length, width, angle)
    if len(mid_pts) >= 3:
        pygame.draw.polygon(surface, mid_col, mid_pts)

    inner_pts = _transform_petal_points(_UNIT_INNER_PETAL, petal_origin, length, width, angle)
    if len(inner_pts) >= 3:
        pygame.draw.polygon(surface, inner_col, inner_pts)

    throat_pts = _transform_petal_points(_UNIT_THROAT_PETAL, petal_origin, length, width, angle)
    if len(throat_pts) >= 3:
        pygame.draw.polygon(surface, throat_col, throat_pts)

    # Subtle central petal crease line for botanical definition
    crease_end = (
        int(round(petal_origin[0] + math.cos(angle) * length * 0.62)),
        int(round(petal_origin[1] + math.sin(angle) * length * 0.62)),
    )
    pygame.draw.aaline(
        surface,
        (232, 164, 188),
        (int(round(petal_origin[0])), int(round(petal_origin[1]))),
        crease_end,
    )


def draw_flower_bud(
    surface: pygame.Surface,
    position: tuple[float, float],
    scale: float,
    bud_progress: float,
    tilt_angle: float = -math.pi * 0.5,
    fade_out: float = 1.0,
) -> None:
    """Draw a compact pink flower bud with small green sepals at its base."""
    if bud_progress <= 0.01 or fade_out <= 0.02:
        return

    eased = ease_in_out(bud_progress)
    bud_len = 22.0 * scale * (0.25 + 0.75 * eased)
    bud_wid = 11.5 * scale * (0.25 + 0.75 * eased)

    # Blend bud colors toward dark background when fading out into open petals
    col_outer = lerp_color((0, 0, 0), (228, 124, 162), fade_out)
    col_inner = lerp_color((0, 0, 0), (249, 198, 218), fade_out)
    col_sepal = lerp_color((0, 0, 0), (68, 134, 72), fade_out)

    # Overlapping wrapped bud petals
    for offset_ang, len_mult, wid_mult, col in (
        (-0.16, 0.92, 0.85, col_outer),
        ( 0.16, 0.92, 0.85, col_outer),
        ( 0.00, 1.00, 0.78, col_inner),
    ):
        pts = _transform_petal_points(
            _UNIT_PETAL,
            position,
            bud_len * len_mult,
            bud_wid * wid_mult,
            tilt_angle + offset_ang,
        )
        if len(pts) >= 3:
            pygame.draw.polygon(surface, col, pts)

    # Two small green calyx sepals cradling the bud base
    for side in (-1, 1):
        sepal_pts = _transform_petal_points(
            _UNIT_PETAL,
            position,
            bud_len * 0.52,
            bud_wid * 0.44,
            tilt_angle + side * 0.42,
        )
        if len(sepal_pts) >= 3:
            pygame.draw.polygon(surface, col_sepal, sepal_pts)


def animate_bloom(
    flower: FlowerSpec,
    elapsed: float,
    sway_offset: float = 0.0,
) -> dict:
    """Compute per-petal positions, rotations, and opening angles for a flower."""
    bud_t = smoothstep(elapsed, flower.bud_start, flower.bud_start + flower.bud_duration)
    bloom_raw = smoothstep(elapsed, flower.bloom_start, flower.bloom_start + flower.bloom_duration)

    petal_states = []
    for petal in flower.petals:
        # Stagger each petal so they become visible and unfold progressively
        local_t = smoothstep(
            bloom_raw,
            petal.stagger_offset * 0.7,
            min(1.0, petal.stagger_offset * 0.7 + 0.78),
        )
        eased = ease_in_out(local_t)

        # Rotate outward from tightly clustered upward/folded orientation to resting angle
        clustered_angle = -math.pi * 0.5 + petal.tilt_bias * 1.4
        # Choose shortest angular path so petals gracefully fan out rather than spinning
        delta_angle = (petal.base_angle - clustered_angle + math.pi) % math.tau - math.pi
        curr_angle = clustered_angle + delta_angle * eased + sway_offset

        # Petal opening angle controls expansion of length & width from cupped bud to full bloom
        open_angle = lerp(0.18, 1.0, eased)
        curr_length = petal.length * lerp(0.24, 1.0, eased)
        curr_width = petal.width * lerp(0.26, 1.0, smoothstep(local_t, 0.08, 1.0))

        petal_states.append(
            {
                "angle": curr_angle,
                "length": curr_length,
                "width": curr_width,
                "open_progress": open_angle,
                "local_t": local_t,
            }
        )

    center_progress = smoothstep(bloom_raw, 0.25, 0.92)
    return {
        "bud_progress": bud_t,
        "bloom_progress": bloom_raw,
        "center_progress": ease_in_out(center_progress),
        "petals": petal_states,
    }


def _draw_flower_center(
    surface: pygame.Surface,
    center: tuple[float, float],
    scale: float,
    progress: float,
) -> None:
    """Draw the golden-yellow and soft rose-pink center of an open flower."""
    if progress <= 0.02:
        return

    cx, cy = int(round(center[0])), int(round(center[1]))
    outer_r = max(2, int(round(9.5 * scale * progress)))
    core_r = max(1, int(round(6.2 * scale * progress)))

    # Soft pink ring around warm yellow center
    pygame.draw.circle(surface, (216, 98, 142), (cx, cy), outer_r)
    pygame.draw.circle(surface, (248, 202, 86), (cx, cy), core_r)

    if progress > 0.4:
        stamen_r = max(1, int(round(1.6 * scale)))
        num_dots = 7
        ring_dist = 7.4 * scale * progress
        for i in range(num_dots):
            ang = i * (math.tau / num_dots) + 0.3
            dx = int(round(center[0] + math.cos(ang) * ring_dist))
            dy = int(round(center[1] + math.sin(ang) * ring_dist))
            pygame.draw.circle(surface, (255, 232, 140), (dx, dy), stamen_r)

        # Tiny highlight core
        pygame.draw.circle(surface, (255, 242, 175), (cx, cy), max(1, core_r // 2))


def draw_flower(
    surface: pygame.Surface,
    center: tuple[float, float],
    flower: FlowerSpec,
    elapsed: float,
    sway_angle: float = 0.0,
) -> None:
    """Draw a flower head transitioning smoothly from bud to full open blossom."""
    state = animate_bloom(flower, elapsed, sway_offset=sway_angle)
    bud_t = state["bud_progress"]
    bloom_t = state["bloom_progress"]

    if bud_t <= 0.01 and bloom_t <= 0.01:
        return

    # Draw compact bud during Phase 3, fading smoothly as petals open in Phase 4
    bud_fade = 1.0 - smoothstep(bloom_t, 0.02, 0.42)
    if bud_fade > 0.02:
        draw_flower_bud(
            surface,
            center,
            scale=flower.scale,
            bud_progress=bud_t,
            tilt_angle=-math.pi * 0.5 + sway_angle,
            fade_out=bud_fade,
        )

    # Draw opening petals progressively
    if bloom_t > 0.01:
        # Sort slightly by vertical sin(angle) so lower petals naturally overlap upper ones
        ordered = sorted(
            enumerate(state["petals"]),
            key=lambda item: math.sin(item[1]["angle"]),
        )
        for idx, p_state in ordered:
            if p_state["local_t"] <= 0.01:
                continue
            draw_petal(
                surface,
                center=center,
                angle=p_state["angle"],
                length=p_state["length"],
                width=p_state["width"],
                open_progress=p_state["open_progress"],
                color_tint=((idx % 2) - 0.5) * 0.6,
            )

        _draw_flower_center(
            surface,
            center=center,
            scale=flower.scale,
            progress=state["center_progress"],
        )
