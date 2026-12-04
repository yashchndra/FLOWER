"""Animated procedural flowering plant using Pygame, NumPy, math, and random."""

from __future__ import annotations

import math
import sys
from typing import Callable

import numpy as np
import pygame

from animation import (
    create_particles,
    draw_particles,
    ease_in_out,
    lerp_color,
    sample_cubic_bezier,
    sine_wave,
    smoothstep,
)
from flowers import FlowerSpec, create_flowers, draw_flower
from leaves import LeafSpec, create_leaves, draw_leaf

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
TARGET_FPS = 60
STEM_GROW_DURATION = 3.0
BLOOM_COMPLETE_TIME = 17.0


def build_stem_curve(num_samples: int = 120) -> np.ndarray:
    """Precompute the slightly curved main stem trajectory from bottom to top."""
    base_x = WINDOW_WIDTH * 0.5
    base_y = WINDOW_HEIGHT - 42.0
    top_y = 228.0

    # Gentle S-curve so the stem looks organic rather than rigid
    pts = sample_cubic_bezier(
        (base_x + 6.0, base_y),
        (base_x - 34.0, base_y - 145.0),
        (base_x + 28.0, top_y + 150.0),
        (base_x - 4.0, top_y),
        num_points=num_samples,
    )
    return pts


def compute_sway_offset(stem_t: float, elapsed: float) -> float:
    """Compute gentle horizontal wind sway (pixels) anchored at the stem base."""
    # Ramp up subtly after Phase 4 into Phase 5 final composition
    wind_strength = smoothstep(elapsed, 13.0, 17.5)
    if wind_strength <= 0.0:
        return 0.0

    primary = sine_wave(elapsed, frequency=0.22, amplitude=10.0, phase=0.0)
    secondary = sine_wave(elapsed, frequency=0.47, amplitude=3.2, phase=1.1)
    # Quadratic height factor keeps root fixed while upper stem sways naturally
    return wind_strength * (stem_t ** 1.8) * (primary + secondary)


def get_stem_point(
    stem_points: np.ndarray,
    stem_t: float,
    elapsed: float,
) -> tuple[float, float]:
    """Sample a swayed (x, y) position along the main stem for normalized t in [0, 1]."""
    clamped_t = max(0.0, min(1.0, stem_t))
    max_idx = len(stem_points) - 1
    exact_idx = clamped_t * max_idx
    idx0 = int(math.floor(exact_idx))
    idx1 = min(max_idx, idx0 + 1)
    frac = exact_idx - idx0

    px = stem_points[idx0, 0] + (stem_points[idx1, 0] - stem_points[idx0, 0]) * frac
    py = stem_points[idx0, 1] + (stem_points[idx1, 1] - stem_points[idx0, 1]) * frac
    px += compute_sway_offset(clamped_t, elapsed)
    return float(px), float(py)


def get_flower_anchor(
    stem_points: np.ndarray,
    flower: FlowerSpec,
    elapsed: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return (stem_attach_pt, flower_head_pt) for a flower, including gentle sway."""
    attach_x, attach_y = get_stem_point(stem_points, flower.stem_t, elapsed)
    head_sway = compute_sway_offset(min(1.0, flower.stem_t + 0.08), elapsed) - compute_sway_offset(
        flower.stem_t, elapsed
    )
    head_x = attach_x + flower.pedicel_offset[0] + head_sway
    head_y = attach_y + flower.pedicel_offset[1]
    return (attach_x, attach_y), (head_x, head_y)


def draw_background(surface: pygame.Surface) -> None:
    """Fill the canvas with a clean, minimalist black background."""
    surface.fill((0, 0, 0))


def _draw_curved_segment(
    surface: pygame.Surface,
    points: list[tuple[float, float]],
    base_thickness: float,
    tip_thickness: float,
    dark_color: tuple[int, int, int],
    main_color: tuple[int, int, int],
    highlight_color: tuple[int, int, int],
) -> None:
    """Draw a smooth tapered stem segment using layered green shades for depth."""
    count = len(points)
    if count < 2:
        return

    highlight_pts: list[tuple[int, int]] = []
    for i in range(count - 1):
        t = i / max(1, count - 1)
        thick = base_thickness + (tip_thickness - base_thickness) * t
        p0 = points[i]
        p1 = points[i + 1]
        ip0 = (int(round(p0[0])), int(round(p0[1])))
        ip1 = (int(round(p1[0])), int(round(p1[1])))

        # Outer shadow green for depth
        outer_w = max(2, int(round(thick + 2.0)))
        pygame.draw.line(surface, dark_color, ip0, ip1, outer_w)

        # Core stem green smoothly brightening slightly toward the top
        core_col = lerp_color(dark_color, main_color, 0.45 + 0.55 * t)
        core_w = max(1, int(round(thick)))
        pygame.draw.line(surface, core_col, ip0, ip1, core_w)

        # Smooth round joint to avoid segment gaps at bends
        if core_w >= 3:
            pygame.draw.circle(surface, core_col, ip1, max(1, core_w // 2))

        if thick >= 2.5:
            highlight_pts.append((int(round(p0[0] - thick * 0.22)), int(round(p0[1]))))

    # Subtle continuous highlight ridge along the left-facing edge
    if len(highlight_pts) >= 2:
        pygame.draw.aalines(surface, highlight_color, False, highlight_pts)


def draw_stem(
    surface: pygame.Surface,
    stem_points: np.ndarray,
    elapsed: float,
    flowers: list[FlowerSpec],
) -> None:
    """Draw the growing main green stem and the upper flower pedicels."""
    growth = ease_in_out(smoothstep(elapsed, 0.0, STEM_GROW_DURATION))
    if growth <= 0.005:
        return

    total_pts = len(stem_points)
    visible_float = max(1.0, growth * (total_pts - 1))
    visible_count = int(math.floor(visible_float)) + 1

    drawn_points: list[tuple[float, float]] = []
    for idx in range(min(total_pts, visible_count)):
        t = idx / (total_pts - 1)
        sx = float(stem_points[idx, 0]) + compute_sway_offset(t, elapsed)
        sy = float(stem_points[idx, 1])
        drawn_points.append((sx, sy))

    # Interpolate final partial tip for silky smooth sub-frame stem growth
    if visible_count < total_pts:
        frac = visible_float - (visible_count - 1)
        t_tip = visible_float / (total_pts - 1)
        idx_a = visible_count - 1
        idx_b = min(total_pts - 1, idx_a + 1)
        tip_x = (
            stem_points[idx_a, 0]
            + (stem_points[idx_b, 0] - stem_points[idx_a, 0]) * frac
            + compute_sway_offset(t_tip, elapsed)
        )
        tip_y = stem_points[idx_a, 1] + (stem_points[idx_b, 1] - stem_points[idx_a, 1]) * frac
        drawn_points.append((float(tip_x), float(tip_y)))

    _draw_curved_segment(
        surface,
        drawn_points,
        base_thickness=7.2,
        tip_thickness=2.8,
        dark_color=(36, 86, 44),
        main_color=(72, 146, 76),
        highlight_color=(112, 184, 108),
    )

    # Draw slender curved pedicels connecting upper stem to each flower bud/head
    for flower in flowers:
        ped_t = ease_in_out(
            smoothstep(elapsed, flower.bud_start - 0.55, flower.bud_start + 0.45)
        )
        if ped_t <= 0.01:
            continue

        attach_pt, head_pt = get_flower_anchor(stem_points, flower, elapsed)
        ctrl_pt = (
            attach_pt[0] + flower.pedicel_bend[0],
            attach_pt[1] + flower.pedicel_bend[1],
        )
        full_ped = sample_cubic_bezier(
            attach_pt,
            (
                attach_pt[0] + (ctrl_pt[0] - attach_pt[0]) * 0.65,
                attach_pt[1] + (ctrl_pt[1] - attach_pt[1]) * 0.65,
            ),
            (
                ctrl_pt[0] + (head_pt[0] - ctrl_pt[0]) * 0.55,
                ctrl_pt[1] + (head_pt[1] - ctrl_pt[1]) * 0.55,
            ),
            head_pt,
            num_points=20,
        )
        sub_count = max(2, int(round(ped_t * len(full_ped))))
        ped_pts = [(float(full_ped[i, 0]), float(full_ped[i, 1])) for i in range(sub_count)]
        _draw_curved_segment(
            surface,
            ped_pts,
            base_thickness=2.8,
            tip_thickness=1.8,
            dark_color=(42, 96, 48),
            main_color=(82, 156, 84),
            highlight_color=(120, 190, 114),
        )


def _draw_minimal_hud(
    surface: pygame.Surface,
    font: pygame.font.Font,
    paused: bool,
    speed: float,
    elapsed: float,
) -> None:
    """Render an unobtrusive status & controls hint at the bottom edge."""
    status_parts = []
    if paused:
        status_parts.append("PAUSED")
    if abs(speed - 1.0) > 0.01:
        status_parts.append(f"{speed:.2g}x")

    controls = "SPACE Pause  |  R Restart  |  UP/DOWN Speed  |  ESC Exit"
    hint_surf = font.render(controls, True, (58, 62, 66))
    surface.blit(hint_surf, (20, WINDOW_HEIGHT - 28))

    if status_parts:
        badge = "  •  ".join(status_parts)
        badge_surf = font.render(badge, True, (150, 156, 162))
        surface.blit(badge_surf, (WINDOW_WIDTH - badge_surf.get_width() - 20, WINDOW_HEIGHT - 28))
    elif elapsed < BLOOM_COMPLETE_TIME:
        # Tiny quiet progress indicator only while blooming
        pct = min(100, int((elapsed / BLOOM_COMPLETE_TIME) * 100))
        pct_surf = font.render(f"{pct}%", True, (58, 62, 66))
        surface.blit(pct_surf, (WINDOW_WIDTH - pct_surf.get_width() - 20, WINDOW_HEIGHT - 28))


def run_animation(max_seconds: float | None = None) -> None:
    """Initialize Pygame and run the procedural flower animation loop."""
    pygame.init()
    pygame.display.set_caption("Procedural Botanical Bloom")
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 14)

    stem_points = build_stem_curve(num_samples=120)
    leaves: list[LeafSpec] = create_leaves(rng_seed=101)
    flowers: list[FlowerSpec] = create_flowers(rng_seed=202)
    particles = create_particles(count=28, width=WINDOW_WIDTH, height=WINDOW_HEIGHT, seed=42)

    elapsed = 0.0
    speed = 1.0
    paused = False
    running = True

    while running:
        raw_dt = clock.tick(TARGET_FPS) / 1000.0
        # Clamp dt to prevent big jumps when dragging the window or resuming
        dt = min(raw_dt, 0.05)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    elapsed = 0.0
                    paused = False
                elif event.key == pygame.K_UP:
                    speed = min(4.0, round(speed * 1.25, 2))
                elif event.key == pygame.K_DOWN:
                    speed = max(0.25, round(speed / 1.25, 2))

        sim_dt = 0.0 if paused else dt * speed
        elapsed += sim_dt

        draw_background(screen)
        draw_particles(
            screen,
            particles,
            elapsed=elapsed,
            dt=sim_dt,
            width=WINDOW_WIDTH,
            height=WINDOW_HEIGHT,
        )

        # Phase 1 & Pedicels
        draw_stem(screen, stem_points, elapsed, flowers)

        # Phase 2: Leaves unfolding along the stem
        for leaf in leaves:
            # Ensure leaf only starts once stem has reached its attachment height
            stem_reach_t = leaf.stem_t * STEM_GROW_DURATION
            if elapsed >= max(leaf.start_time, stem_reach_t * 0.92):
                origin = get_stem_point(stem_points, leaf.stem_t, elapsed)
                leaf_sway = compute_sway_offset(leaf.stem_t, elapsed) * 0.003
                draw_leaf(screen, origin, leaf, elapsed, sway_angle=leaf_sway)

        # Phase 3 & 4: Flower buds and staggered blooming
        # Sort back-to-front by vertical position for clean layering
        sorted_flowers = sorted(flowers, key=lambda fl: fl.pedicel_offset[1])
        for flower in sorted_flowers:
            _, head_pt = get_flower_anchor(stem_points, flower, elapsed)
            # Wait until pedicel nearly reaches head before showing bud
            if elapsed >= flower.bud_start:
                head_sway = compute_sway_offset(flower.stem_t, elapsed) * 0.004
                draw_flower(screen, head_pt, flower, elapsed, sway_angle=head_sway)

        _draw_minimal_hud(screen, font, paused, speed, elapsed)
        pygame.display.flip()

        if max_seconds is not None and elapsed >= max_seconds:
            running = False

    pygame.quit()


if __name__ == "__main__":
    max_sec_arg: float | None = None
    if "--duration" in sys.argv:
        idx = sys.argv.index("--duration")
        if idx + 1 < len(sys.argv):
            max_sec_arg = float(sys.argv[idx + 1])
    run_animation(max_seconds=max_sec_arg)
