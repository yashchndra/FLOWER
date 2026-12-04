# Animated Procedural Flower Using Python

A lightweight, minimalist botanical illustration animated procedurally in Python using **Pygame**, **NumPy**, `math`, and `random`—without external images, textures, or 3D engines.

## Features

- **Phase 1 (0–3s)**: Slender, organically curved green stem grows upward with layered green shading.
- **Phase 2 (2.5–7.5s)**: Six elongated botanical leaves unfold one by one with shaded halves and central veins.
- **Phase 3 (6.4–9.5s)**: Slender pedicels extend near the upper stem and compact pink flower buds appear.
- **Phase 4 (9.3–17s)**: Five white-and-pink flowers bloom progressively with layered Bézier petals and golden-pink centers.
- **Phase 5 (17s+)**: Gentle wind-sway animation across the completed flowering plant with subtle drifting particles on a black canvas.

## Project Structure

```text
flower_animation/
├── main.py           # Window setup, stem rendering, main loop, and keyboard controls
├── flowers.py        # Petal Bézier shapes, buds, bloom progression, and flower centers
├── leaves.py         # Leaf geometry, unfolding easing, and vein rendering
├── animation.py      # Easing functions, Bézier sampling, and floating particles
├── requirements.txt  # Python dependencies
└── README.md         # Setup and usage guide
```

## Installation

1. Ensure **Python 3.10+** is installed.
2. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Running the Animation

```bash
python main.py
```

## Controls

| Key | Action |
| --- | --- |
| `SPACE` | Pause / Resume animation |
| `R` | Restart animation from the beginning |
| `UP` | Increase animation speed (up to 4x) |
| `DOWN` | Decrease animation speed (down to 0.25x) |
| `ESC` | Exit |
