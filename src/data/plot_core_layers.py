"""Plot the CORE 64x64 layers to docs/core_layers.png (north up)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.core.load_core import to_engine_orientation


def main(output_path: str = "docs/core_layers.png",
         layers_dir: str = "data/processed/core") -> str:
    d = Path(layers_dir)
    elevation = to_engine_orientation(np.load(d / "elevation.npy"))
    slope = to_engine_orientation(np.load(d / "slope.npy"))
    fuel_density = to_engine_orientation(np.load(d / "fuel_density.npy"))
    fuel_moisture = to_engine_orientation(np.load(d / "fuel_moisture.npy"))
    burnable = to_engine_orientation(np.load(d / "burnable.npy"))
    wind_u = to_engine_orientation(np.load(d / "wind_u.npy"))
    wind_v = to_engine_orientation(np.load(d / "wind_v.npy"))
    wind_speed = np.hypot(wind_u, wind_v)

    extent = [0, 6.4, 0, 6.4]
    panels = [
        ("Elevation (m)", elevation, "terrain"),
        ("Slope (deg)", slope, "cividis"),
        ("Fuel density", fuel_density, "YlGn"),
        ("Fuel moisture", fuel_moisture, "Blues"),
        ("Burnable", burnable, "Greys"),
        ("Mean wind speed (m/s)", wind_speed, "viridis"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (title, arr, cmap) in zip(axes.ravel(), panels):
        im = ax.imshow(arr, origin="upper", extent=extent, cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("x (km)")
        ax.set_ylabel("y (km, north up)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Quiver on the mean-wind panel (last axis).
    last = axes.ravel()[-1]
    step = 4
    yy, xx = np.mgrid[0:64:step, 0:64:step]
    # Convert cell indices to km centres.
    xkm = (xx + 0.5) / 64.0 * 6.4
    ykm = (63.5 - yy) / 64.0 * 6.4  # north up
    last.quiver(xkm, ykm, wind_u[::step, ::step], wind_v[::step, ::step],
                color="white", scale=50)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


if __name__ == "__main__":
    print(main())
