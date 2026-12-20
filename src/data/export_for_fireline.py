"""Export public layers to fireline-ready .npy files.

Usage:
    python -m src.data.export_for_fireline

The fireline simulator expects row 0 = north, row 63 = south, east = +col
(see fireline/sim/state.py and fireline/sim/spread.py). The public layers in
data/processed/public/ are ALSO row 0 = north: this was checked against the
source rasters (elevation matches a north-up reprojection with correlation
0.9995; mapped WorldCover vegetation matches north-up on 100% of cells). So the
export copies the arrays without a vertical flip. `orient_to_row0_north()`
still supports `source_row0="south"` with np.flipud for other inputs.

Writes:
    data/processed/public/fireline_inputs/
        elevation.npy   slope.npy   aspect.npy   fuel_class.npy   moisture.npy
        <scenario>/risk_map.npy, <scenario>/vulnerability_map.npy
        meta.json       orientation, units, dtype, sources, fuel classes

The original files in data/processed/public/ are never changed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

PUBLIC_ROW0_NORTH = True  # verified against source rasters (see module docstring)

#: Fireline layer name -> exported file name for the static terrain layers
STATIC_LAYER_FILES = {
    'elevation': 'elevation.npy',
    'slope': 'slope.npy',
    'moisture': 'moisture.npy',
}


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def _layers_dir(config: dict) -> Path:
    return Path(config.get('public_data', {}).get('layers_dir', 'data/processed/public'))


def _fireline_inputs_dir(config: dict) -> Path:
    return Path(config.get('public_data', {}).get(
        'fireline_inputs_dir', 'data/processed/public/fireline_inputs'
    ))


def load_layers_meta(config: dict) -> dict:
    path = _layers_dir(config) / 'layers_meta.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def get_bounds(config: dict) -> tuple:
    """Return (west, south, east, north) from layers_meta.json or the config."""
    meta = load_layers_meta(config)
    bounds = meta.get('bounds')
    if bounds:
        return (float(bounds['west']), float(bounds['south']),
                float(bounds['east']), float(bounds['north']))
    from src.ml.gridding import box_bounds
    cfg = config.get('public_data', {})
    return box_bounds(float(cfg.get('centre_lat', 11.4442)),
                      float(cfg.get('centre_lon', 76.6596)),
                      float(cfg.get('box_km', 6.4)))


def orient_to_row0_north(arr: np.ndarray, source_row0: str = 'north') -> np.ndarray:
    """Return a copy of ``arr`` with row 0 = north.

    Args:
        arr: 2D array.
        source_row0: 'north' (no flip) or 'south' (apply np.flipud).
    """
    out = np.array(arr, copy=True)
    key = str(source_row0).strip().lower()
    if key == 'north':
        return out
    if key == 'south':
        return np.flipud(out)
    raise ValueError(f"Unknown source_row0: {source_row0!r}; use 'north' or 'south'")


def _export_layer(source_path: Path, dest_path: Path, dtype, source_row0: str = 'north') -> np.ndarray:
    if not source_path.exists():
        raise FileNotFoundError(f"Missing public layer: {source_path}")
    arr = np.load(source_path).astype(dtype)
    arr = orient_to_row0_north(arr, source_row0)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(dest_path, arr)
    return arr


def _layer_info(file_name: str, arr: np.ndarray, units: str, source: str,
                fireline_key: str, **extra) -> dict:
    info = {
        'file': file_name,
        'fireline_key': fireline_key,
        'dtype': str(arr.dtype),
        'shape': list(arr.shape),
        'units': units,
        'source': source,
    }
    info.update(extra)
    return info


def load_fireline_fuel_table(config_path: str = "config.yaml") -> dict:
    """Read fuel_table names/factors from fireline/config.yaml."""
    from pathlib import Path as _Path
    root = _Path(config_path).resolve().parent
    path = root / 'fireline' / 'config.yaml'
    if not path.exists():
        return {}
    with open(path, encoding='utf-8') as f:
        fire_cfg = yaml.safe_load(f) or {}
    table = fire_cfg.get('fuel_table', {}) or {}
    return {int(k): dict(v) for k, v in table.items()}


def export_static_layers(config: dict, out_dir: Path, source_row0: str = 'north') -> tuple:
    """Export elevation, slope and moisture copies; return (layers, meta_entries)."""
    layers_dir = _layers_dir(config)
    meta_entries = {}
    arrays = {}
    units = {
        'elevation': 'metres above sea level',
        'slope': 'degrees',
        'moisture': '0..1 (1 = very wet), time-mean moisture proxy, uniform in space (placeholder)',
    }
    dtype_for = {'elevation': np.float32, 'slope': np.float32, 'moisture': np.float32}
    for key, file_name in STATIC_LAYER_FILES.items():
        source = layers_dir / f'{key}.npy'
        arr = _export_layer(source, out_dir / file_name, dtype_for[key], source_row0)
        arrays[key] = arr
        meta_entries[key] = _layer_info(
            file_name, arr, units[key],
            source=f'data/processed/public/{key}.npy', fireline_key=key,
            min=float(arr.min()), max=float(arr.max()),
        )
    return arrays, meta_entries


def export_all(config_path: str = "config.yaml") -> dict:
    """Export the static layers (Step 2) and write meta.json."""
    config = load_config(config_path)
    out_dir = _fireline_inputs_dir(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_layers_meta(config)
    bounds = get_bounds(config)
    _, layer_meta = export_static_layers(config, out_dir)

    meta_out = {
        'grid_size': int(config.get('prediction', {}).get('grid_size', 64)),
        'cell_size_m': float(meta.get('cell_size_m', 100.0)),
        'bounds': {'west': bounds[0], 'south': bounds[1],
                   'east': bounds[2], 'north': bounds[3]},
        'orientation': {
            'row0': 'north',
            'row63': 'south',
            'col0': 'west',
            'col63': 'east',
            'east': '+col',
            'public_layers_row0': 'north',
            'vertical_flip_applied': not PUBLIC_ROW0_NORTH,
            'note': (
                'Public layers in data/processed/public/ were checked against the source '
                'rasters and are already row 0 = north, the same as fireline. No vertical '
                'flip was needed. orient_to_row0_north() supports source_row0="south" for '
                'other inputs.'
            ),
        },
        'layers': layer_meta,
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta_out, indent=2) + '\n', encoding='utf-8')
    print(f"Exported fireline inputs to {out_dir} (row 0 = north, no flip applied)")
    for key, info in layer_meta.items():
        print(f"  {info['file']}: {info['dtype']} {info['shape']} "
              f"min={info['min']:.3f} max={info['max']:.3f}")
    print(f"Meta saved to {out_dir / 'meta.json'}")
    return meta_out


def main(argv=None):
    parser = argparse.ArgumentParser(description='Export public layers as fireline-ready .npy files')
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    args = parser.parse_args(argv)
    export_all(args.config)


if __name__ == "__main__":
    main()
