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


def load_worldcover_codes(config: dict) -> np.ndarray:
    """Resample the cached WorldCover window to the 64x64 grid with NEAREST."""
    from src.ml.gridding import grid_raster_to_grid

    source_dir = Path(config.get('public_data', {}).get('output_dir', 'data/supplementary'))
    path = source_dir / 'landcover_worldcover.tif'
    if not path.exists():
        raise FileNotFoundError(
            f"Missing land cover file: {path}. Run python -m src.data.fetch_public first."
        )
    import rasterio
    with rasterio.open(path) as src:
        band = src.read(1)
        transform = src.transform
        crs = src.crs
    grid_size = int(config.get('prediction', {}).get('grid_size', 64))
    bounds = get_bounds(config)
    codes = grid_raster_to_grid(
        band, transform, crs, bounds, grid_size, resampling='nearest', nodata=None
    )
    return np.rint(codes).astype(int)


def worldcover_to_fuel_class(codes: np.ndarray,
                             mapping: dict,
                             default: int = 0) -> np.ndarray:
    """Map WorldCover class codes to fireline fuel classes (int8, 0-4)."""
    clean_map = {int(k): int(v) for k, v in mapping.items()}
    for code, cls in clean_map.items():
        if cls < 0 or cls > 4:
            raise ValueError(
                f"fuel_class_map[{code}] = {cls} is invalid; fireline fuel classes are 0-4"
            )
    default = int(default)
    if default < 0 or default > 4:
        raise ValueError(f"fuel_class_default = {default} is invalid; use 0-4")
    codes_int = np.rint(np.asarray(codes)).astype(int)
    out = np.full(codes_int.shape, default, dtype=np.int8)
    for code, cls in clean_map.items():
        out[codes_int == code] = cls
    return out


def compute_fuel_classes(config: dict) -> tuple:
    """Return (fuel_class int8, fractions dict, counts dict, codes)."""
    cfg = config.get('public_data', {})
    mapping = cfg.get('fuel_class_map', {}) or {}
    default = int(cfg.get('fuel_class_default', 0))
    codes = load_worldcover_codes(config)
    fuel = worldcover_to_fuel_class(codes, mapping, default)
    total = fuel.size
    counts = {int(cls): int((fuel == cls).sum()) for cls in range(5)}
    fractions = {cls: count / total for cls, count in counts.items()}
    return fuel, fractions, counts, codes


def compute_aspect(elevation: np.ndarray, row0_north: bool = True) -> tuple:
    """Aspect from an elevation grid using the fireline convention.

    Convention (fireline/sim/state.py, fireline/README_sim.md): downslope
    direction in degrees clockwise from north (0 = north, 90 = east,
    180 = south, 270 = west), range [0, 360).

    With row 0 = north, increasing row goes south. Elevation gradient
    (d_row, d_col) gives downslope vector (east = -d_col, north = +d_row), so
    bearing = atan2(-d_col, d_row). Flat cells (zero gradient) get aspect 0.0
    explicitly.

    Returns:
        (aspect float32, flat_mask bool)
    """
    elev = np.asarray(elevation, dtype=np.float64)
    d_row, d_col = np.gradient(elev)
    if row0_north:
        aspect = np.degrees(np.arctan2(-d_col, d_row)) % 360.0
    else:
        aspect = np.degrees(np.arctan2(-d_col, -d_row)) % 360.0
    flat = np.hypot(d_row, d_col) < 1e-9
    aspect = np.where(flat, 0.0, aspect)
    return aspect.astype(np.float32), flat


def export_scenario_layers(config: dict, out_dir: Path, fuel_class: np.ndarray,
                           source_row0: str = 'north') -> dict:
    """Copy per-scenario risk_map and vulnerability_map into fireline_inputs/<scenario>/.

    Non-burnable cells (fuel_class == 0) are set to zero risk and zero
    vulnerability so the fireline fuel classes and the risk maps agree.
    """
    outputs_root = Path(config.get('outputs', {}).get(
        'dir', 'data/processed/public/outputs'
    ))
    if not outputs_root.exists():
        raise FileNotFoundError(
            f"Missing public outputs folder: {outputs_root}. "
            "Run python -m src.ml.public_outputs first."
        )
    scenarios = sorted(p.name for p in outputs_root.iterdir()
                       if p.is_dir() and (p / 'risk_map.npy').exists())
    if not scenarios:
        raise FileNotFoundError(f"No scenario outputs in {outputs_root}")

    non_burnable = np.asarray(fuel_class) == 0
    scenario_meta = {}
    for scenario in scenarios:
        folder = outputs_root / scenario
        scenario_meta[scenario] = {}
        for key in ('risk_map', 'vulnerability_map'):
            source_path = folder / f'{key}.npy'
            if not source_path.exists():
                raise FileNotFoundError(f"Missing scenario output: {source_path}")
            arr = np.load(source_path).astype(np.float32)
            arr = orient_to_row0_north(arr, source_row0)
            arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
            masked = int(((arr != 0.0) & non_burnable).sum())
            arr[non_burnable] = 0.0
            dest = out_dir / scenario / f'{key}.npy'
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.save(dest, arr)
            scenario_meta[scenario][key] = {
                'file': f'{scenario}/{key}.npy',
                'dtype': str(arr.dtype),
                'shape': list(arr.shape),
                'range': [0.0, 1.0],
                'min': float(arr.min()),
                'max': float(arr.max()),
                'mean': float(arr.mean()),
                'source': f'data/processed/public/outputs/{scenario}/{key}.npy',
                'masked_non_burnable_cells': masked,
            }
            print(f"  {scenario}/{key}.npy: float32 {list(arr.shape)} min={float(arr.min()):.4f} "
                  f"max={float(arr.max()):.4f} (zeroed {masked} non-burnable cells)")
    return scenario_meta


def write_fireline_docs(config: dict, meta_out: dict, doc_path: str = "docs/fireline_inputs.md") -> str:
    """Write the ready-to-paste fireline config snippet and notes."""
    scenario_names = list(meta_out.get('scenarios', {}).keys())
    primary = 'windy_dry' if 'windy_dry' in scenario_names else (
        scenario_names[0] if scenario_names else 'windy_dry'
    )
    base = 'data/processed/public/fireline_inputs'
    lines = []
    lines.append('# Fireline inputs (Nilgiris test box)\n')
    lines.append('Generated by `python -m src.data.export_for_fireline`.\n')
    lines.append('## Orientation\n')
    lines.append('- Exported files: **row 0 = north**, row 63 = south, col 0 = west, east = +col.\n')
    lines.append('- The public layers in `data/processed/public/` are also row 0 = north. This was '
                 'checked against the source rasters (elevation correlation 0.9995, mapped '
                 'WorldCover vegetation exact on 100% of cells), so no `np.flipud` was applied; '
                 'flipping would make the inputs south-up. `orient_to_row0_north()` supports '
                 '`source_row0="south"` for other inputs.\n')
    lines.append('- Fireline expects row 0 = north and east = +col (`fireline/sim/state.py`, '
                 '`fireline/sim/spread.py`). Ignition cells in `fireline/config.yaml` are '
                 '`[row, col]` in the same north-up order.\n')
    lines.append('## Layers\n')
    lines.append('| File | Fireline key | Dtype | Shape | Units / meaning | Source |\n')
    lines.append('|---|---|---|---|---|---|\n')
    order = ['elevation', 'slope', 'aspect', 'fuel_class', 'moisture']
    for key in order:
        info = meta_out['layers'].get(key)
        if not info:
            continue
        lines.append(f"| `{info['file']}` | `{info['fireline_key']}` | {info['dtype']} | "
                     f"{info['shape'][0]}x{info['shape'][1]} | {info['units']} | {info['source']} |\n")
    lines.append('\n## Fuel classes (`fuel_class.npy`, fireline key `vegetation`)\n')
    fuel = meta_out['layers'].get('fuel_class')
    if fuel:
        lines.append('| Class | Name | spread_factor | burn_steps | Cells | Fraction |\n')
        lines.append('|---|---|---|---|---|---|\n')
        for cls in range(5):
            row = fuel['classes'][str(cls)]
            lines.append(f"| {cls} | {row['name']} | {row['spread_factor']} | {row['burn_steps']} | "
                         f"{row['count']} | {row['fraction'] * 100:.1f}% |\n")
        lines.append('\n- Source: ESA WorldCover 2021 v200 cached window '
                     '`data/supplementary/landcover_worldcover.tif`, nearest resampling to 64x64, '
                     'mapped with `public_data.fuel_class_map` in `config.yaml`.\n')
        lines.append('- **Class 3 (eucalyptus/pine plantation) is unused**: WorldCover has no species '
                     'split, so class 3 is not assigned (0 cells).\n')
        lines.append('- **Tea estates**: WorldCover maps tea estates to cropland (class 40), which is '
                     'mapped to fuel class 1 (grass). Change `public_data.fuel_class_map[40]` to '
                     '`3` if a plantation class is wanted for tea estates.\n')
        lines.append('- Built-up (50), bare (60), snow (70), water (80) and wetlands (90) map to '
                     'class 0 (non-burnable). Shrubland (20) maps to class 4, but this window has no '
                     'shrubland cells.\n')
    lines.append('\n## Aspect\n')
    asc = meta_out.get('aspect_convention', {})
    lines.append(f"- Convention: {asc.get('meaning')}, {asc.get('units')}; range "
                 f"{asc.get('range')}. Flat cells: {asc.get('flat_cells')} "
                 f"({asc.get('flat_cell_count')} cells).\n")
    lines.append('- Computed from the 64x64 elevation grid with `np.gradient`. Aspect is stored in '
                 'the state but the current fireline spread rule does not use it '
                 '(slope_factor uses elevation differences directly).\n')
    lines.append('\n## Moisture placeholder\n')
    lines.append('- `moisture.npy` is the time-mean moisture proxy from the public weather series. '
                 'It is uniform in space and is a placeholder until a spatial moisture layer exists.\n')
    if meta_out.get('scenarios'):
        lines.append('\n## Scenario layers\n')
        lines.append('Copied from `data/processed/public/outputs/<scenario>/`, clipped to 0..1, '
                     'with risk and vulnerability zeroed on non-burnable fuel_class 0 cells.\n')
        lines.append('| Scenario | risk_map | vulnerability_map |\n|---|---|---|\n')
        for name in scenario_names:
            info = meta_out['scenarios'][name]
            lines.append(f"| {name} | `{info['risk_map']['file']}` | "
                         f"`{info['vulnerability_map']['file']}` |\n")
        lines.append('\n## Ready-to-paste fireline config\n')
        lines.append('Merge this into `fireline/config.yaml` (`layers` is empty by default). Paths '
                     'are relative to the repository root; run fireline from the repo root (e.g. '
                     '`python fireline/run_demo.py`), or prefix paths with `../` if you run from '
                     'inside `fireline/`.\n')
        for name in scenario_names:
            label = f'for scenario `{name}`' + (' (default)' if name == primary else '')
            lines.append(f'\n`layers:` block {label}:\n')
            lines.append('```yaml\n')
            lines.append('layers:\n')
            lines.append(f'  elevation: {base}/elevation.npy\n')
            lines.append(f'  slope: {base}/slope.npy\n')
            lines.append(f'  aspect: {base}/aspect.npy\n')
            lines.append(f'  vegetation: {base}/fuel_class.npy\n')
            lines.append(f'  moisture: {base}/moisture.npy\n')
            lines.append(f'  risk_map: {base}/{name}/risk_map.npy\n')
            lines.append(f'  vulnerability_map: {base}/{name}/vulnerability_map.npy\n')
            lines.append('```\n')
        lines.append('\n`spread_prior` is optional in fireline (2D, 64x64). It is not exported as a static '
                     'layer: the public spread prior is per step and has 8 directions per cell '
                     '(`spread_prior_example_step.npy`), so the simulator should compute it each '
                     'step with `src.ml.public_outputs.compute_spread_prior`.\n')
    lines.append('\nSources and licences: see `docs/data_sources.md`.\n')

    path = Path(doc_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(lines), encoding='utf-8')
    return str(path)


def export_all(config_path: str = "config.yaml") -> dict:
    """Export the static, fuel-class, aspect and scenario layers; write meta.json and docs."""
    config = load_config(config_path)
    out_dir = _fireline_inputs_dir(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_layers_meta(config)
    bounds = get_bounds(config)
    static_arrays, layer_meta = export_static_layers(config, out_dir)

    # Aspect from the exported (row 0 = north) elevation
    aspect, flat = compute_aspect(static_arrays['elevation'], row0_north=True)
    np.save(out_dir / 'aspect.npy', aspect)
    layer_meta['aspect'] = _layer_info(
        'aspect.npy', aspect,
        'degrees clockwise from north (0 = north, 90 = east, 180 = south, 270 = west); '
        'downslope direction',
        source='computed from data/processed/public/fireline_inputs/elevation.npy',
        fireline_key='aspect',
        min=float(aspect.min()), max=float(aspect.max()),
        flat_cell_count=int(flat.sum()),
        flat_cell_value=0.0,
    )

    # Fuel classes from the cached WorldCover window (nearest resampling)
    fuel, fractions, counts, source_codes = compute_fuel_classes(config)
    np.save(out_dir / 'fuel_class.npy', fuel)
    fuel_table = load_fireline_fuel_table(config_path)
    classes_meta = {}
    for cls in range(5):
        row = fuel_table.get(cls, {})
        classes_meta[str(cls)] = {
            'name': row.get('name', ''),
            'spread_factor': row.get('spread_factor'),
            'burn_steps': row.get('burn_steps'),
            'count': counts[cls],
            'fraction': fractions[cls],
        }
    layer_meta['fuel_class'] = _layer_info(
        'fuel_class.npy', fuel,
        'fireline fuel class id 0-4 (0 = non-burnable); mapped from ESA WorldCover 2021',
        source='data/supplementary/landcover_worldcover.tif (nearest resampling to 64x64)',
        fireline_key='vegetation',
        min=int(fuel.min()), max=int(fuel.max()),
        classes=classes_meta,
        unused_class=3,
        unused_class_reason=(
            'WorldCover has no species split, so class 3 '
            '(eucalyptus_pine_plantation) is not assigned'
        ),
        source_worldcover_codes=sorted(int(c) for c in np.unique(source_codes)),
        notes=[
            'Tea estates are WorldCover cropland (40) and map to fuel class 1 (grass); '
            'change public_data.fuel_class_map[40] to 3 if a plantation class is wanted.',
            'WorldCover codes 50, 60, 70, 80 and 90 map to fuel class 0 (non-burnable).',
        ],
    )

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
        'aspect_convention': {
            'meaning': 'downslope direction (direction the slope faces)',
            'units': 'degrees clockwise from north (0 = north, 90 = east, 180 = south, 270 = west)',
            'range': [0.0, 360.0],
            'flat_cells': 'aspect = 0.0',
            'flat_cell_count': int(flat.sum()),
            'note': 'Aspect is stored by fireline but is not used by its current spread rule '
                    '(slope_factor uses elevation differences directly).',
        },
        'layers': layer_meta,
    }

    # Per-scenario risk_map and vulnerability_map (row 0 = north already)
    meta_out['scenarios'] = export_scenario_layers(config, out_dir, fuel)
    (out_dir / 'meta.json').write_text(json.dumps(meta_out, indent=2) + '\n', encoding='utf-8')
    print(f"Exported fireline inputs to {out_dir} (row 0 = north, no flip applied)")
    for key, info in layer_meta.items():
        if key == 'fuel_class':
            print(f"  fuel_class.npy: int8 {list(fuel.shape)}")
            for cls in range(5):
                entry = classes_meta[str(cls)]
                print(f"    class {cls} ({entry['name']}): {entry['fraction'] * 100:5.1f}% "
                      f"({entry['count']} cells)")
        elif key == 'aspect':
            print(f"  aspect.npy: float32 {list(aspect.shape)} "
                  f"min={float(aspect.min()):.2f} max={float(aspect.max()):.2f} "
                  f"flat_cells={int(flat.sum())}")
        else:
            print(f"  {info['file']}: {info['dtype']} {info['shape']} "
                  f"min={info['min']:.3f} max={info['max']:.3f}")
    print(f"Meta saved to {out_dir / 'meta.json'}")
    doc = write_fireline_docs(config, meta_out)
    print(f"Docs saved to {doc}")
    return meta_out


def main(argv=None):
    parser = argparse.ArgumentParser(description='Export public layers as fireline-ready .npy files')
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    args = parser.parse_args(argv)
    export_all(args.config)


if __name__ == "__main__":
    main()
