"""Profile data files without modifying them.

Usage:
    python -m src.ml.profile_data <path>

<path> can be a CSV, Excel, JSON or GeoTIFF file, or a folder (searched
recursively) containing such files. A markdown report is written to
docs/data_profile.md (override with --output).

The profiler only reads the data. It reports, per file: shape, column names
and dtypes, missing values per column, duplicate rows, numeric min/max/mean,
unit hints from names and value ranges, mixed-type columns, date columns with
their range and time-step spacing, raster CRS/resolution/extent, and an
"Issues found" section.
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

TABLE_SUFFIXES = {'.csv', '.xlsx', '.xls', '.json'}
RASTER_SUFFIXES = {'.tif', '.tiff'}
SUPPORTED_SUFFIXES = TABLE_SUFFIXES | RASTER_SUFFIXES

# Tables larger than this are profiled on a random sample
LARGE_TABLE_THRESHOLD = 1_000_000
DEFAULT_SAMPLE_SIZE = 100_000
DEFAULT_SAMPLE_SEED = 42

NON_NEGATIVE_TOKENS = (
    'speed', 'area', 'count', 'distance', 'precip', 'rain', 'burned',
    'cost', 'resource', 'population', 'elevation', 'altitude',
)


def discover_files(path: str) -> list:
    """Return supported files for a file or folder path (folder is recursive)."""
    p = Path(path)
    if p.is_dir():
        files = sorted(
            f for f in p.rglob('*')
            if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES
        )
        if not files:
            raise ValueError(f"No supported files found under {p}")
        return files
    if p.is_file():
        if p.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(
                f"Unsupported file type: {p.suffix}. Supported: "
                f"{', '.join(sorted(SUPPORTED_SUFFIXES))}"
            )
        return [p]
    raise FileNotFoundError(f"Path not found: {p}")


def _count_csv_rows(path: Path) -> int:
    """Count data rows in a CSV file without loading it into memory."""
    with open(path, 'rb') as f:
        lines = sum(1 for _ in f)
    return max(lines - 1, 0)


def _sample_csv(path: Path, total_rows: int, sample_size: int, seed: int) -> pd.DataFrame:
    """Randomly sample rows from a large CSV by reading it in chunks."""
    rng = np.random.default_rng(seed)
    fraction = min(1.0, sample_size / max(total_rows, 1))
    kept = []
    chunk_size = 200_000
    for chunk in _read_csv(path, chunksize=chunk_size, low_memory=False):
        mask = rng.random(len(chunk)) < fraction
        if mask.any():
            kept.append(chunk.loc[mask])
    sample = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame()
    if sample.empty:
        sample = pd.read_csv(path, nrows=min(sample_size, max(total_rows, 1)))
    elif len(sample) > sample_size:
        sample = sample.sample(n=sample_size, random_state=seed).reset_index(drop=True)
    return sample


def _apply_sample_limit(df: pd.DataFrame, sample_threshold: int,
                        sample_size: int, seed: int):
    """Return (df, sample_info). Sample the dataframe when it is too large."""
    total = len(df)
    if total <= sample_threshold:
        return df, None
    n = min(sample_size, total)
    sampled = df.sample(n=n, random_state=seed).reset_index(drop=True)
    info = {
        'total_rows': int(total),
        'sample_rows': int(n),
        'threshold': int(sample_threshold),
        'seed': int(seed),
    }
    return sampled, info


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """
    Read a CSV file read-only with fallbacks for messy files.

    Tries UTF-8, then latin-1. If field counts are uneven or the bytes are
    not valid text, retries with the Python engine and skips malformed lines.
    Raises the last error if all attempts fail.
    """
    base = {k: v for k, v in kwargs.items() if k != 'encoding'}
    last_error = None
    for encoding in ('utf-8', 'latin-1'):
        try:
            return pd.read_csv(path, encoding=encoding, **base)
        except (UnicodeDecodeError, pd.errors.ParserError,
                pd.errors.EmptyDataError, ValueError) as exc:
            last_error = exc
    tolerant = {k: v for k, v in base.items() if k != 'low_memory'}
    try:
        return pd.read_csv(
            path, encoding='utf-8', encoding_errors='replace',
            engine='python', on_bad_lines='skip', **tolerant,
        )
    except Exception:
        raise last_error


def _stringify_nested(df: pd.DataFrame, max_len: int = 160) -> pd.DataFrame:
    """Replace nested dict/list cell values with short JSON text previews."""
    def text_of(value):
        if not isinstance(value, (dict, list)):
            return value
        text = json.dumps(value, ensure_ascii=False)
        return text if len(text) <= max_len else text[:max_len - 3] + '...'

    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(text_of)
    return out


def _count_json_keys(obj, cap: int = 250) -> int:
    """Count nested dict keys, stopping once the cap is passed."""
    count = 0
    stack = [obj]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            for key, value in current.items():
                count += 1
                if count > cap:
                    return count
                if isinstance(value, (dict, list)):
                    stack.append(value)
        elif isinstance(current, list):
            stack.extend(v for v in current if isinstance(v, (dict, list)))
    return count


def _json_summary_table(data: dict) -> pd.DataFrame:
    """One row per top-level key with its type and a short text preview."""
    rows = []
    for key, value in data.items():
        if isinstance(value, (dict, list)):
            preview = json.dumps(value, ensure_ascii=False)
        else:
            preview = str(value)
        if len(preview) > 160:
            preview = preview[:157] + '...'
        rows.append({
            'key': key,
            'value_type': type(value).__name__,
            'preview': preview,
        })
    return pd.DataFrame(rows, columns=['key', 'value_type', 'preview'])


def _load_json_table(path: Path) -> pd.DataFrame:
    """Load any JSON document as a DataFrame (tables, objects or plain lists)."""
    try:
        text = path.read_text(encoding='utf-8-sig')
    except UnicodeDecodeError:
        text = path.read_text(encoding='latin-1')
    data = json.loads(text)

    if isinstance(data, dict):
        list_values = [v for v in data.values() if isinstance(v, list)]
        if (len(list_values) == 1 and list_values[0]
                and all(isinstance(item, dict) for item in list_values[0])):
            data = list_values[0]
        elif _count_json_keys(data) > 250:
            # Very large nested object (e.g. a schema): profile the top keys
            # instead of flattening tens of thousands of columns.
            return _json_summary_table(data)
        else:
            data = [data]

    if isinstance(data, list):
        if data and all(isinstance(item, dict) for item in data):
            df = pd.json_normalize(data)
        else:
            df = pd.DataFrame({
                'value': [
                    json.dumps(v, ensure_ascii=False)
                    if isinstance(v, (dict, list)) else v
                    for v in data
                ]
            })
    elif isinstance(data, dict):
        df = pd.json_normalize([data])
    else:
        df = pd.DataFrame({'value': [data]})
    return _stringify_nested(df)


def load_table(path: Path, sample_threshold: int = LARGE_TABLE_THRESHOLD,
               sample_size: int = DEFAULT_SAMPLE_SIZE,
               sample_seed: int = DEFAULT_SAMPLE_SEED):
    """
    Load a CSV, Excel or JSON file into a DataFrame (read-only).

    Tables with more than sample_threshold rows are loaded as a random sample.
    Returns (dataframe, sample_info) where sample_info is None when not sampled.
    """
    suffix = path.suffix.lower()
    if suffix == '.csv':
        total_rows = _count_csv_rows(path)
        if total_rows > sample_threshold:
            sample = _sample_csv(path, total_rows, sample_size, sample_seed)
            info = {
                'total_rows': int(total_rows),
                'sample_rows': int(len(sample)),
                'threshold': int(sample_threshold),
                'seed': int(sample_seed),
            }
            return sample, info
        return _read_csv(path, low_memory=False), None

    if suffix in ('.xlsx', '.xls'):
        return _apply_sample_limit(pd.read_excel(path), sample_threshold,
                                   sample_size, sample_seed)

    if suffix == '.json':
        df = _load_json_table(path)
        return _apply_sample_limit(df, sample_threshold, sample_size, sample_seed)

    raise ValueError(f"Not a table file: {path}")


def _fmt_num(value) -> str:
    """Format a number compactly for a markdown table."""
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return str(value)
    v = float(value)
    if v == 0:
        return '0'
    if abs(v) >= 1e5 or abs(v) < 1e-3:
        return f"{v:.4g}"
    return f"{v:.4f}".rstrip('0').rstrip('.')


def _fmt_timedelta(td) -> str:
    """Format a pandas Timedelta as days, hours, minutes or seconds."""
    total = td.total_seconds()
    if total == 0:
        return '0'
    if total % 86400 == 0:
        return f"{total / 86400:.0f} day(s)"
    if total % 3600 == 0:
        return f"{total / 3600:.0f} hour(s)"
    if total % 60 == 0:
        return f"{total / 60:.0f} minute(s)"
    return f"{total:.1f} second(s)"


def _try_parse_dates(series: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(series, errors='coerce')
    except Exception:
        try:
            return pd.to_datetime(series, errors='coerce', format='mixed')
        except Exception:
            return pd.Series([pd.NaT] * len(series), index=series.index)


def detect_date_columns(df: pd.DataFrame) -> list:
    """Find datetime columns (native or string/numeric-looking date strings)."""
    found = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            parsed = _try_parse_dates(s)
        elif pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        else:
            non_null = s.dropna()
            if non_null.empty:
                continue
            as_text = non_null.astype(str)
            looks_date = as_text.str.contains(r'[-/:T]', regex=True).mean()
            if looks_date < 0.8:
                continue
            parsed = _try_parse_dates(s)
            if parsed.notna().mean() < 0.8:
                continue

        valid = parsed.dropna()
        if valid.empty:
            continue
        unique_sorted = pd.Series(valid.unique()).sort_values().reset_index(drop=True)
        info = {
            'column': col,
            'count': int(valid.size),
            'unique': int(len(unique_sorted)),
            'start': unique_sorted.iloc[0],
            'end': unique_sorted.iloc[-1],
            'duplicates': int(valid.duplicated().sum()),
            'irregular': False,
            'step': None,
            'step_min': None,
            'step_max': None,
        }
        if len(unique_sorted) >= 2:
            diffs = unique_sorted.diff().dropna()
            info['step'] = diffs.mode().iloc[0]
            info['step_min'] = diffs.min()
            info['step_max'] = diffs.max()
            info['irregular'] = bool(diffs.nunique() > 1)
        found.append(info)
    return found


def detect_mixed_types(df: pd.DataFrame) -> list:
    """Find object/string columns that mix numeric-like and text-like values."""
    mixed = []
    for col in df.columns:
        s = df[col].dropna()
        if s.empty:
            continue
        if (pd.api.types.is_numeric_dtype(df[col])
                or pd.api.types.is_datetime64_any_dtype(df[col])
                or pd.api.types.is_bool_dtype(df[col])):
            continue
        as_num = pd.to_numeric(s, errors='coerce')
        numeric_like = int(as_num.notna().sum())
        text_like = int(len(s) - numeric_like)
        if numeric_like > 0 and text_like > 0:
            type_counts = s.map(lambda v: type(v).__name__).value_counts().to_dict()
            mixed.append({
                'column': col,
                'numeric_like': numeric_like,
                'text_like': text_like,
                'types': type_counts,
            })
    return mixed


def detect_unit_hints(df: pd.DataFrame) -> list:
    """Suggest unit mismatches from column names and numeric value ranges."""
    hints = []
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        values = df[col].dropna()
        if values.empty:
            continue
        name = col.lower()
        vmin, vmax = float(values.min()), float(values.max())

        # Name-based hints
        if 'fahrenheit' in name or re.search(r'(^|[^a-z])\(?f\)?$', name) and 'temp' in name:
            hints.append(f"`{col}`: column name suggests Fahrenheit")
        if 'celsius' in name:
            hints.append(f"`{col}`: column name suggests Celsius")
        if 'km/h' in name or 'kmh' in name or 'kph' in name:
            hints.append(f"`{col}`: column name suggests km/h")
        if 'm/s' in name or 'm_s' in name:
            hints.append(f"`{col}`: column name suggests m/s")
        if 'feet' in name or name.endswith('_ft') or '(ft)' in name:
            hints.append(f"`{col}`: column name suggests feet")
        if 'meters' in name or name.endswith('_m') and ('elev' in name or 'alt' in name):
            hints.append(f"`{col}`: column name suggests metres")

        # Value-range hints
        if 'temp' in name:
            if vmax > 60:
                hints.append(
                    f"`{col}`: values reach {_fmt_num(vmax)} (> 60). Likely Fahrenheit "
                    f"or mixed units; convert F to C with (F - 32) * 5 / 9"
                )
            if vmin < -90:
                hints.append(f"`{col}`: minimum {_fmt_num(vmin)} is below -90 C; check units")
        if 'wind' in name and 'speed' in name:
            if vmax > 50:
                hints.append(
                    f"`{col}`: values reach {_fmt_num(vmax)} (> 50). Likely km/h or mph; "
                    f"convert km/h to m/s with / 3.6"
                )
        if ('elev' in name or 'altitude' in name):
            if vmax > 5000:
                hints.append(
                    f"`{col}`: values reach {_fmt_num(vmax)} (> 5000). Likely feet; "
                    f"convert feet to metres with * 0.3048"
                )
        if 'humid' in name:
            if vmax <= 1.0 and vmin >= 0.0:
                hints.append(
                    f"`{col}`: values are between 0 and 1. Likely a fraction; "
                    f"multiply by 100 for percent"
                )
            elif vmax > 100 or vmin < 0:
                hints.append(
                    f"`{col}`: values span {_fmt_num(vmin)} to {_fmt_num(vmax)}; "
                    f"percent humidity must stay in 0-100"
                )
    return hints


def _table_sections(df: pd.DataFrame, sample_info: dict = None) -> tuple:
    """Profile a dataframe and return (markdown_text, issues_list)."""
    issues = []
    lines = []

    # Overview
    lines.append('### Shape and duplicate rows')
    lines.append('')
    lines.append(f"- Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    if sample_info:
        lines.append(
            f"- Large table: {sample_info['total_rows']:,} rows is over the "
            f"{sample_info['threshold']:,}-row limit. Statistics below come from a "
            f"random sample of {sample_info['sample_rows']:,} rows "
            f"(seed {sample_info['seed']})."
        )
    duplicate_count = int(df.duplicated().sum())
    lines.append(f"- Duplicate rows: {duplicate_count}")
    if duplicate_count > 0:
        issues.append(f"{duplicate_count} duplicate row(s)")
    lines.append('')

    # Columns, dtypes and missing values
    lines.append('### Columns and dtypes')
    lines.append('')
    lines.append('| Column | Dtype | Missing | Missing % |')
    lines.append('|---|---|---|---|')
    for col in df.columns:
        missing = int(df[col].isna().sum())
        pct = (missing / len(df) * 100.0) if len(df) else 0.0
        lines.append(f"| {col} | {df[col].dtype} | {missing} | {pct:.1f}% |")
    lines.append('')
    lines.append(f"- Total missing values: {int(df.isna().sum().sum())}")
    lines.append('')

    # Numeric summary
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    lines.append('### Numeric summary')
    lines.append('')
    if numeric_cols:
        lines.append('| Column | Min | Max | Mean |')
        lines.append('|---|---|---|---|')
        for col in numeric_cols:
            s = df[col].dropna()
            if s.empty:
                lines.append(f"| {col} | - | - | - |")
            else:
                lines.append(
                    f"| {col} | {_fmt_num(s.min())} | {_fmt_num(s.max())} | "
                    f"{_fmt_num(s.mean())} |"
                )
    else:
        lines.append('- No numeric columns')
    lines.append('')

    # Unit hints
    units = detect_unit_hints(df)
    lines.append('### Unit hints (name or value range)')
    lines.append('')
    if units:
        for hint in units:
            lines.append(f"- {hint}")
    else:
        lines.append('- None detected')
    lines.append('')

    # Mixed types
    mixed = detect_mixed_types(df)
    lines.append('### Mixed-type columns')
    lines.append('')
    if mixed:
        lines.append('| Column | Numeric-like values | Text-like values | Python types |')
        lines.append('|---|---|---|---|')
        for item in mixed:
            types_text = ', '.join(f"{k}: {v}" for k, v in item['types'].items())
            lines.append(
                f"| {item['column']} | {item['numeric_like']} | {item['text_like']} | "
                f"{types_text} |"
            )
    else:
        lines.append('- None detected')
    lines.append('')

    # Date columns
    dates = detect_date_columns(df)
    lines.append('### Date columns')
    lines.append('')
    if dates:
        lines.append('| Column | Rows | Start | End | Most common step | Min step | Max step | Irregular | Duplicate timestamps |')
        lines.append('|---|---|---|---|---|---|---|---|---|')
        for d in dates:
            step = _fmt_timedelta(d['step']) if d['step'] is not None else 'n/a (single value)'
            step_min = _fmt_timedelta(d['step_min']) if d['step_min'] is not None else '-'
            step_max = _fmt_timedelta(d['step_max']) if d['step_max'] is not None else '-'
            lines.append(
                f"| {d['column']} | {d['count']} | {d['start']} | {d['end']} | {step} | "
                f"{step_min} | {step_max} | {'YES' if d['irregular'] else 'no'} | "
                f"{d['duplicates']} |"
            )
    else:
        lines.append('- No date columns detected')
    lines.append('')

    # Issues
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        if non_null.empty:
            issues.append(f"Column '{col}' is completely empty (all missing)")
            continue
        if non_null.nunique() <= 1:
            value = non_null.iloc[0]
            value_text = repr(value)
            if len(value_text) > 80:
                value_text = value_text[:77] + "...'"
            issues.append(f"Constant column '{col}' (single value: {value_text})")
        missing = int(s.isna().sum())
        if len(df) and missing / len(df) > 0.5:
            issues.append(f"Column '{col}' has {missing}/{len(df)} missing values (>50%)")

        name = col.lower()
        if pd.api.types.is_numeric_dtype(s):
            vmin, vmax = float(non_null.min()), float(non_null.max())
            arr = non_null.to_numpy(dtype=float)
            if not np.isfinite(arr).all():
                issues.append(f"Column '{col}' has infinite values")
            if vmin < 0 and any(tok in name for tok in NON_NEGATIVE_TOKENS):
                issues.append(
                    f"Negative value(s) in '{col}' (min {_fmt_num(vmin)}): "
                    f"speed/area/count/elevation columns should not be negative"
                )
            if 'humid' in name and (vmin < 0 or vmax > 100):
                issues.append(
                    f"Humidity out of range in '{col}' (min {_fmt_num(vmin)}, "
                    f"max {_fmt_num(vmax)}): valid range is 0-100"
                )
            if 'temp' in name and (vmax > 60 or vmin < -90):
                issues.append(
                    f"Temperature in '{col}' spans {_fmt_num(vmin)} to {_fmt_num(vmax)}: "
                    f"above 60 suggests Fahrenheit or mixed units; below -90 C is impossible"
                )
            if any(tok in name for tok in ('veg', 'density', 'fraction', 'probability', 'ratio')):
                if vmin < 0 or vmax > 1:
                    issues.append(
                        f"Column '{col}' is outside [0, 1] (min {_fmt_num(vmin)}, "
                        f"max {_fmt_num(vmax)}); check fraction/percent units"
                    )
        if name in ('fire', 'burned', 'target'):
            uniq = set(non_null.unique().tolist())
            if not uniq <= {0, 1}:
                issues.append(f"Target column '{col}' has non-binary values: {sorted(uniq)[:6]}")

    for item in mixed:
        issues.append(
            f"Mixed types in column '{item['column']}': {item['numeric_like']} numeric-like "
            f"vs {item['text_like']} text-like values"
        )
    for d in dates:
        if d['irregular']:
            issues.append(
                f"Date column '{d['column']}' has irregular time steps "
                f"({_fmt_timedelta(d['step_min'])} to {_fmt_timedelta(d['step_max'])})"
            )
        if d['duplicates'] > 0:
            issues.append(
                f"Date column '{d['column']}' has {d['duplicates']} duplicate timestamp(s)"
            )
    for hint in units:
        issues.append(f"Unit hint: {hint}")

    return '\n'.join(lines), issues


def profile_raster(path: Path) -> tuple:
    """Profile a GeoTIFF with rasterio and return (markdown_text, issues_list)."""
    import rasterio

    lines = ['### Raster info', '']
    issues = []
    with rasterio.open(path) as src:
        crs = src.crs.to_string() if src.crs else None
        res_x, res_y = abs(src.transform.a), abs(src.transform.e)
        bounds = src.bounds
        lines.append(f"- Size: {src.height} rows x {src.width} columns, {src.count} band(s)")
        lines.append(f"- Dtype: {', '.join(src.dtypes)}")
        lines.append(f"- CRS: {crs if crs else 'MISSING'}")
        lines.append(f"- Resolution: {_fmt_num(res_x)} x {_fmt_num(res_y)} (map units per pixel)")
        lines.append(
            f"- Extent: left={_fmt_num(bounds.left)}, bottom={_fmt_num(bounds.bottom)}, "
            f"right={_fmt_num(bounds.right)}, top={_fmt_num(bounds.top)}"
        )
        lines.append(f"- NoData value: {src.nodata}")
        lines.append('')
        lines.append('| Band | Min | Max | Mean | NoData / masked cells |')
        lines.append('|---|---|---|---|---|')
        for band in range(1, src.count + 1):
            data = src.read(band, masked=True)
            valid = data.compressed()
            masked_count = int(np.ma.getmaskarray(data).sum())
            if valid.size == 0:
                lines.append(f"| {band} | - | - | - | {masked_count} |")
                issues.append(f"Band {band} has no valid values")
                continue
            vmin, vmax, vmean = float(valid.min()), float(valid.max()), float(valid.mean())
            lines.append(
                f"| {band} | {_fmt_num(vmin)} | {_fmt_num(vmax)} | {_fmt_num(vmean)} | "
                f"{masked_count} |"
            )
            if masked_count > 0:
                issues.append(
                    f"Band {band} has {masked_count} NoData/masked cell(s)"
                )
            if np.unique(valid).size <= 1:
                issues.append(f"Band {band} is constant (single value {_fmt_num(vmin)})")
            if not np.isfinite(valid).all():
                issues.append(f"Band {band} has non-finite valid values")

        if crs is None:
            issues.append("Raster has no CRS")
        if res_x <= 0 or res_y <= 0:
            issues.append(f"Raster resolution is not positive ({res_x}, {res_y})")
        if src.nodata is not None:
            lines.append(f"- Note: NoData value {src.nodata} is excluded from band stats")
    lines.append('')
    return '\n'.join(lines), issues


def profile_file(path: Path, root: Path = None,
                 sample_threshold: int = LARGE_TABLE_THRESHOLD,
                 sample_size: int = DEFAULT_SAMPLE_SIZE,
                 sample_seed: int = DEFAULT_SAMPLE_SEED) -> str:
    """Profile one file and return its markdown section."""
    display = str(path)
    try:
        display = str(path.relative_to(root)) if root else str(path)
    except Exception:
        pass

    lines = [f"## File: `{display}`", '']
    if path.suffix.lower() in RASTER_SUFFIXES:
        lines.append('- Type: GeoTIFF raster')
        lines.append('')
        try:
            raster_md, issues = profile_raster(path)
            lines.append(raster_md)
        except Exception as exc:
            issues = [f"could not read: {exc}"]
    else:
        lines.append(f'- Type: {path.suffix.lower().lstrip(".")} table')
        lines.append('')
        try:
            df, sample_info = load_table(
                path, sample_threshold=sample_threshold,
                sample_size=sample_size, sample_seed=sample_seed,
            )
            table_md, issues = _table_sections(df, sample_info=sample_info)
            lines.append(table_md)
        except Exception as exc:
            issues = [f"could not read: {exc}"]

    lines.append('### Issues found')
    lines.append('')
    if issues:
        for issue in issues:
            lines.append(f"- {issue}")
    else:
        lines.append('- None found')
    lines.append('')
    return '\n'.join(lines)


def profile_path(path: str, output_path: str = 'docs/data_profile.md',
                 root_path: str = None,
                 sample_threshold: int = LARGE_TABLE_THRESHOLD,
                 sample_size: int = DEFAULT_SAMPLE_SIZE,
                 sample_seed: int = DEFAULT_SAMPLE_SEED) -> str:
    """
    Profile a file or folder and write the markdown report.

    Tables larger than sample_threshold rows are profiled on a random sample.
    A file that cannot be read is recorded and skipped; the rest still run.

    Returns the output path.
    """
    files = discover_files(path)
    source = Path(path)
    root = Path(root_path) if root_path else (source if source.is_dir() else source.parent)

    parts = [
        '# Data profile',
        '',
        f'- Source: `{source}`',
        f'- Generated: {datetime.now().isoformat(timespec="seconds")}',
        f'- Files profiled: {len(files)}',
        '',
    ]
    for file_path in files:
        try:
            parts.append(profile_file(
                file_path, root=root,
                sample_threshold=sample_threshold,
                sample_size=sample_size,
                sample_seed=sample_seed,
            ))
        except Exception as exc:
            # One bad file must not stop the rest of the folder
            try:
                display = str(file_path.relative_to(root))
            except Exception:
                display = str(file_path)
            parts.append(
                f"## File: `{display}`\n\n"
                f"### Issues found\n\n"
                f"- could not read: {exc}\n"
            )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts))
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Profile CSV/Excel/JSON/GeoTIFF data (file or folder) without modifying it'
    )
    parser.add_argument('path', help='File or folder to profile')
    parser.add_argument('--output', default='docs/data_profile.md',
                        help='Markdown report path (default: docs/data_profile.md)')
    args = parser.parse_args()

    out = profile_path(args.path, args.output)
    print(f"Data profile written to {out}")


if __name__ == "__main__":
    main()
