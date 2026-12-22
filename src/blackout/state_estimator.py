"""Fire-state estimator for the blackout scenario (CAL01)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.blackout.clean_packets import (
    clean_thermal_packets,
    clean_weather_packets,
    get_available,
)

CUTOFFS = [18, 30, 42, 54, 66]
H = 64
W = 64
N_CELLS = H * W
SENTINEL_AGE = 99
FRESH_AGE = 3

FEATURES = [
    "sim_p_burning",
    "sim_p_affected",
    "ev_latest_burn",
    "ev_latest_aff",
    "ev_latest_age",
    "has_obs",
    "ev_max_burn_ever",
    "ev_n_readings",
    "ev_disagreement",
    "ev_nbr_max_burn",
    "ev_nbr_ever_hot",
    "burnable",
    "fuel_density",
    "moisture",
    "sim_burn_lag1",
    "sim_burn_lag2",
    "sim_burn_lag3",
    "sim_burn_lag4",
    "sim_burn_lag5",
    "sim_burn_lag6",
]

FRESH_FEATURES = [
    "ev_fresh_burn",
    "ev_fresh_aff",
    "ev_fresh_age",
    "ev_fresh_has_obs",
    "ev_fresh_max_burn",
    "ev_fresh_n_readings",
    "ev_fresh_disagreement",
    "ev_fresh_nbr_max_burn",
    "ev_fresh_nbr_hot",
]

# Burning uses fresh readings only (age <= 3). Affected keeps all-history.
BURN_FEATURES = [
    "sim_p_burning",
    "sim_p_affected",
    *FRESH_FEATURES,
    "burnable",
    "fuel_density",
    "moisture",
    "sim_burn_lag1",
    "sim_burn_lag2",
    "sim_burn_lag3",
    "sim_burn_lag4",
    "sim_burn_lag5",
    "sim_burn_lag6",
]
AFF_FEATURES = list(FEATURES)

_SIM_CACHE: Dict[Tuple, Dict[str, Any]] = {}


def _idx_to_cell(i: int) -> str:
    return "C%04d" % int(i)


def _cell_to_idx(cid: Any) -> int:
    return int(str(cid).strip().upper().lstrip("C"))


def _load_params() -> Dict[str, Any]:
    p = Path("models/fire_sim_params.json")
    if p.exists():
        return json.loads(p.read_text())
    return {"K": 5, "logit_offset": 0.0, "wind_scale": 0.5}


def load_reliability_models(force: bool = False):
    try:
        from src.blackout.reliability import load_reliability_models as _lrm

        return _lrm(force=force)
    except Exception:
        import joblib as _j

        bm = _j.load("models/sensor_reliability.joblib")
        am = _j.load("models/sensor_reliability_affected.joblib")
        return bm, am


def _apply_reliability(df, burn_model=None, aff_model=None):
    if burn_model is None or aff_model is None:
        bm, am = load_reliability_models()
    else:
        bm, am = burn_model, aff_model
    out = df.copy()
    if "out_of_range" not in out.columns:
        from src.blackout.clean_packets import clean_thermal_packets

        out = clean_thermal_packets(out)
    X = out[["thermal_value", "out_of_range", "source_id"]].copy()
    out["p_burn_event"] = bm.predict_proba(X)[:, 1]
    out["p_aff_event"] = am.predict_proba(X)[:, 1]
    return out


apply_reliability = _apply_reliability


def prepare_weather(df: pd.DataFrame) -> pd.DataFrame:
    from src.blackout.clean_packets import clean_weather_packets

    return clean_weather_packets(df.copy())


def prepare_thermal(df: pd.DataFrame) -> pd.DataFrame:
    from src.blackout.clean_packets import clean_thermal_packets

    if "out_of_range" in df.columns:
        return df.copy()
    return clean_thermal_packets(df.copy())


def build_wind_available(
    weather_df: pd.DataFrame,
    cutoff: int,
    scenario_id: Optional[str] = "CAL01",
    max_step: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    from src.blackout.clean_packets import get_available
    from src.core.fire_sim import build_wind_from_table

    if max_step is None:
        max_step = cutoff
    w = prepare_weather(weather_df)
    if scenario_id is not None and "scenario_id" in w.columns:
        w = w[w["scenario_id"] == scenario_id].copy()
    avail = get_available(w, cutoff)
    avail = avail.copy()
    if len(avail) == 0:
        table = pd.DataFrame(columns=["step", "wind_speed", "wind_from_deg"])
        return build_wind_from_table(table, max_step + 1)
    avail["window"] = (avail["event_step"] // 6).astype(int)
    rows = []
    for win, g in avail.groupby("window"):
        spd = pd.to_numeric(g["wind_speed"], errors="coerce")
        dcol = "wind_from_deg" if "wind_from_deg" in g.columns else "wind_dir"
        d = pd.to_numeric(g[dcol], errors="coerce")
        rad = np.deg2rad(d.dropna().to_numpy())
        if len(rad):
            cdir = float(
                np.rad2deg(np.arctan2(np.nanmean(np.sin(rad)), np.nanmean(np.cos(rad))))
                % 360.0
            )
        else:
            cdir = float("nan")
        rows.append(
            {
                "window": int(win),
                "wind_speed": float(spd.mean()),
                "wind_from_deg": cdir,
            }
        )
    wdf = pd.DataFrame(rows)
    wdf["step"] = wdf["window"] * 6 + 3
    table = pd.DataFrame(
        {"step": wdf["step"], "wind_speed": wdf["wind_speed"], "wind_from_deg": wdf["wind_from_deg"]}
    )
    speed, direction = build_wind_from_table(table, max_step + 1)
    return speed, direction


build_wind_for_cutoff = build_wind_available
build_cal01_wind_available = build_wind_available

def _sim_cache_key(scenario_id, cutoff, weather_df, n_runs, seed):
    try:
        wh = hash(weather_df.to_json())
    except Exception:
        wh = id(weather_df)
    return (scenario_id, int(cutoff), int(n_runs), int(seed), wh)


def sim_prior(
    scenario_id: str = "CAL01",
    cutoff: int = 18,
    weather_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    params: Optional[Dict[str, Any]] = None,
    n_runs: int = 200,
    seed: int = 42,
    ignition: Any = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    from src.core.fire_sim import load_core_layers, run_simulation

    if layers is None:
        layers = load_core_layers()
    if params is None:
        params = _load_params()
    if ignition is None:
        ignition = ["C2015"]
    if weather_df is None:
        weather_df = pd.read_csv("data/raw/weather_packets.csv")

    key = _sim_cache_key(scenario_id, cutoff, weather_df, n_runs, seed)
    if use_cache and key in _SIM_CACHE:
        return _SIM_CACHE[key]

    ws, wd = build_wind_available(weather_df, cutoff, scenario_id=scenario_id, max_step=cutoff)
    record_steps = sorted(
        set([cutoff] + [max(0, cutoff - k) for k in range(1, 7)] + [0])
    )
    res = run_simulation(
        n_runs=n_runs,
        max_step=cutoff,
        wind_speed=ws,
        wind_dir=wd,
        layers=layers,
        K=params["K"],
        logit_offset=params["logit_offset"],
        wind_scale=params["wind_scale"],
        ignition=ignition,
        seed=seed,
        record_steps=record_steps,
    )
    sim_burn = np.asarray(res["burning"][cutoff], dtype=float)
    sim_aff = np.asarray(res["affected"][cutoff], dtype=float)

    hist: Dict[int, np.ndarray] = {}
    for s in record_steps:
        if s in res["burning"]:
            hist[s] = np.asarray(res["burning"][s], dtype=float)
    lag_arrays: List[np.ndarray] = []
    for k in range(1, 7):
        s = max(0, cutoff - k)
        if s in hist:
            lag_arrays.append(hist[s].copy())
        else:
            lag_arrays.append(np.zeros((H, W), dtype=float))

    out = {
        "sim_p_burning": sim_burn,
        "sim_p_affected": sim_aff,
        "sim_p_burning_history": hist,
        "sim_burn_lags": lag_arrays,
        "wind_speed": ws,
        "wind_dir": wd,
        "record_steps": record_steps,
    }
    if use_cache:
        _SIM_CACHE[key] = out
    return out


run_sim_prior = sim_prior
compute_sim_prior = sim_prior


def compute_evidence(
    scenario_id: str = "CAL01",
    cutoff: int = 18,
    thermal_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    burn_model: Any = None,
    aff_model: Any = None,
) -> Dict[str, np.ndarray]:
    from src.blackout.clean_packets import get_available
    from src.core.fire_sim import load_core_layers

    if layers is None:
        layers = load_core_layers()
    if thermal_df is None:
        thermal_df = pd.read_csv("data/raw/thermal_packets.csv")
    tdf = prepare_thermal(thermal_df)
    if scenario_id is not None and "scenario_id" in tdf.columns:
        tdf = tdf[tdf["scenario_id"] == scenario_id].copy()
    if burn_model is None or aff_model is None:
        bm, am = load_reliability_models()
    else:
        bm, am = burn_model, aff_model
    avail = get_available(tdf, cutoff)
    avail = _apply_reliability(avail, bm, am)

    burnable_2d = np.asarray(layers["burnable"]).astype(int)
    fuel_2d = np.asarray(layers["fuel_density"], dtype=float)
    moist_2d = np.asarray(layers["moisture"], dtype=float)

    ev_latest_burn = np.zeros((H, W), dtype=float)
    ev_latest_aff = np.zeros((H, W), dtype=float)
    ev_latest_age = np.full((H, W), SENTINEL_AGE, dtype=float)
    has_obs = np.zeros((H, W), dtype=int)
    ev_max_burn = np.zeros((H, W), dtype=float)
    ev_n = np.zeros((H, W), dtype=int)
    ev_disagree = np.zeros((H, W), dtype=float)

    ev_fresh_burn = np.zeros((H, W), dtype=float)
    ev_fresh_aff = np.zeros((H, W), dtype=float)
    ev_fresh_age = np.full((H, W), SENTINEL_AGE, dtype=float)
    ev_fresh_has = np.zeros((H, W), dtype=int)
    ev_fresh_max = np.zeros((H, W), dtype=float)
    ev_fresh_n = np.zeros((H, W), dtype=int)
    ev_fresh_disagree = np.zeros((H, W), dtype=float)

    if len(avail) > 0:
        for cid, g in avail.groupby("cell_id"):
            try:
                idx = _cell_to_idx(cid)
            except Exception:
                continue
            r, c = idx // W, idx % W
            g = g.copy()
            max_es = int(g["event_step"].max())
            cand = g[g["event_step"] == max_es]
            if len(cand) > 1:
                latest = cand.loc[cand["available_step"].idxmax()]
            else:
                latest = cand.iloc[0]
            ev_latest_burn[r, c] = float(latest["p_burn_event"])
            ev_latest_aff[r, c] = float(latest["p_aff_event"])
            ev_latest_age[r, c] = float(cutoff - int(latest["event_step"]))
            has_obs[r, c] = 1
            ev_max_burn[r, c] = float(g["p_burn_event"].max())
            ev_n[r, c] = int(len(g))
            recent = g[g["event_step"] >= cutoff - 2]
            if len(recent) > 0:
                src_vals = recent.groupby("source_id")["p_burn_event"].max()
                if len(src_vals) >= 2:
                    ev_disagree[r, c] = float(src_vals.max() - src_vals.min())

            # Fresh readings only: age <= FRESH_AGE.
            gf = g[g["event_step"] >= cutoff - FRESH_AGE]
            if len(gf) > 0:
                max_f = int(gf["event_step"].max())
                cand_f = gf[gf["event_step"] == max_f]
                if len(cand_f) > 1:
                    latest_f = cand_f.loc[cand_f["available_step"].idxmax()]
                else:
                    latest_f = cand_f.iloc[0]
                ev_fresh_burn[r, c] = float(latest_f["p_burn_event"])
                ev_fresh_aff[r, c] = float(latest_f["p_aff_event"])
                ev_fresh_age[r, c] = float(cutoff - int(latest_f["event_step"]))
                ev_fresh_has[r, c] = 1
                ev_fresh_max[r, c] = float(gf["p_burn_event"].max())
                ev_fresh_n[r, c] = int(len(gf))
                src_f = gf.groupby("source_id")["p_burn_event"].max()
                if len(src_f) >= 2:
                    ev_fresh_disagree[r, c] = float(src_f.max() - src_f.min())

    ev_nbr_max = np.zeros((H, W), dtype=float)
    ev_nbr_ever_hot = np.zeros((H, W), dtype=int)
    ev_fresh_nbr_max = np.zeros((H, W), dtype=float)
    ev_fresh_nbr_hot = np.zeros((H, W), dtype=int)
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for rr in range(H):
        for cc in range(W):
            vals = []
            hot = 0
            fvals = []
            fhot = 0
            for dr, dc in offs:
                nr, nc = rr + dr, cc + dc
                if 0 <= nr < H and 0 <= nc < W:
                    vals.append(ev_latest_burn[nr, nc])
                    if ev_max_burn[nr, nc] > 0.5:
                        hot += 1
                    fvals.append(ev_fresh_burn[nr, nc])
                    if ev_fresh_max[nr, nc] > 0.5:
                        fhot += 1
            ev_nbr_max[rr, cc] = float(max(vals)) if vals else 0.0
            ev_nbr_ever_hot[rr, cc] = int(hot)
            ev_fresh_nbr_max[rr, cc] = float(max(fvals)) if fvals else 0.0
            ev_fresh_nbr_hot[rr, cc] = int(fhot)

    return {
        "ev_latest_burn": ev_latest_burn,
        "ev_latest_aff": ev_latest_aff,
        "ev_latest_age": ev_latest_age,
        "has_obs": has_obs,
        "ev_max_burn_ever": ev_max_burn,
        "ev_n_readings": ev_n,
        "ev_disagreement": ev_disagree,
        "ev_nbr_max_burn": ev_nbr_max,
        "ev_nbr_ever_hot": ev_nbr_ever_hot,
        "ev_fresh_burn": ev_fresh_burn,
        "ev_fresh_aff": ev_fresh_aff,
        "ev_fresh_age": ev_fresh_age,
        "ev_fresh_has_obs": ev_fresh_has,
        "ev_fresh_max_burn": ev_fresh_max,
        "ev_fresh_n_readings": ev_fresh_n,
        "ev_fresh_disagreement": ev_fresh_disagree,
        "ev_fresh_nbr_max_burn": ev_fresh_nbr_max,
        "ev_fresh_nbr_hot": ev_fresh_nbr_hot,
        "burnable": burnable_2d,
        "fuel_density": fuel_2d,
        "moisture": moist_2d,
    }


build_evidence_features = compute_evidence
evidence_features = compute_evidence


def build_cutoff_frame(
    scenario_id: str = "CAL01",
    cutoff: int = 18,
    weather_df: Optional[pd.DataFrame] = None,
    thermal_df: Optional[pd.DataFrame] = None,
    truth_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    n_runs: int = 200,
    seed: int = 42,
    burn_model: Any = None,
    aff_model: Any = None,
    prior: Optional[Dict[str, Any]] = None,
    evidence: Optional[Dict[str, np.ndarray]] = None,
) -> pd.DataFrame:
    from src.core.fire_sim import load_core_layers

    if layers is None:
        layers = load_core_layers()
    if weather_df is None:
        weather_df = pd.read_csv("data/raw/weather_packets.csv")
    if thermal_df is None:
        thermal_df = pd.read_csv("data/raw/thermal_packets.csv")
    if burn_model is None or aff_model is None:
        bm, am = load_reliability_models()
    else:
        bm, am = burn_model, aff_model

    if prior is None:
        prior = sim_prior(
            scenario_id=scenario_id,
            cutoff=cutoff,
            weather_df=weather_df,
            layers=layers,
            n_runs=n_runs,
            seed=seed,
        )
    if evidence is None:
        ev = compute_evidence(
            scenario_id=scenario_id,
            cutoff=cutoff,
            thermal_df=thermal_df,
            layers=layers,
            burn_model=bm,
            aff_model=am,
        )
    else:
        ev = evidence

    truth = None
    if truth_df is not None:
        t = truth_df.copy()
        if scenario_id is not None and "scenario_id" in t.columns:
            t = t[t["scenario_id"] == scenario_id].copy()
        if "cutoff_step" in t.columns:
            t = t[t["cutoff_step"] == cutoff].copy()
        truth = t.sort_values("cell_id") if len(t) else None

    if truth is not None and len(truth) == N_CELLS:
        y_burn = truth["burning_now"].to_numpy().astype(int).ravel()
        y_aff = truth["affected_now"].to_numpy().astype(int).ravel()
        burnable_truth = truth["burnable"].to_numpy().astype(int).ravel() if "burnable" in truth.columns else None
    else:
        y_burn = np.zeros(N_CELLS, dtype=int)
        y_aff = np.zeros(N_CELLS, dtype=int)
        burnable_truth = None

    burnable_flat = np.asarray(layers["burnable"]).astype(int).ravel()
    if burnable_truth is not None:
        burnable_flat = burnable_truth

    fuel_flat = np.asarray(layers["fuel_density"], dtype=float).ravel()
    moist_flat = np.asarray(layers["moisture"], dtype=float).ravel()

    sim_burn = prior["sim_p_burning"].ravel()
    sim_aff = prior["sim_p_affected"].ravel()
    lags = prior["sim_burn_lags"]

    df = pd.DataFrame(
        {
            "scenario_id": scenario_id,
            "cutoff_step": int(cutoff),
            "cell_id": [_idx_to_cell(i) for i in range(N_CELLS)],
            "sim_p_burning": sim_burn,
            "sim_p_affected": sim_aff,
            "ev_latest_burn": ev["ev_latest_burn"].ravel(),
            "ev_latest_aff": ev["ev_latest_aff"].ravel(),
            "ev_latest_age": ev["ev_latest_age"].ravel(),
            "has_obs": ev["has_obs"].ravel().astype(int),
            "ev_max_burn_ever": ev["ev_max_burn_ever"].ravel(),
            "ev_n_readings": ev["ev_n_readings"].ravel().astype(int),
            "ev_disagreement": ev["ev_disagreement"].ravel(),
            "ev_nbr_max_burn": ev["ev_nbr_max_burn"].ravel(),
            "ev_nbr_ever_hot": ev["ev_nbr_ever_hot"].ravel().astype(int),
            "ev_fresh_burn": ev["ev_fresh_burn"].ravel(),
            "ev_fresh_aff": ev["ev_fresh_aff"].ravel(),
            "ev_fresh_age": ev["ev_fresh_age"].ravel(),
            "ev_fresh_has_obs": ev["ev_fresh_has_obs"].ravel().astype(int),
            "ev_fresh_max_burn": ev["ev_fresh_max_burn"].ravel(),
            "ev_fresh_n_readings": ev["ev_fresh_n_readings"].ravel().astype(int),
            "ev_fresh_disagreement": ev["ev_fresh_disagreement"].ravel(),
            "ev_fresh_nbr_max_burn": ev["ev_fresh_nbr_max_burn"].ravel(),
            "ev_fresh_nbr_hot": ev["ev_fresh_nbr_hot"].ravel().astype(int),
            "burnable": burnable_flat.astype(int),
            "fuel_density": fuel_flat,
            "moisture": moist_flat,
            "y_burning": y_burn,
            "y_affected": y_aff,
        }
    )
    for k in range(6):
        arr = lags[k] if k < len(lags) else np.zeros((H, W))
        df["sim_burn_lag%d" % (k + 1)] = np.asarray(arr, dtype=float).ravel()
    return df


build_state_dataset_single = build_cutoff_frame


def build_state_dataset(
    scenario_id: str = "CAL01",
    weather_df: Optional[pd.DataFrame] = None,
    thermal_df: Optional[pd.DataFrame] = None,
    truth_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    cutoffs: Optional[Sequence[int]] = None,
    n_runs: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    from src.core.fire_sim import load_core_layers

    if cutoffs is None:
        cutoffs = CUTOFFS
    if layers is None:
        layers = load_core_layers()
    if weather_df is None:
        weather_df = pd.read_csv("data/raw/weather_packets.csv")
    if thermal_df is None:
        thermal_df = pd.read_csv("data/raw/thermal_packets.csv")
    if truth_df is None:
        try:
            truth_df = pd.read_csv("data/raw/calibration_truth.csv")
        except Exception:
            truth_df = None
    bm, am = load_reliability_models()
    frames = []
    for c in cutoffs:
        frames.append(
            build_cutoff_frame(
                scenario_id=scenario_id,
                cutoff=int(c),
                weather_df=weather_df,
                thermal_df=thermal_df,
                truth_df=truth_df,
                layers=layers,
                n_runs=n_runs,
                seed=seed,
                burn_model=bm,
                aff_model=am,
            )
        )
    return pd.concat(frames, ignore_index=True)


build_dataset = build_state_dataset
make_dataset = build_state_dataset


def _make_logistic():
    return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])


def _make_hgb():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=42)


def fit_fusion_model(
    dataset: pd.DataFrame,
    target: str = "burning",
    model_type: str = "logistic",
    feature_cols: Optional[Sequence[str]] = None,
):
    if feature_cols is None:
        feature_cols = FEATURES
    feature_cols = list(feature_cols)
    if target in ("burning", "burning_now", "y_burning"):
        label_col = "y_burning"
    elif target in ("affected", "affected_now", "y_affected"):
        label_col = "y_affected"
    else:
        label_col = target
    X = dataset[feature_cols].fillna(0.0)
    y = dataset[label_col].astype(int).to_numpy()
    if model_type in ("logistic", "lr", "logreg"):
        model = _make_logistic()
    else:
        model = _make_hgb()
    model.fit(X, y)
    return model, feature_cols


train_fusion_model = fit_fusion_model
train_state_estimator = fit_fusion_model


def predict_fusion(
    model: Any,
    dataset: pd.DataFrame,
    feature_cols: Optional[Sequence[str]] = None,
) -> np.ndarray:
    if feature_cols is None:
        feature_cols = FEATURES
    feature_cols = list(feature_cols)
    X = dataset[feature_cols].fillna(0.0)
    prob = model.predict_proba(X)[:, 1]
    return np.asarray(prob, dtype=float)


def _load_state_models():
    import joblib as _j

    fb = fa = None
    p_b = Path("models/state_estimator_burning.joblib")
    p_a = Path("models/state_estimator_affected.joblib")
    if p_b.exists():
        fb = _j.load(p_b)
    if p_a.exists():
        fa = _j.load(p_a)
    pc = Path("models/state_estimator_features.json")
    fc = FEATURES
    if pc.exists():
        try:
            fc = json.loads(pc.read_text())
        except Exception:
            fc = FEATURES
    return fb, fa, fc


def estimate_at_checkpoint(
    scenario_id: str = "CAL01",
    cutoff: int = 18,
    weather_df: Optional[pd.DataFrame] = None,
    thermal_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    burn_model: Any = None,
    aff_model: Any = None,
    fusion_burn: Any = None,
    fusion_aff: Any = None,
    feature_cols: Optional[Sequence[str]] = None,
    n_runs: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    from src.core.fire_sim import load_core_layers

    if layers is None:
        layers = load_core_layers()
    if weather_df is None:
        weather_df = pd.read_csv("data/raw/weather_packets.csv")
    if thermal_df is None:
        thermal_df = pd.read_csv("data/raw/thermal_packets.csv")
    if burn_model is None or aff_model is None:
        bm, am = load_reliability_models()
    else:
        bm, am = burn_model, aff_model

    if fusion_burn is None or fusion_aff is None or feature_cols is None:
        fb0, fa0, fc0 = _load_state_models()
        if fusion_burn is None:
            fusion_burn = fb0
        if fusion_aff is None:
            fusion_aff = fa0
        if feature_cols is None:
            feature_cols = fc0

    if feature_cols is None:
        feature_cols = FEATURES
    feature_cols = list(feature_cols)

    frame = build_cutoff_frame(
        scenario_id=scenario_id,
        cutoff=cutoff,
        weather_df=weather_df,
        thermal_df=thermal_df,
        truth_df=None,
        layers=layers,
        n_runs=n_runs,
        seed=seed,
        burn_model=bm,
        aff_model=am,
    )

    burnable = frame["burnable"].to_numpy().astype(bool)

    if fusion_burn is not None:
        p_burn = predict_fusion(fusion_burn, frame, feature_cols)
    else:
        p_burn = frame["sim_p_burning"].to_numpy().astype(float).copy()
    if fusion_aff is not None:
        p_aff = predict_fusion(fusion_aff, frame, feature_cols)
    else:
        p_aff = frame["sim_p_affected"].to_numpy().astype(float).copy()

    p_aff = np.maximum(p_aff, p_burn)
    p_burn = np.where(burnable, p_burn, 0.0)
    p_aff = np.where(burnable, p_aff, 0.0)

    out = pd.DataFrame(
        {
            "cell_id": frame["cell_id"],
            "p_burning_now": p_burn,
            "p_affected_now": p_aff,
        }
    )
    return out


estimate_state = estimate_at_checkpoint
predict_at_checkpoint = estimate_at_checkpoint
run_estimator = estimate_at_checkpoint


def _metrics(y_true, y_prob) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    out = {"n": int(len(y_true))}
    if len(np.unique(y_true)) < 2:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    else:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        out["pr_auc"] = float(average_precision_score(y_true, y_prob))
    out["brier"] = float(brier_score_loss(y_true, y_prob))
    out["expected_total"] = float(np.sum(y_prob))
    out["true_count"] = int(np.sum(y_true))
    return out


def loco_validation(
    weather_df: Optional[pd.DataFrame] = None,
    thermal_df: Optional[pd.DataFrame] = None,
    truth_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    cutoffs: Optional[Sequence[int]] = None,
    n_runs: int = 200,
    seed: int = 42,
    model_type: str = "logistic",
) -> pd.DataFrame:
    from src.core.fire_sim import load_core_layers

    if layers is None:
        layers = load_core_layers()
    if weather_df is None:
        weather_df = pd.read_csv("data/raw/weather_packets.csv")
    if thermal_df is None:
        thermal_df = pd.read_csv("data/raw/thermal_packets.csv")
    if truth_df is None:
        truth_df = pd.read_csv("data/raw/calibration_truth.csv")
    if cutoffs is None:
        cutoffs = CUTOFFS
    cutoffs = list(cutoffs)

    dataset = build_state_dataset(
        scenario_id="CAL01",
        weather_df=weather_df,
        thermal_df=thermal_df,
        truth_df=truth_df,
        layers=layers,
        cutoffs=cutoffs,
        n_runs=n_runs,
        seed=seed,
    )

    rows = []
    for held in cutoffs:
        train = dataset[dataset["cutoff_step"] != held].copy()
        test = dataset[dataset["cutoff_step"] == held].copy()
        bm, _ = fit_fusion_model(train, "burning", model_type)
        ba, _ = fit_fusion_model(train, "affected", model_type)
        fc = FEATURES

        p_burn_f = predict_fusion(bm, test, fc)
        p_aff_f = predict_fusion(ba, test, fc)
        p_aff_f = np.maximum(p_aff_f, p_burn_f)

        p_burn_s = test["sim_p_burning"].to_numpy().astype(float).copy()
        p_aff_s = test["sim_p_affected"].to_numpy().astype(float).copy()
        p_aff_s = np.maximum(p_aff_s, p_burn_s)

        p_burn_n = test["ev_latest_burn"].to_numpy().astype(float).copy()
        p_aff_n = test["ev_latest_aff"].to_numpy().astype(float).copy()
        p_aff_n = np.maximum(p_aff_n, p_burn_n)

        burnable = test["burnable"].to_numpy().astype(bool)
        for arr in (p_burn_f, p_aff_f, p_burn_s, p_aff_s, p_burn_n, p_aff_n):
            arr[~burnable] = 0.0

        y_burn = test["y_burning"].to_numpy().astype(int)
        y_aff = test["y_affected"].to_numpy().astype(int)

        systems = {
            "A_sim": (p_burn_s, p_aff_s),
            "B_sensors": (p_burn_n, p_aff_n),
            "C_fused": (p_burn_f, p_aff_f),
        }
        for sname, (pb, pa) in systems.items():
            mb = _metrics(y_burn[burnable], pb[burnable])
            ma = _metrics(y_aff[burnable], pa[burnable])
            rows.append(
                {
                    "cutoff": int(held),
                    "system": sname,
                    "target": "burning",
                    "pr_auc": mb["pr_auc"],
                    "roc_auc": mb["roc_auc"],
                    "brier": mb["brier"],
                    "expected_total": mb["expected_total"],
                    "true_count": mb["true_count"],
                }
            )
            rows.append(
                {
                    "cutoff": int(held),
                    "system": sname,
                    "target": "affected",
                    "pr_auc": ma["pr_auc"],
                    "roc_auc": ma["roc_auc"],
                    "brier": ma["brier"],
                    "expected_total": ma["expected_total"],
                    "true_count": ma["true_count"],
                }
            )
    return pd.DataFrame(rows)


leave_one_checkpoint_out = loco_validation
validate_loco = loco_validation


def leakage_test(
    scenario_id: str = "CAL01",
    cutoff: int = 30,
    weather_df: Optional[pd.DataFrame] = None,
    thermal_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    n_runs: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    from src.core.fire_sim import load_core_layers

    if layers is None:
        layers = load_core_layers()
    if weather_df is None:
        weather_df = pd.read_csv("data/raw/weather_packets.csv")
    if thermal_df is None:
        thermal_df = pd.read_csv("data/raw/thermal_packets.csv")

    fb, fa, fc = _load_state_models()
    out_real = estimate_at_checkpoint(
        scenario_id=scenario_id,
        cutoff=cutoff,
        weather_df=weather_df,
        thermal_df=thermal_df,
        layers=layers,
        n_runs=n_runs,
        seed=seed,
        fusion_burn=fb,
        fusion_aff=fa,
        feature_cols=fc,
    )
    th_del = thermal_df[thermal_df["available_step"] <= cutoff].copy() if "available_step" in thermal_df.columns else thermal_df.copy()
    out_del = estimate_at_checkpoint(
        scenario_id=scenario_id,
        cutoff=cutoff,
        weather_df=weather_df,
        thermal_df=th_del,
        layers=layers,
        n_runs=n_runs,
        seed=seed,
        fusion_burn=fb,
        fusion_aff=fa,
        feature_cols=fc,
    )
    diff = float(
        np.max(
            np.abs(out_real["p_burning_now"].to_numpy() - out_del["p_burning_now"].to_numpy())
        )
    )
    diff = max(
        diff,
        float(
            np.max(
                np.abs(out_real["p_affected_now"].to_numpy() - out_del["p_affected_now"].to_numpy())
            )
        ),
    )
    return {"max_diff": diff, "pass": bool(diff <= 1e-9)}


test_leakage = leakage_test


def future_packet_no_influence(
    scenario_id: str = "CAL01",
    cutoff: int = 30,
    weather_df: Optional[pd.DataFrame] = None,
    thermal_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    n_runs: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    from src.core.fire_sim import load_core_layers

    if layers is None:
        layers = load_core_layers()
    if weather_df is None:
        weather_df = pd.read_csv("data/raw/weather_packets.csv")
    if thermal_df is None:
        thermal_df = pd.read_csv("data/raw/thermal_packets.csv")
    fb, fa, fc = _load_state_models()
    out_base = estimate_at_checkpoint(
        scenario_id=scenario_id,
        cutoff=cutoff,
        weather_df=weather_df,
        thermal_df=thermal_df,
        layers=layers,
        n_runs=n_runs,
        seed=seed,
        fusion_burn=fb,
        fusion_aff=fa,
        feature_cols=fc,
    )
    extra = thermal_df.iloc[[0]].copy()
    if "available_step" in extra.columns:
        extra["available_step"] = cutoff + 100
    if "event_step" in extra.columns:
        extra["event_step"] = min(cutoff, int(extra["event_step"].iloc[0]))
    th2 = pd.concat([thermal_df, extra], ignore_index=True)
    out2 = estimate_at_checkpoint(
        scenario_id=scenario_id,
        cutoff=cutoff,
        weather_df=weather_df,
        thermal_df=th2,
        layers=layers,
        n_runs=n_runs,
        seed=seed,
        fusion_burn=fb,
        fusion_aff=fa,
        feature_cols=fc,
    )
    diff = float(
        np.max(
            np.abs(out_base["p_burning_now"].to_numpy() - out2["p_burning_now"].to_numpy())
        )
    )
    diff = max(
        diff,
        float(
            np.max(
                np.abs(out_base["p_affected_now"].to_numpy() - out2["p_affected_now"].to_numpy())
            )
        ),
    )
    return {"max_diff": diff, "pass": bool(diff <= 1e-9)}


def corrupt_thermal_packets(df: pd.DataFrame, frac: float = 0.2, seed: int = 42) -> pd.DataFrame:
    out = df.copy()
    rng = np.random.default_rng(seed)
    n = len(out)
    k = max(1, int(frac * n))
    idx = rng.choice(n, size=k, replace=False)
    a = idx[: k // 3]
    b = idx[k // 3 : 2 * k // 3]
    c = idx[2 * k // 3 :]
    if "thermal_value" in out.columns:
        out.loc[a, "thermal_value"] = -999
    if "thermal_unit" in out.columns:
        unit = out.loc[b, "thermal_unit"].astype(str)
        swapped = unit.map({"pct": "fraction", "fraction": "pct"})
        out.loc[b, "thermal_unit"] = swapped.fillna(unit)
    if "thermal_value" in out.columns:
        vals = pd.to_numeric(out.loc[c, "thermal_value"], errors="coerce").astype(float)
        out.loc[c, "thermal_value"] = vals * 5.0
    return out


def robustness_report(
    weather_df: Optional[pd.DataFrame] = None,
    thermal_df: Optional[pd.DataFrame] = None,
    truth_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    cutoffs: Sequence[int] = (30, 54),
    n_runs: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    from src.core.fire_sim import load_core_layers
    from src.blackout.clean_packets import clean_thermal_packets

    if layers is None:
        layers = load_core_layers()
    if weather_df is None:
        weather_df = pd.read_csv("data/raw/weather_packets.csv")
    if thermal_df is None:
        thermal_df = pd.read_csv("data/raw/thermal_packets.csv")
    if truth_df is None:
        truth_df = pd.read_csv("data/raw/calibration_truth.csv")

    report: Dict[str, Any] = {"source_drop": [], "corruption": []}

    for drop in [None, "DRONE_A", "DRONE_B", "SAT_A", "GROUND_A"]:
        th = thermal_df.copy()
        if drop is not None:
            th = th[th["source_id"] != drop].copy()
        dataset = build_state_dataset(
            scenario_id="CAL01",
            weather_df=weather_df,
            thermal_df=th,
            truth_df=truth_df,
            layers=layers,
            cutoffs=CUTOFFS,
            n_runs=n_runs,
            seed=seed,
        )
        for held in cutoffs:
            train = dataset[dataset["cutoff_step"] != held]
            test = dataset[dataset["cutoff_step"] == held]
            fb, _ = fit_fusion_model(train, "burning", "logistic")
            fa, _ = fit_fusion_model(train, "affected", "logistic")
            pb = predict_fusion(fb, test, FEATURES)
            pa = predict_fusion(fa, test, FEATURES)
            pa = np.maximum(pa, pb)
            burnable = test["burnable"].to_numpy().astype(bool)
            pb[~burnable] = 0.0
            pa[~burnable] = 0.0
            y_burn = test["y_burning"].to_numpy().astype(int)
            y_aff = test["y_affected"].to_numpy().astype(int)
            pr_b = _metrics(y_burn[burnable], pb[burnable])["pr_auc"]
            pr_a = _metrics(y_aff[burnable], pa[burnable])["pr_auc"]
            report["source_drop"].append(
                {
                    "dropped_source": drop if drop else "none",
                    "cutoff": int(held),
                    "pr_auc_burning": float(pr_b),
                    "pr_auc_affected": float(pr_a),
                }
            )

    th_corrupt = corrupt_thermal_packets(thermal_df, frac=0.2, seed=42)
    th_corrupt = clean_thermal_packets(th_corrupt)
    dataset = build_state_dataset(
        scenario_id="CAL01",
        weather_df=weather_df,
        thermal_df=th_corrupt,
        truth_df=truth_df,
        layers=layers,
        cutoffs=CUTOFFS,
        n_runs=n_runs,
        seed=seed,
    )
    for held in cutoffs:
        train = dataset[dataset["cutoff_step"] != held]
        test = dataset[dataset["cutoff_step"] == held]
        fb, _ = fit_fusion_model(train, "burning", "logistic")
        fa, _ = fit_fusion_model(train, "affected", "logistic")
        pb = predict_fusion(fb, test, FEATURES)
        pa = predict_fusion(fa, test, FEATURES)
        pa = np.maximum(pa, pb)
        burnable = test["burnable"].to_numpy().astype(bool)
        pb[~burnable] = 0.0
        pa[~burnable] = 0.0
        y_burn = test["y_burning"].to_numpy().astype(int)
        y_aff = test["y_affected"].to_numpy().astype(int)
        pr_b = _metrics(y_burn[burnable], pb[burnable])["pr_auc"]
        pr_a = _metrics(y_aff[burnable], pa[burnable])["pr_auc"]
        report["corruption"].append(
            {
                "cutoff": int(held),
                "pr_auc_burning": float(pr_b),
                "pr_auc_affected": float(pr_a),
            }
        )
    return report


def loco_validation(
    weather_df: Optional[pd.DataFrame] = None,
    thermal_df: Optional[pd.DataFrame] = None,
    truth_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    cutoffs: Optional[Sequence[int]] = None,
    n_runs: int = 200,
    seed: int = 42,
    model_type: str = "logistic",
) -> pd.DataFrame:
    from src.core.fire_sim import load_core_layers

    if layers is None:
        layers = load_core_layers()
    if weather_df is None:
        weather_df = pd.read_csv("data/raw/weather_packets.csv")
    if thermal_df is None:
        thermal_df = pd.read_csv("data/raw/thermal_packets.csv")
    if truth_df is None:
        truth_df = pd.read_csv("data/raw/calibration_truth.csv")
    if cutoffs is None:
        cutoffs = CUTOFFS
    cutoffs = list(cutoffs)

    dataset = build_state_dataset(
        scenario_id="CAL01",
        weather_df=weather_df,
        thermal_df=thermal_df,
        truth_df=truth_df,
        layers=layers,
        cutoffs=cutoffs,
        n_runs=n_runs,
        seed=seed,
    )

    rows = []
    for held in cutoffs:
        train = dataset[dataset["cutoff_step"] != held].copy()
        test = dataset[dataset["cutoff_step"] == held].copy()
        bm, _ = fit_fusion_model(train, "burning", model_type)
        ba, _ = fit_fusion_model(train, "affected", model_type)
        fc = FEATURES

        p_burn_f = predict_fusion(bm, test, fc)
        p_aff_f = predict_fusion(ba, test, fc)
        p_aff_f = np.maximum(p_aff_f, p_burn_f)

        p_burn_s = test["sim_p_burning"].to_numpy().astype(float).copy()
        p_aff_s = test["sim_p_affected"].to_numpy().astype(float).copy()
        p_aff_s = np.maximum(p_aff_s, p_burn_s)

        p_burn_n = test["ev_latest_burn"].to_numpy().astype(float).copy()
        p_aff_n = test["ev_latest_aff"].to_numpy().astype(float).copy()
        p_aff_n = np.maximum(p_aff_n, p_burn_n)

        burnable = test["burnable"].to_numpy().astype(bool)
        for arr in (p_burn_f, p_aff_f, p_burn_s, p_aff_s, p_burn_n, p_aff_n):
            arr[~burnable] = 0.0

        y_burn = test["y_burning"].to_numpy().astype(int)
        y_aff = test["y_affected"].to_numpy().astype(int)

        systems = {
            "A_sim": (p_burn_s, p_aff_s),
            "B_sensors": (p_burn_n, p_aff_n),
            "C_fused": (p_burn_f, p_aff_f),
        }
        for sname, (pb, pa) in systems.items():
            mb = _metrics(y_burn[burnable], pb[burnable])
            ma = _metrics(y_aff[burnable], pa[burnable])
            rows.append(
                {
                    "cutoff": int(held),
                    "system": sname,
                    "target": "burning",
                    "pr_auc": mb["pr_auc"],
                    "roc_auc": mb["roc_auc"],
                    "brier": mb["brier"],
                    "expected_total": mb["expected_total"],
                    "true_count": mb["true_count"],
                }
            )
            rows.append(
                {
                    "cutoff": int(held),
                    "system": sname,
                    "target": "affected",
                    "pr_auc": ma["pr_auc"],
                    "roc_auc": ma["roc_auc"],
                    "brier": ma["brier"],
                    "expected_total": ma["expected_total"],
                    "true_count": ma["true_count"],
                }
            )
    return pd.DataFrame(rows)


leave_one_checkpoint_out = loco_validation
validate_loco = loco_validation


def leakage_test(
    scenario_id: str = "CAL01",
    cutoff: int = 30,
    weather_df: Optional[pd.DataFrame] = None,
    thermal_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    n_runs: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    from src.core.fire_sim import load_core_layers

    if layers is None:
        layers = load_core_layers()
    if weather_df is None:
        weather_df = pd.read_csv("data/raw/weather_packets.csv")
    if thermal_df is None:
        thermal_df = pd.read_csv("data/raw/thermal_packets.csv")

    fb, fa, fc = _load_state_models()
    out_real = estimate_at_checkpoint(
        scenario_id=scenario_id,
        cutoff=cutoff,
        weather_df=weather_df,
        thermal_df=thermal_df,
        layers=layers,
        n_runs=n_runs,
        seed=seed,
        fusion_burn=fb,
        fusion_aff=fa,
        feature_cols=fc,
    )
    th_del = thermal_df[thermal_df["available_step"] <= cutoff].copy() if "available_step" in thermal_df.columns else thermal_df.copy()
    out_del = estimate_at_checkpoint(
        scenario_id=scenario_id,
        cutoff=cutoff,
        weather_df=weather_df,
        thermal_df=th_del,
        layers=layers,
        n_runs=n_runs,
        seed=seed,
        fusion_burn=fb,
        fusion_aff=fa,
        feature_cols=fc,
    )
    diff = float(
        np.max(
            np.abs(out_real["p_burning_now"].to_numpy() - out_del["p_burning_now"].to_numpy())
        )
    )
    diff = max(
        diff,
        float(
            np.max(
                np.abs(out_real["p_affected_now"].to_numpy() - out_del["p_affected_now"].to_numpy())
            )
        ),
    )
    return {"max_diff": diff, "pass": bool(diff <= 1e-9)}


test_leakage = leakage_test


def future_packet_no_influence(
    scenario_id: str = "CAL01",
    cutoff: int = 30,
    weather_df: Optional[pd.DataFrame] = None,
    thermal_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    n_runs: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    from src.core.fire_sim import load_core_layers

    if layers is None:
        layers = load_core_layers()
    if weather_df is None:
        weather_df = pd.read_csv("data/raw/weather_packets.csv")
    if thermal_df is None:
        thermal_df = pd.read_csv("data/raw/thermal_packets.csv")
    fb, fa, fc = _load_state_models()
    out_base = estimate_at_checkpoint(
        scenario_id=scenario_id,
        cutoff=cutoff,
        weather_df=weather_df,
        thermal_df=thermal_df,
        layers=layers,
        n_runs=n_runs,
        seed=seed,
        fusion_burn=fb,
        fusion_aff=fa,
        feature_cols=fc,
    )
    extra = thermal_df.iloc[[0]].copy()
    if "available_step" in extra.columns:
        extra["available_step"] = cutoff + 100
    if "event_step" in extra.columns:
        extra["event_step"] = min(cutoff, int(extra["event_step"].iloc[0]))
    th2 = pd.concat([thermal_df, extra], ignore_index=True)
    out2 = estimate_at_checkpoint(
        scenario_id=scenario_id,
        cutoff=cutoff,
        weather_df=weather_df,
        thermal_df=th2,
        layers=layers,
        n_runs=n_runs,
        seed=seed,
        fusion_burn=fb,
        fusion_aff=fa,
        feature_cols=fc,
    )
    diff = float(
        np.max(
            np.abs(out_base["p_burning_now"].to_numpy() - out2["p_burning_now"].to_numpy())
        )
    )
    diff = max(
        diff,
        float(
            np.max(
                np.abs(out_base["p_affected_now"].to_numpy() - out2["p_affected_now"].to_numpy())
            )
        ),
    )
    return {"max_diff": diff, "pass": bool(diff <= 1e-9)}


def corrupt_thermal_packets(df: pd.DataFrame, frac: float = 0.2, seed: int = 42) -> pd.DataFrame:
    out = df.copy()
    rng = np.random.default_rng(seed)
    n = len(out)
    k = max(1, int(frac * n))
    idx = rng.choice(n, size=k, replace=False)
    a = idx[: k // 3]
    b = idx[k // 3 : 2 * k // 3]
    c = idx[2 * k // 3 :]
    if "thermal_value" in out.columns:
        out.loc[a, "thermal_value"] = -999
    if "thermal_unit" in out.columns:
        unit = out.loc[b, "thermal_unit"].astype(str)
        swapped = unit.map({"pct": "fraction", "fraction": "pct"})
        out.loc[b, "thermal_unit"] = swapped.fillna(unit)
    if "thermal_value" in out.columns:
        vals = pd.to_numeric(out.loc[c, "thermal_value"], errors="coerce").astype(float)
        out.loc[c, "thermal_value"] = vals * 5.0
    return out


def robustness_report(
    weather_df: Optional[pd.DataFrame] = None,
    thermal_df: Optional[pd.DataFrame] = None,
    truth_df: Optional[pd.DataFrame] = None,
    layers: Optional[Dict[str, np.ndarray]] = None,
    cutoffs: Sequence[int] = (30, 54),
    n_runs: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    from src.core.fire_sim import load_core_layers
    from src.blackout.clean_packets import clean_thermal_packets

    if layers is None:
        layers = load_core_layers()
    if weather_df is None:
        weather_df = pd.read_csv("data/raw/weather_packets.csv")
    if thermal_df is None:
        thermal_df = pd.read_csv("data/raw/thermal_packets.csv")
    if truth_df is None:
        truth_df = pd.read_csv("data/raw/calibration_truth.csv")

    report: Dict[str, Any] = {"source_drop": [], "corruption": []}

    for drop in [None, "DRONE_A", "DRONE_B", "SAT_A", "GROUND_A"]:
        th = thermal_df.copy()
        if drop is not None:
            th = th[th["source_id"] != drop].copy()
        dataset = build_state_dataset(
            scenario_id="CAL01",
            weather_df=weather_df,
            thermal_df=th,
            truth_df=truth_df,
            layers=layers,
            cutoffs=CUTOFFS,
            n_runs=n_runs,
            seed=seed,
        )
        for held in cutoffs:
            train = dataset[dataset["cutoff_step"] != held]
            test = dataset[dataset["cutoff_step"] == held]
            fb, _ = fit_fusion_model(train, "burning", "logistic")
            fa, _ = fit_fusion_model(train, "affected", "logistic")
            pb = predict_fusion(fb, test, FEATURES)
            pa = predict_fusion(fa, test, FEATURES)
            pa = np.maximum(pa, pb)
            burnable = test["burnable"].to_numpy().astype(bool)
            pb[~burnable] = 0.0
            pa[~burnable] = 0.0
            y_burn = test["y_burning"].to_numpy().astype(int)
            y_aff = test["y_affected"].to_numpy().astype(int)
            pr_b = _metrics(y_burn[burnable], pb[burnable])["pr_auc"]
            pr_a = _metrics(y_aff[burnable], pa[burnable])["pr_auc"]
            report["source_drop"].append(
                {
                    "dropped_source": drop if drop else "none",
                    "cutoff": int(held),
                    "pr_auc_burning": float(pr_b),
                    "pr_auc_affected": float(pr_a),
                }
            )

    th_corrupt = corrupt_thermal_packets(thermal_df, frac=0.2, seed=42)
    th_corrupt = clean_thermal_packets(th_corrupt)
    dataset = build_state_dataset(
        scenario_id="CAL01",
        weather_df=weather_df,
        thermal_df=th_corrupt,
        truth_df=truth_df,
        layers=layers,
        cutoffs=CUTOFFS,
        n_runs=n_runs,
        seed=seed,
    )
    for held in cutoffs:
        train = dataset[dataset["cutoff_step"] != held]
        test = dataset[dataset["cutoff_step"] == held]
        fb, _ = fit_fusion_model(train, "burning", "logistic")
        fa, _ = fit_fusion_model(train, "affected", "logistic")
        pb = predict_fusion(fb, test, FEATURES)
        pa = predict_fusion(fa, test, FEATURES)
        pa = np.maximum(pa, pb)
        burnable = test["burnable"].to_numpy().astype(bool)
        pb[~burnable] = 0.0
        pa[~burnable] = 0.0
        y_burn = test["y_burning"].to_numpy().astype(int)
        y_aff = test["y_affected"].to_numpy().astype(int)
        pr_b = _metrics(y_burn[burnable], pb[burnable])["pr_auc"]
        pr_a = _metrics(y_aff[burnable], pa[burnable])["pr_auc"]
        report["corruption"].append(
            {
                "cutoff": int(held),
                "pr_auc_burning": float(pr_b),
                "pr_auc_affected": float(pr_a),
            }
        )
    return report


class StateEstimator:
    def __init__(self, n_runs: int = 200, seed: int = 42):
        self.n_runs = n_runs
        self.seed = seed
        from src.core.fire_sim import load_core_layers

        self.layers = load_core_layers()
        self.fusion_burn = None
        self.fusion_aff = None
        self.feature_cols = FEATURES

    def fit(self, weather_df, thermal_df, truth_df):
        dataset = build_state_dataset(
            scenario_id="CAL01",
            weather_df=weather_df,
            thermal_df=thermal_df,
            truth_df=truth_df,
            layers=self.layers,
            cutoffs=CUTOFFS,
            n_runs=self.n_runs,
            seed=self.seed,
        )
        self.fusion_burn, self.feature_cols = fit_fusion_model(dataset, "burning", "logistic")
        self.fusion_aff, _ = fit_fusion_model(dataset, "affected", "logistic")
        return self

    def estimate(self, scenario_id, cutoff, weather_df, thermal_df):
        return estimate_at_checkpoint(
            scenario_id=scenario_id,
            cutoff=cutoff,
            weather_df=weather_df,
            thermal_df=thermal_df,
            layers=self.layers,
            n_runs=self.n_runs,
            seed=self.seed,
            fusion_burn=self.fusion_burn,
            fusion_aff=self.fusion_aff,
            feature_cols=self.feature_cols,
        )


def main() -> None:
    import json as _json

    weather = pd.read_csv("data/raw/weather_packets.csv")
    thermal_raw = pd.read_csv("data/raw/thermal_packets.csv")
    thermal = clean_thermal_packets(thermal_raw)
    truth = pd.read_csv("data/raw/calibration_truth.csv")

    from src.core.fire_sim import load_core_layers

    layers = load_core_layers()

    from src.blackout.reliability import conflict_accuracy, decay_curve

    print("=== Packet decay curve (thermal vs truth at checkpoint) ===")
    dc = decay_curve(thermal[thermal["scenario_id"] == "CAL01"], truth[truth["scenario_id"] == "CAL01"])
    print(dc.to_string(index=False))
    print("\n=== Conflict accuracy ===")
    conf = conflict_accuracy(thermal[thermal["scenario_id"] == "CAL01"], truth[truth["scenario_id"] == "CAL01"])
    print(conf.to_string(index=False))

    print("\nBuilding CAL01 state dataset (200 seeds)...")
    dataset = build_state_dataset(
        scenario_id="CAL01",
        weather_df=weather,
        thermal_df=thermal,
        truth_df=truth,
        layers=layers,
        cutoffs=CUTOFFS,
        n_runs=200,
        seed=42,
    )
    print("dataset rows:", len(dataset))

    fb, fc = fit_fusion_model(dataset, "burning", "logistic")
    fa, _ = fit_fusion_model(dataset, "affected", "logistic")
    fb_hgb, _ = fit_fusion_model(dataset, "burning", "hgb")
    fa_hgb, _ = fit_fusion_model(dataset, "affected", "hgb")

    Path("models").mkdir(exist_ok=True)
    joblib.dump(fb, "models/state_estimator_burning.joblib")
    joblib.dump(fa, "models/state_estimator_affected.joblib")
    joblib.dump(fb_hgb, "models/state_estimator_burning_hgb.joblib")
    joblib.dump(fa_hgb, "models/state_estimator_affected_hgb.joblib")
    Path("models/state_estimator_features.json").write_text(_json.dumps(FEATURES, indent=2))
    print("Saved fusion models.")

    print("\n=== LOCO validation (logistic) ===")
    loco = loco_validation(
        weather_df=weather,
        thermal_df=thermal,
        truth_df=truth,
        layers=layers,
        cutoffs=CUTOFFS,
        n_runs=200,
        seed=42,
        model_type="logistic",
    )
    print(loco.to_string(index=False))
    Path("docs").mkdir(exist_ok=True)
    loco.to_csv("docs/blackout_state_estimator_loco.csv", index=False)
    Path("docs/blackout_state_estimator_loco.json").write_text(
        _json.dumps(loco.to_dict(orient="records"), indent=2)
    )

    print("\n=== LOCO validation (HGB) ===")
    loco_hgb = loco_validation(
        weather_df=weather,
        thermal_df=thermal,
        truth_df=truth,
        layers=layers,
        cutoffs=CUTOFFS,
        n_runs=200,
        seed=42,
        model_type="hgb",
    )
    print(loco_hgb.to_string(index=False))
    loco_hgb.to_csv("docs/blackout_state_estimator_loco_hgb.csv", index=False)

    print("\n=== Leakage test (cutoff 30) ===")
    lt = leakage_test(scenario_id="CAL01", cutoff=30, weather_df=weather, thermal_df=thermal, layers=layers, n_runs=50, seed=42)
    print(lt)
    fp = future_packet_no_influence(scenario_id="CAL01", cutoff=30, weather_df=weather, thermal_df=thermal, layers=layers, n_runs=50, seed=42)
    print("future packet no influence:", fp)

    print("\n=== Robustness report ===")
    rr = robustness_report(
        weather_df=weather,
        thermal_df=thermal,
        truth_df=truth,
        layers=layers,
        cutoffs=(30, 54),
        n_runs=100,
        seed=42,
    )
    print(_json.dumps(rr, indent=2))
    Path("docs/blackout_state_estimator_robustness.json").write_text(_json.dumps(rr, indent=2))

    doc = []
    doc.append("# Blackout fire-state estimator (STEP 5a)\n")
    doc.append("Estimator fuses the calibrated simulator prior with cleaned sensor evidence.\n")
    doc.append("Inputs at checkpoint c use only packets with `available_step <= c`.\n")
    doc.append("\n## LOCO validation (logistic)\n")
    doc.append(loco.to_string(index=False))
    doc.append("\n## Packet decay curve\n")
    doc.append(dc.to_string(index=False))
    doc.append("\n## Conflict accuracy\n")
    doc.append(conf.to_string(index=False))
    doc.append("\n## Robustness (source drop / corruption)\n")
    doc.append("See `docs/blackout_state_estimator_robustness.json`.\n")
    Path("docs/blackout_state_estimator.md").write_text("\n".join(doc))
    print("\nWrote docs/blackout_state_estimator.md")


# Backwards/alias names
build_wind_from_weather_available = build_wind_available
state_estimator = StateEstimator


if __name__ == "__main__":
    main()
