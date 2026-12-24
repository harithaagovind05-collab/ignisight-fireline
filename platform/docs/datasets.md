# Datasets used

Sources and licence texts are in `docs/data_sources.md` (this folder) and in
`docs/data_sources.md` in the repository root.

## Core datasets

Provided core simulation datasets, released as `real dataset.zip` in the
repository root. Raw tables are expected in `data/raw/` (repository root;
untracked). Cleaned core layers are in `data/processed/core/`.

| File in core dataset | Used for | Source | Licence |
|---|---|---|---|
| `core_reference/terrain.csv` | elevation, slope, fuel density, fuel moisture, burnable mask, land cover code | Provided core simulation datasets (organiser release) | not recorded |
| `core_reference/weather.csv` | hourly wind series (`wind_hourly.npz`, `wind_u.npy`, `wind_v.npy`) | Provided core simulation datasets (organiser release) | not recorded |
| `core_reference/historical_transitions.csv` | historical fire spread transitions for model training and validation | Provided core simulation datasets (organiser release) | not recorded |
| `core_reference/resources.csv` | unit speed, capacity, cooldown and start cells | Provided core simulation datasets (organiser release) | not recorded |
| `calibration_truth.csv` | calibration truth data | Provided core simulation datasets (organiser release) | not recorded |
| `checkpoints.csv` | event/checkpoint table | Provided core simulation datasets (organiser release) | not recorded |
| `scenario_catalog.csv` | scenario list | Provided core simulation datasets (organiser release) | not recorded |
| `sensor_sources.csv` | sensor source table | Provided core simulation datasets (organiser release) | not recorded |
| `thermal_packets.csv` | thermal sensor packets | Provided core simulation datasets (organiser release) | not recorded |
| `weather_packets.csv` | weather packets | Provided core simulation datasets (organiser release) | not recorded |

Licence of the core datasets: Provided to participants for OOTY HACKS 2026; licence or terms of use not stated by the organizers.

Source: ML lead, 2026-12-23

## Supplementary datasets

Nilgiris public test-area layers, 64 x 64 grid at 100 m cells. Used by the
real-data adapters (`platform/src/data/real_adapters.py`) from
`data/processed/public/` in the repository root. These are small committed
public layers, not the core datasets.

| Dataset | Layer / use | Source | Licence |
|---|---|---|---|
| Copernicus DEM GLO-30 (30 m) | elevation and slope (`elevation.npy`, `slope.npy`) | Copernicus DEM GLO-30 via AWS Open Data registry (30 m COG window) | Copernicus DEM GLO-30 free and open licence COP-DEM-GLO-30-F (not CC BY 4.0). Attribution: "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved" |
| ESA WorldCover 2021 v200 (10 m) | land cover and vegetation density (`vegetation.npy`) | ESA WorldCover 2021 v200, tile N09E075 | CC BY 4.0. Attribution: "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium" (Zanaga et al., 2022, doi:10.5281/zenodo.7254221) |
| Open-Meteo Historical Weather API | hourly weather, wind and moisture proxy (`weather_10min.npz`, `moisture.npy`, wind layers) | https://archive-api.open-meteo.com/v1/archive | API data CC BY 4.0. Attribution: "Weather data by Open-Meteo.com" (https://open-meteo.com/). Underlying models ERA5/ECMWF and national weather services keep their own open licences |
| Open-Meteo Elevation API (old cache, not used in the current build) | Old 16 x 16 elevation cache only | https://api.open-meteo.com/v1/elevation | API data CC BY 4.0; elevation data from Copernicus DEM GLO-90 with the Copernicus attribution notice |

## Core files in `real dataset.zip`

The archive has 10 files:

- `core_reference/terrain.csv`
- `core_reference/weather.csv`
- `core_reference/historical_transitions.csv`
- `core_reference/resources.csv`
- `calibration_truth.csv`
- `checkpoints.csv`
- `scenario_catalog.csv`
- `sensor_sources.csv`
- `thermal_packets.csv`
- `weather_packets.csv`

## Which core files the platform reads

The platform reads these core files from the archive:

- `core_reference/resources.csv` (`src/data/core_units.py`, `src/data/real_adapters.py`)
- `scenario_catalog.csv` (`check_contract.py`, when a run records `scenario_id`)

The platform reads these derived layers in `data/processed/core/` through `player_data.py` (built from `core_reference/terrain.csv` and `core_reference/weather.csv` per `docs/cleaning_log.md`):

- `elevation.npy`
- `slope.npy`
- `fuel_density.npy`
- `fuel_moisture.npy`
- `wind_hourly.npz`

The platform does not read these core files directly:

- `core_reference/terrain.csv`
- `core_reference/weather.csv`
- `core_reference/historical_transitions.csv`
- `calibration_truth.csv`
- `checkpoints.csv`
- `sensor_sources.csv`
- `thermal_packets.csv`
- `weather_packets.csv`

historical_transitions.csv is used. It trains the spread model, and the dashboard shows its results (metrics and feature importance) through model_metrics.json. The raw rows don't need to be shown. calibration_truth.csv and scenario_catalog.csv are used to calibrate and check both simulators against the labelled CAL01 fire. The dashboard should show them only through validation_cal01.json (the Validation page), not the raw files. The thermal and weather packets, checkpoints and sensor sources are used by the Blackout pipeline. The dashboard should show the derived Blackout results in outputs/blackout (BLIND01 and BLIND02 forecasts, source reliability, the containment plan) if time allows. The raw packets should not be read at run time, because the raw data is not redistributed and the dashboard must work offline on a fresh clone.

Source: ML lead, 2026-12-23
