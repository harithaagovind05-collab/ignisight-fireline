# Datasets used

Sources and licence texts are in `docs/data_sources.md` (this folder) and in
`docs/data_sources.md` in the repository root.

## Core datasets

Provided core simulation datasets, released as `real dataset.zip` in the
repository root. Raw tables are expected in `data/raw/` (repository root;
untracked). Cleaned core layers are in `data/processed/core/`.

| File in core dataset | Used for | Source | Licence |
|---|---|---|---|
| `core_reference/terrain.csv` | elevation, slope, fuel density, fuel moisture, burnable mask, land cover code | Provided core simulation datasets (organiser release) | TODO owner: ML lead |
| `core_reference/weather.csv` | hourly wind series (`wind_hourly.npz`, `wind_u.npy`, `wind_v.npy`) | Provided core simulation datasets (organiser release) | TODO owner: ML lead |
| `core_reference/historical_transitions.csv` | historical fire spread transitions for model training and validation | Provided core simulation datasets (organiser release) | TODO owner: ML lead |
| `core_reference/resources.csv` | unit speed, capacity, cooldown and start cells | Provided core simulation datasets (organiser release) | TODO owner: ML lead |
| `calibration_truth.csv` | calibration truth data | Provided core simulation datasets (organiser release) | TODO owner: ML lead |
| `checkpoints.csv` | event/checkpoint table | Provided core simulation datasets (organiser release) | TODO owner: ML lead |
| `scenario_catalog.csv` | scenario list | Provided core simulation datasets (organiser release) | TODO owner: ML lead |
| `sensor_sources.csv` | sensor source table | Provided core simulation datasets (organiser release) | TODO owner: ML lead |
| `thermal_packets.csv` | thermal sensor packets | Provided core simulation datasets (organiser release) | TODO owner: ML lead |
| `weather_packets.csv` | weather packets | Provided core simulation datasets (organiser release) | TODO owner: ML lead |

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

## Which core files the platform reads

The platform reads these core files through `player_data.py`:

- `elevation.npy`
- `slope.npy`
- `fuel_density.npy`
- `fuel_moisture.npy`
- `wind_hourly.csv`
- `resources.csv`

The platform does not read these core files directly:

- `ignition_points.csv`
- `suppression_resources.csv`
- `historical_transitions.csv`
- `scenario_catalog.csv`

TODO owner: ML lead: say whether any of the unread core files should be used by the platform.
