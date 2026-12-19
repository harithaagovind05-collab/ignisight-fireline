# Data sources — summit-expedition practice samples

All samples are **small practice subsets** downloaded 2026-12-15 for local
experimentation only. Total downloaded size: **~22 MB** (well under the
500 MB budget). Datasets and weights are **not committed to Git** (see
`.gitignore`); manifests are committed so anyone can regenerate the exact
same files.

**Disk check before download:** 23.4 GiB free on `C:` (above the 20 GB
stop threshold).

---

## 1. Forest fire — `data/fire/`

| File | Source | Licence | Size |
|---|---|---|---|
| `algerian_forest_fires.csv` (244 rows) | UCI Machine Learning Repository, **Algerian Forest Fires** (ID 547, DOI 10.24432/C5KW4N) — weather/FWI indices for Bejaia & Sidi Bel Abbès, Algeria (Jun–Sep 2012), target `Classes` = fire / not fire | **CC BY 4.0** (dataset-level licence on the UCI page; cite the DOI, credit creator Faroudja Abid) | 17 KB |

- Dataset page: https://archive.ics.uci.edu/dataset/547/algerian+forest+fires+dataset
- Direct file: https://archive.ics.uci.edu/static/public/547/data.csv
- Columns: `region, day, month, year, Temperature, RH, Ws, Rain, FFMC, DMC, DC, ISI, BUI, FWI, Classes`
- Note: the UCI site serves this dataset under ID **547** (the previously
  circulated ID 470 now resolves to an unrelated Parkinson's dataset).

## 2. Wildlife images — `data/wildlife_images/`

- **Source:** iNaturalist public observations API
  (`https://api.inaturalist.org/v1/observations`, `quality_grade=research`,
  `photos=true`, sorted by votes). First photo of each observation,
  resized to iNaturalist's `medium` (~680 px) rendition.
- **Sample:** 120 images — 24 each of Asian elephant (*Loxodonta africana*),
  lion (*Panthera leo*), giraffe (*Giraffa camelopardalis*),
  zebra (*Equus zebra*), Indian peafowl (*Pavo cristatus*).
  Folders: `asian_elephant/ lion/ giraffe/ zebra/ indian_peafowl/`,
  files named `<species>_<observation_id>.jpg`.
- **Licence:** per-photo, as recorded in `manifest.json` (120 photos):
  CC BY-NC ×81, CC BY ×14, CC BY-NC-ND ×5, CC BY-NC-SA ×4, CC BY-SA ×2,
  CC0 ×3, and 11 photos with no licence code returned (treat as
  **all-rights-reserved / do not redistribute**). **Non-commercial research
  use only — do not use commercially or redistribute the photos.**
  Attribution: cite the iNaturalist observation URL in `manifest.json`.
- **Manifest:** `data/wildlife_images/manifest.json` (observation ID,
  licence, photo URL, observation URL, byte size per file).
- **Size:** 13.1 MB total.

To expand later (e.g. to 100–200 images), re-run the same API call with a
larger `per_page` / extra pages and more per-species targets — each
`medium` image is ~20–270 KB, so 200 images ≈ 20–50 MB.

## 3. Bird-call audio — `data/wildlife_audio/`

- **Source:** Xeno-canto (https://xeno-canto.org) — direct recording files
  linked from the species pages. API v3 now requires a free personal API
  key, so the files were fetched from their public CDN URLs instead;
  each recording page shows its own licence.
- **Sample (1 clip per species):**

  | File | Species | XC ID | Duration | Licence (page) |
  |---|---|---|---|---|
  | `asian_koel_XC1192379.mp3` | Asian Koel (*Eudynamys scolopaceus*) | XC1192379 | 23.4 s @ 44.1 kHz | CC BY-NC-SA 4.0 |
  | `spotted_dove_XC1200947.mp3` | Spotted Dove (*Spilopelia chinensis*) | XC1200947 | 9.8 s @ 48 kHz | CC BY-NC-SA 4.0 |
  | `common_myna_XC1187893.mp3` | Common Myna (*Acridotheres tristis*) | XC1187893 | 20.3 s @ 48 kHz | CC BY-NC-SA 4.0 |

- **Verify per-recording:** open `https://xeno-canto.org/<XC_ID>` — licences
  are set by each recordist; if a future clip differs, use that page's licence.
- **Size:** 1.4 MB total. All three verified loadable with `librosa.load`.
- **Manifest:** `data/wildlife_audio/manifest.json`.

## 4. Model weights — `models/`

| File | Source | Licence | Size |
|---|---|---|---|
| `yolov8n.pt` | Ultralytics YOLOv8 **nano** detect weights (COCO pretrained), https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt | **AGPL-3.0** (Ultralytics code & weights; a commercial licence is available from Ultralytics) | 6.2 MB |

Load with: `from ultralytics import YOLO; YOLO("models/yolov8n.pt")`
(task `detect`, loads/runs on CPU).

---

## Do-not-commit reminder

`data/` contents (except `.gitkeep`) and `models/*.pt` are git-ignored by
design — datasets/weights must never be pushed. The committed
`manifest.json` files + this document are the reproducible record.

## Regeneration

```powershell
# fire (single file)
curl -o data/fire/algerian_forest_fires.csv https://archive.ics.uci.edu/static/public/547/data.csv

# images + audio: re-run the iNaturalist / Xeno-canto fetches recorded in the
# manifests (per-file URLs are stored in each manifest.json).

# YOLO weights (from project root, venv active)
python -c "from ultralytics import YOLO; YOLO('models/yolov8n.pt')"
```

## Public supplementary downloads

| Dataset | URL | Date downloaded | Licence | Used for |
|---|---|---|---|---|
| Elevation (old cache: Open-Meteo Elevation API, Copernicus DEM GLO-90) | https://api.open-meteo.com/v1/elevation | 2026-12-20 | API data: CC BY 4.0 (Open-Meteo; attribution "Weather data by Open-Meteo.com" linked to https://open-meteo.com/; terms: https://open-meteo.com/en/licence). Elevation data: Copernicus DEM GLO-90 free licence with attribution notice "© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved" (terms: https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf; API docs: https://open-meteo.com/en/docs/elevation-api) | Old 16x16 elevation cache, kept untouched and not used in the current build |
| Land cover (ESA WorldCover 2021 v200, 10 m) | https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N09E075_Map.tif | 2026-12-20 | CC BY 4.0 (terms: https://worldcover2021.esa.int/download; licence: https://creativecommons.org/licenses/by/4.0/). Attribution: "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium". Citation: Zanaga et al. 2022, doi:10.5281/zenodo.7254221 | Vegetation layer for the 64x64 grid |
| Hourly weather (Open-Meteo Historical Weather API) | https://archive-api.open-meteo.com/v1/archive | 2026-12-20 | API data: CC BY 4.0 (Open-Meteo; terms: https://open-meteo.com/en/licence; attribution "Weather data by Open-Meteo.com" linked to https://open-meteo.com/). Underlying models ERA5/ECMWF and national weather services keep their own open licences | Wind, temperature, humidity, precipitation and moisture proxy layers / time series |
| Elevation (Copernicus DEM GLO-30, 30 m COG window, AWS Open Data) | https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N11_00_E076_00_DEM/Copernicus_DSM_COG_10_N11_00_E076_00_DEM.tif | 2026-12-20 | Copernicus DEM GLO-30 free and open licence COP-DEM-GLO-30-F (not CC BY 4.0; terms: https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf; AWS registry: https://registry.opendata.aws/copernicus-dem). Attribution notice: "© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved". Modified data notice: "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved". Citation DOI: https://doi.org/10.5270/ESA-c5d3d65 | Elevation and slope layers for the 64x64 grid (native 30 m window, area-average resample) |
