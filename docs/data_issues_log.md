# Data issues log

## Public data cleaning log — Nilgiris test box (`data/processed/public/`)

Source data: `data/supplementary/` (`elevation_copernicus.tif`, `landcover_worldcover.tif`, `weather_openmeteo_2026-02-01_2026-04-15.json`).
Grid: 64 x 64 cells, 100 m per cell, box 6.4 km centred at 11.4442 N, 76.6596 E; bounds west 76.63027, south 11.41547, east 76.68892, north 11.47296 (`data/processed/public/layers_meta.json`).
Builder: `python -m src.data.build_public_layers`; geometry helpers in `src/ml/gridding.py`.

### 1. Elevation
- Input: Copernicus DEM GLO-30 COG window `elevation_copernicus.tif`, 207 x 211 float32 cells in EPSG:4326, pixel 0.00027778 deg (1 arcsec, about 30 m); 30 m source resampled to 100 m target cells. The Open-Meteo fallback `elevation_openmeteo.json` was not used (config `public_data.elevation_source: copernicus_cog`; the COG file exists) and was left untouched.
- Found: source 207 x 211, raster nodata = None, 0 non-finite values, range 1655.13 to 2420.65 m. Resampling with `Resampling.average` (`public_data.elevation_resampling: average` in `config.yaml`) produced 0 empty destination cells before the gap fill.
- Done: reprojected the COG window with `grid_raster_to_grid(..., resampling='average')` (area mean) to 64 x 64 float32. Output range 1669.91 to 2409.61 m, mean 2135.26 m; 0 NaN/inf. Slope computed from this elevation with `compute_slope_grid(elevation, cell_size_m=100)`: range 0.00 to 45.52 deg, mean 11.03 deg.

### 2. Land cover and fuel classes
- Input: ESA WorldCover 2021 v200 window `landcover_worldcover.tif`, 690 x 704 uint8 cells in EPSG:4326, pixel 0.00008333 deg (about 9 to 10 m); resampled to 100 m.
- Found: raster nodata = None; 0 non-finite; total 485,760 source cells. Source class counts: tree cover 10 = 257,690; grassland 30 = 132,996; cropland 40 = 57,040; built-up 50 = 11,833; bare/sparse 60 = 1,155; water 80 = 25,046. Classes 20, 70, 90, 95 and 100 have 0 cells in this window.
- Done: resampled with NEAREST (`resampling='nearest'`) to 64 x 64; 0 empty cells. Resampled class counts (4,096 cells): 10 = 2,176; 30 = 1,135; 40 = 467; 50 = 93; 60 = 8; 80 = 217. Mapped to vegetation density with `public_data.vegetation_classes`: 10 -> 1.0 (2,176 cells), 30 -> 0.6 (1,135), 40 -> 0.45 (467), 50 -> 0.05 (93), 60 -> 0.05 (8), 80 -> 0.0 (217); unknown codes use `public_data.vegetation_default` = 0.0. Non-burnable cells (vegetation == 0, water code 80): 217.
- Fireline fuel classes (`public_data.fuel_class_map`, `data/processed/public/fireline_inputs/fuel_class.npy`): class 0 = 318 cells (7.8%: water 217 + built-up 93 + bare 8), class 1 grass = 1,602 (39.1%: grassland 1,135 + cropland 467), class 2 shola_forest = 2,176 (53.1%: tree cover), class 3 = 0, class 4 scrub = 0. Class 3 is unused because WorldCover has no species split. Tea estates fall in cropland (40), mapped to class 1.

### 3. Weather
- Input: Open-Meteo Historical Weather API cache `weather_openmeteo_2026-02-01_2026-04-15.json` (latitude 11.42355, longitude 76.684494, elevation 2213.0 m).
- Found: 1,776 hourly rows from 2026-02-01 00:00 to 2026-04-15 23:00; expected 1,776 hours so 0 missing hours and 0 duplicate timestamps. 0 NaNs in every variable. Units block: temperature degC (7.6 to 23.3), relative humidity % (23 to 100), precipitation mm (0 to 2.7), wind speed m/s (0 to 5.66), wind direction degrees (1 to 360); timezone GMT and utc_offset_seconds 0.
- Checks: `src/data/fetch_public.py` requests `wind_speed_unit=ms` and `timezone=UTC` and raises `FetchError` if the response wind speed unit is not `m/s`, wind direction unit is not degrees, or timezone/offset is not UTC. `src/data/build_public_layers.py` re-checks the stored `hourly_units` for wind speed `m/s` and wind direction degrees. Both checks pass for this cache.
- Done: converted hourly wind (item 4), then interpolated hourly to 10-minute series with `interpolate_to_10min`: resample to 10-minute bins (mean), reindex to the full 10-minute index, time-linear interpolation (`interpolate(method='time')`), then forward-fill and backward-fill. Output `weather_10min.npz`: 10,651 steps from 2026-02-01 00:00 to 2026-04-15 23:00 (expected 10,651 so 0 missing, 0 duplicate timestamps), 0 NaNs in all 8 arrays. Ranges after interpolation: temperature 7.60 to 23.30 degC, relative humidity 23 to 100 %, precipitation 0 to 2.7 mm, wind speed 0 to 5.66 m/s, wind direction 0.008 to 360 degrees.

### 4. Wind u/v conversion
- Formula (`build_public_layers.py`, `gridding.wind_from_meteorological`): u (east) = -speed * sin(direction), v (north) = -speed * cos(direction). Direction is the meteorological direction the wind comes FROM (0 = north, 90 = east). Wind from the east (90 deg) gives u = -speed (blows towards the west).
- Done: `wind_u.npy` and `wind_v.npy` hold the time mean of the 10-minute series as uniform 64 x 64 float32 layers: wind_u = -1.033835 m/s, wind_v = -0.368356 m/s (constant in space, 0 NaN/inf). The 10-minute series has wind_u range -4.5042 to 1.9607 m/s (mean -1.0338) and wind_v range -5.6049 to 3.6888 m/s (mean -0.3684). `wind_speed` in `weather_10min.npz` is hypot(wind_u, wind_v); `wind_direction` is atan2(-wind_u, -wind_v) in 0..360 degrees.

### 5. Moisture proxy
- Formula (`public_data.moisture_proxy`, `build_public_layers._moisture_proxy`): clip(0.6 * RH/100 + 0.25 * (1 - clip(T/45, 0, 1)) + 0.15 * (precipitation > 0), 0, 1), with weights humidity 0.6, temperature 0.25, precipitation 0.15. Computed per 10-minute step, then time mean over the 10,651 steps.
- Done: `moisture.npy` is a uniform 64 x 64 float32 placeholder with value 0.591913 (min = max = mean), finite. It has no spatial variation.

### 6. NoData and gap handling
- Found: elevation and land-cover windows have nodata = None and 0 non-finite source cells. Weather cache and interpolated series have 0 missing timestamps and 0 NaNs.
- Done (`gridding.grid_raster_to_grid`): nodata values become NaN before reprojection; the destination starts as NaN. After reprojection, NaN cells are filled by one nearest-neighbour pass; any remaining gaps are filled with the mean of the finite destination cells (0 if none). For this elevation window (average) and land-cover window (nearest) 0 cells needed gap filling. `validate_grid` rejects non-finite values and checks shape and range before saving. Output layers have 0 NaN/inf. The 10-minute interpolation ends with forward-fill and backward-fill; the result has 0 NaNs.

### 7. Orientation
- Found: arrays from `grid_raster_to_grid` (rasterio reproject with `from_bounds(west, south, east, north)`) use row 0 = north. Checked against the source rasters: public elevation matches a north-up reprojection with correlation 0.9995 (flipped correlation -0.375); mapped WorldCover vegetation matches north-up on 100% of cells (flipped 39.1%). An earlier note in `src/data/plot_public_layers.py` said row 0 = south; that note was wrong and has been corrected.
- Done: no vertical flip was applied to the public layers. Row 0 = north, row 63 = south, column 0 = west, east = +col. The fireline exports in `data/processed/public/fireline_inputs/` copy the same orientation (no `np.flipud`). The plot now uses `origin='upper'` for north-up map panels. Original public files were not changed.

---

## Synthetic-data cleaning log (auto-generated by `src/ml/clean_data.py`; not public data)

2026-12-19 18:51:25,674 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 18:51:25,675 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 18:51:25,703 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 18:51:25,704 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 18:51:25,704 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 18:51:25,709 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 18:51:25,710 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 18:51:25,712 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 18:51:25,713 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 18:51:25,713 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 18:51:25,717 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 18:51:25,717 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 18:51:59,512 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 18:51:59,513 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 18:51:59,520 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 18:51:59,522 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 18:51:59,522 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 18:51:59,524 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 18:51:59,537 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 18:51:59,539 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 18:51:59,541 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 18:51:59,542 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 18:51:59,544 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 18:51:59,544 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 18:52:16,504 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 18:52:16,504 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 18:52:16,511 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 18:52:16,513 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 18:52:16,513 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 18:52:16,515 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 18:52:16,515 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 18:52:16,516 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 18:52:16,517 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 18:52:16,531 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 18:52:16,535 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 18:52:16,535 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 18:52:27,613 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 18:52:27,613 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 18:52:27,620 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 18:52:27,621 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 18:52:27,621 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 18:52:27,623 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 18:52:27,624 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 18:52:27,625 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 18:52:27,625 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 18:52:27,641 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 18:52:27,642 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 18:52:27,643 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 18:52:47,242 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 18:52:47,243 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 18:52:47,249 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 18:52:47,250 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 18:52:47,251 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 18:52:47,252 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 18:52:47,253 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 18:52:47,254 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 18:52:47,255 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 18:52:47,256 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 18:52:47,257 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 18:52:47,258 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 19:29:20,057 - INFO - Starting data cleaning. Original shape: (3, 2)
- Starting data cleaning. Original shape: (3, 2)
2026-12-19 19:29:20,089 - INFO - Removed 1 duplicate row(s). Shape after: (2, 2)
- Removed 1 duplicate row(s). Shape after: (2, 2)
2026-12-19 19:29:20,091 - INFO - Missing values: 0 -> 0
- Missing values: 0 -> 0
2026-12-19 19:29:20,099 - INFO - Data cleaning complete. Final shape: (2, 2)
- Data cleaning complete. Final shape: (2, 2)
2026-12-19 19:32:10,419 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 19:32:10,420 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 19:32:10,434 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 19:32:10,435 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 19:32:10,435 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 19:32:10,437 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 19:32:10,438 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 19:32:10,439 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 19:32:10,440 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 19:32:10,440 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 19:32:10,447 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 19:32:10,447 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 19:37:21,394 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 19:37:21,396 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 19:37:21,416 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 19:37:21,417 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 19:37:21,417 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 19:37:21,421 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 19:37:21,421 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 19:37:21,423 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 19:37:21,424 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 19:37:21,424 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 19:37:21,428 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 19:37:21,428 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 19:53:15,465 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 19:53:15,467 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 19:53:15,479 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 19:53:15,480 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 19:53:15,481 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 19:53:15,483 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 19:53:15,484 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 19:53:15,486 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 19:53:15,487 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 19:53:15,531 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 19:53:15,536 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 19:53:15,537 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 19:55:57,278 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 19:55:57,279 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 19:55:57,288 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 19:55:57,290 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 19:55:57,291 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 19:55:57,293 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 19:55:57,294 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 19:55:57,295 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 19:55:57,297 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 19:55:57,305 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 19:55:57,308 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 19:55:57,309 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 20:02:19,675 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 20:02:19,677 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 20:02:19,692 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 20:02:19,695 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 20:02:19,697 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 20:02:19,702 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 20:02:19,704 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 20:02:19,705 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 20:02:19,707 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 20:02:19,709 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 20:02:19,712 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 20:02:19,713 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 20:23:24,023 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 20:23:24,025 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 20:23:24,058 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 20:23:24,060 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 20:23:24,060 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 20:23:24,065 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 20:23:24,067 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 20:23:24,070 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 20:23:24,072 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 20:23:24,072 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 20:23:24,076 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 20:23:24,077 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 20:28:31,625 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 20:28:31,635 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 20:28:31,663 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 20:28:31,666 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 20:28:31,667 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 20:28:31,671 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 20:28:31,674 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 20:28:31,677 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 20:28:31,679 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 20:28:31,684 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 20:28:31,690 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 20:28:31,691 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 20:33:45,028 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 20:33:45,029 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 20:33:45,072 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 20:33:45,076 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 20:33:45,078 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 20:33:45,087 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 20:33:45,091 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 20:33:45,096 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 20:33:45,102 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 20:33:45,106 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 20:33:45,120 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 20:33:45,121 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 22:45:04,510 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 22:45:04,511 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 22:45:04,533 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 22:45:04,534 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 22:45:04,534 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 22:45:04,538 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 22:45:04,539 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 22:45:04,540 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 22:45:04,541 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 22:45:04,543 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 22:45:04,545 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 22:45:04,546 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
2026-12-19 23:57:03,130 - INFO - Generated synthetic dataset with 5050 samples
- Generated synthetic dataset with 5050 samples
2026-12-19 23:57:03,135 - INFO - Starting data cleaning. Original shape: (5050, 11)
- Starting data cleaning. Original shape: (5050, 11)
2026-12-19 23:57:03,148 - INFO - Removed 45 duplicate row(s). Shape after: (5005, 11)
- Removed 45 duplicate row(s). Shape after: (5005, 11)
2026-12-19 23:57:03,150 - INFO - Column 'humidity' has 100 missing values
- Column 'humidity' has 100 missing values
2026-12-19 23:57:03,151 - INFO - Column 'wind_speed' has 50 missing values
- Column 'wind_speed' has 50 missing values
2026-12-19 23:57:03,153 - INFO - Filled missing values in 'humidity' with median: 56.0615
- Filled missing values in 'humidity' with median: 56.0615
2026-12-19 23:57:03,154 - INFO - Filled missing values in 'wind_speed' with median: 10.0287
- Filled missing values in 'wind_speed' with median: 10.0287
2026-12-19 23:57:03,156 - INFO - Missing values: 150 -> 0
- Missing values: 150 -> 0
2026-12-19 23:57:03,158 - INFO - Converted temperature from Fahrenheit to Celsius (max was 103.9)
- Converted temperature from Fahrenheit to Celsius (max was 103.9)
2026-12-19 23:57:03,161 - INFO - Converted wind_speed from km/h to m/s (max was 71.8)
- Converted wind_speed from km/h to m/s (max was 71.8)
2026-12-19 23:57:03,163 - INFO - Target column 'fire' unique values: [0 1]
- Target column 'fire' unique values: [0 1]
2026-12-19 23:57:03,164 - INFO - Data cleaning complete. Final shape: (5005, 11)
- Data cleaning complete. Final shape: (5005, 11)
