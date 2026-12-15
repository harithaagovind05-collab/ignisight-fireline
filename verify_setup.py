"""Import every required library and print its version."""
import importlib
import sys
import traceback

MODULES = [
    # Core
    "numpy", "pandas", "scipy", "matplotlib", "seaborn", "plotly",
    "sklearn", "xgboost", "lightgbm",
    # Geospatial
    "geopandas", "shapely", "rasterio", "folium", "streamlit_folium",
    # Deep learning
    "torch", "torchvision", "torchaudio",
    # Computer vision
    "cv2", "ultralytics", "PIL",
    # Audio
    "librosa", "soundfile", "transformers",
    # App / demo
    "streamlit", "fastapi", "uvicorn", "requests",
    # Optimisation / simulation
    "networkx", "simpy",
    # Notebook stack
    "jupyterlab", "ipykernel",
]

failed = []
for name in MODULES:
    try:
        m = importlib.import_module(name)
        version = (
            getattr(m, "__version__", None)
            or getattr(m, "version", None)
            or getattr(m, "__version__", "n/a")
        )
        print(f"OK    {name:20s} {version}")
    except Exception as e:  # noqa: BLE001
        failed.append((name, repr(e)))
        print(f"FAIL  {name:20s} {e!r}")
        traceback.print_exc()

print()
if failed:
    print(f"{len(failed)} FAILURES:")
    for name, err in failed:
        print(f"  - {name}: {err}")
    sys.exit(1)
print(f"All {len(MODULES)} modules imported successfully.")
