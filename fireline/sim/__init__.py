"""THE FIRELINE simulation package (64x64 wildfire grid simulator)."""

from .config import load_config
from .engine import simulate
from .montecarlo import burn_probability
from .state import (
    BURNED,
    BURNING,
    BURNT,
    SUPPRESSED,
    UNBURNT,
    make_controlled_state,
    make_state,
)
from .strategy import BaseStrategy, NearestBurningStrategy, NoOpStrategy
from .weather import weather_at

__all__ = [
    "load_config",
    "make_state",
    "make_controlled_state",
    "simulate",
    "burn_probability",
    "weather_at",
    "BaseStrategy",
    "NoOpStrategy",
    "NearestBurningStrategy",
    "UNBURNT",
    "BURNING",
    "BURNT",
    "SUPPRESSED",
    "BURNED",
]
