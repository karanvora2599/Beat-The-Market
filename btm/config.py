import math
import os
import re
from dataclasses import dataclass, fields
from datetime import date

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    databento_dataset: str = "XNAS.ITCH"
    symbol: str = "SPY"
    start_date: date = date(2024, 1, 2)
    end_date: date = date(2024, 2, 1)
    initial_capital: float = 100_000.0
    lookback: int = 14
    band_multiplier: float = 1.0
    vol_target: float = 0.02
    max_leverage: float = 4.0
    commission_per_share: float = 0.0035
    slippage_per_share: float = 0.001
    latency_ms: int = 50
    max_missing_minutes: int = 0

    def __post_init__(self):
        if self.start_date >= self.end_date:
            raise ValueError("END_DATE must be later than START_DATE.")
        for value in (self.symbol, self.databento_dataset):
            if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]*", value):
                raise ValueError("Specify one uppercase symbol and one dataset.")
        if self.lookback < 2 or not 0 <= self.latency_ms < 60_000:
            raise ValueError("LOOKBACK must be >= 2 and LATENCY_MS in [0, 60000).")
        if not 0 <= self.max_missing_minutes < 30:
            raise ValueError("MAX_MISSING_MINUTES must be between 0 and 29 per session.")
        for key in (
            "initial_capital",
            "band_multiplier",
            "vol_target",
            "max_leverage",
            "commission_per_share",
            "slippage_per_share",
        ):
            value = getattr(self, key)
            if (
                not math.isfinite(value)
                or value < 0
                or (value == 0 and not key.endswith("_per_share"))
            ):
                raise ValueError(f"Invalid {key.upper()}.")

    @classmethod
    def load(cls):
        load_dotenv(".env", override=False)
        values = {}
        for field in fields(cls):
            key = field.name.upper()
            raw = os.environ.get(key)
            if raw is not None:
                parse = date.fromisoformat if field.type == date else field.type
                try:
                    values[field.name] = parse(raw.strip())
                except ValueError:
                    raise ValueError(f"Invalid {key} in environment.") from None
        return cls(**values)
