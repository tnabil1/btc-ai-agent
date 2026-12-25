"""Configuration : variables d'environnement (.env) et réglages modifiables dans l'interface."""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SL_HARD_LIMIT = 400.0  # règle absolue du cahier des charges, volontairement non configurable
TIMEFRAMES = ("1m", "5m", "15m", "1h", "4h", "12h", "1d")
BASE_TF = "15m"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="AI_", extra="ignore", populate_by_name=True)

    data_engine_url: str = Field("http://127.0.0.1:8000", validation_alias="DATA_ENGINE_URL")
    data_engine_api_key: str = Field("", validation_alias="DATA_ENGINE_API_KEY")
    data_dir: Path = Path("data")
    host: str = "127.0.0.1"
    port: int = 8100
    log_level: str = "INFO"

    history_start: date = date(2017, 8, 17)
    first_test: date = date(2020, 1, 1)  # début des périodes de test hors échantillon
    fold_months: int = 6
    holdout_months: int = 12  # période finale, jamais utilisée pour choisir
    deep_learning: bool = True
    deep_max_samples: int = 24_000
    deep_epochs: int = 8
    threads: int = 0  # 0 : tous les cœurs
    retrain_days: int = 30
    auto_retrain: bool = True


class TradingConfig(BaseModel):
    """Réglages de décision. Les bornes empêchent de contourner les règles de sécurité."""
    max_sl_distance: float = Field(SL_HARD_LIMIT, gt=0, le=SL_HARD_LIMIT)
    min_risk_reward: float = Field(2.0, ge=1.0, le=5.0)
    min_expected_value_r: float = Field(0.05, ge=0.0, le=2.0)
    min_model_agreement: float = Field(0.66, ge=0.5, le=1.0)
    risk_per_trade_pct: float = Field(0.5, gt=0, le=2.0)
    capital: float = Field(10_000, gt=0, le=1e9)
    fee_pct: float = Field(0.05, ge=0, le=1)  # par exécution
    slippage_pct: float = Field(0.02, ge=0, le=1)
    event_blackout_minutes: int = Field(60, ge=0, le=720)
    allow_long: bool = True
    allow_short: bool = True

    @model_validator(mode="after")
    def one_side(self) -> TradingConfig:
        if not (self.allow_long or self.allow_short):
            raise ValueError("au moins une direction doit être autorisée")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
