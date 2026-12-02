from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]  # <repo>/backend
PROJECT_DIR = ROOT_DIR.parent  # <repo>
DEFAULT_DB_PATH = PROJECT_DIR / "data" / "bilard.db"
DEFAULT_MODEL_DIR = PROJECT_DIR / "data" / "models"
DEFAULT_EXPORT_DIR = PROJECT_DIR / "data" / "exports"


@dataclass(frozen=True)
class ERThresholds:
    """Risk-asymmetric thresholds: False Positives are far costlier than False Negatives."""

    # Minimum match probability to auto-merge without human review
    auto_merge_prob: float = 0.955
    # Lower bound for sending ambiguous pairs to the Human-in-the-Loop review queue
    review_queue_prob: float = 0.52
    # Minimum probability for common surnames if NO contextual confirmation exists
    # (forces common homonyms into review queue instead of auto-merging)
    common_name_freq_threshold: float = 0.0018  # e.g., appears in >=0.18% of accounts
    # Spatio-temporal cannot-link distance threshold (km) on the exact same calendar day
    same_day_max_km: float = 140.0
    # Default CueScore avatar filename (ignore avatar match when image is default)
    cuescore_default_avatar_token: str = "862c792ba8eb7f97e626fbe6cbcc59f6"


@dataclass(frozen=True)
class SyncConfig:
    cuescore_poland_country_id: int = 1000273
    cuescore_api_base: str = "https://api.cuescore.com"
    cuescore_web_base: str = "https://cuescore.com"
    pzbil_base: str = "https://pzbil.pl"
    # Polite concurrency & rate limits
    cuescore_max_concurrency: int = 6
    cuescore_rps: float = 5.0
    pzbil_max_concurrency: int = 6
    pzbil_rps: float = 6.0
    request_timeout_s: float = 25.0
    max_retries: int = 4
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    )


THRESHOLDS = ERThresholds()
SYNC_CONFIG = SyncConfig()
