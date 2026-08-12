import os
import shutil
import logging
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
load_dotenv()

# ── Logging setup ─────────────────────────────────────────────
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "retrain.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

MODEL_PATH = Path("models/lightgbm_stock_signal.pkl")
ET = ZoneInfo("America/New_York")
BEST_RETRAIN_START_HOUR = int(os.getenv("RETRAIN_START_HOUR", "16"))
BEST_RETRAIN_END_HOUR = int(os.getenv("RETRAIN_END_HOUR", "23"))
POLL_INTERVAL_SECONDS = int(os.getenv("RETRAIN_POLL_SECONDS", "900"))
MAX_WAIT_HOURS = int(os.getenv("RETRAIN_MAX_WAIT_HOURS", "12"))


def now_et() -> datetime:
    return datetime.now(ET)


def get_model_age_hours(now: Optional[datetime] = None) -> Optional[float]:
    if not MODEL_PATH.exists():
        return None
    reference_time = now or now_et()
    model_time = datetime.fromtimestamp(MODEL_PATH.stat().st_mtime, tz=ET)
    return max(0.0, (reference_time - model_time).total_seconds() / 3600.0)


def is_best_retrain_window(now: Optional[datetime] = None) -> bool:
    current_time = now or now_et()
    if current_time.weekday() >= 5:
        return False
    return BEST_RETRAIN_START_HOUR <= current_time.hour < BEST_RETRAIN_END_HOUR


def should_retrain(now: Optional[datetime] = None, force: bool = False) -> bool:
    if force:
        return True

    current_time = now or now_et()
    if not is_best_retrain_window(current_time):
        return False

    age_hours = get_model_age_hours(current_time)
    if age_hours is None:
        return True

    return age_hours >= 6.0


def wait_for_best_window(max_wait_hours: int = MAX_WAIT_HOURS) -> bool:
    deadline = now_et() + timedelta(hours=max_wait_hours)
    while True:
        current_time = now_et()
        if should_retrain(current_time):
            return True
        if current_time >= deadline:
            return False
        log.info("Waiting for the best retraining window (after market close on weekdays)...")
        time.sleep(POLL_INTERVAL_SECONDS)


def run_retrain(dry_run: bool = False, wait_for_window: bool = True) -> bool:
    log.info("═" * 50)
    log.info("Adaptive retrain check started")

    force = os.getenv("FORCE_RETRAIN", "").lower() in {"1", "true", "yes"}
    if not force and not should_retrain(force=force):
        if not wait_for_window:
            log.info("Skipping retrain outside the best window")
            return False

        if not wait_for_best_window():
            log.info("Timed out waiting for a suitable retraining window")
            return False

    log.info("Best retraining window reached; starting retrain")

    backup_path = None
    try:
        if MODEL_PATH.exists():
            ts = now_et().strftime("%Y%m%d_%H%M")
            backup_path = MODEL_PATH.with_name(f"lightgbm_stock_signal_{ts}.pkl")
            shutil.copy2(MODEL_PATH, backup_path)
            log.info(f"Backed up current model → {backup_path}")

        if dry_run:
            log.info("Dry run enabled; skipping training step")
            return True

        from train_model import train
        train()

        log.info("Retrain completed successfully")
        return True

    except Exception:
        log.error("Retrain FAILED — previous model preserved")
        log.error(traceback.format_exc())

        if MODEL_PATH.exists() and backup_path is not None:
            shutil.copy2(backup_path, MODEL_PATH)
            log.warning(f"Restored backup model from {backup_path}")
        return False


if __name__ == "__main__":
    dry_run = os.getenv("DRY_RUN", "").lower() in {"1", "true", "yes"}
    run_retrain(dry_run=dry_run)