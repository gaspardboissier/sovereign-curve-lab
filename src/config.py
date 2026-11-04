"""
Central configuration for the project.

Every other script imports its paths and settings from here, so that a change
(e.g. the start date of the sample) only has to be made in one place.
"""

from pathlib import Path
import os

from dotenv import load_dotenv

# --- Paths -----------------------------------------------------------------
# PROJECT_ROOT is the folder that contains "src", "data", "app", etc.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

# Make sure the data folders exist (harmless if they already do).
DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

# --- Secrets ---------------------------------------------------------------
# The FRED API key is read from the local ".env" file, never written in the code.
load_dotenv(PROJECT_ROOT / ".env")
FRED_API_KEY = os.getenv("FRED_API_KEY", "").strip()

# --- Sample ----------------------------------------------------------------
# The ECB euro area yield curve starts in September 2004:
# this sets the common start date for the EUR vs US comparison.
START_DATE = "2004-09-01"


def check_setup() -> None:
    """Print a quick diagnostic of the configuration."""
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Raw data dir : {DATA_RAW}")
    if FRED_API_KEY:
        print("FRED API key : found")
    else:
        print("FRED API key : MISSING -> paste it in the .env file")


if __name__ == "__main__":
    check_setup()
