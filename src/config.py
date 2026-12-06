"""Central configuration for PolaPrice LK.

Every script imports paths, horizons, thresholds, seeds and the item -> region
weather mapping from here, so nothing is hard-coded elsewhere.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths (relative to the repository root, so scripts work from any machine)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
APP_DATA_DIR = DATA_DIR / "app"

MAIN_TABLE = PROCESSED_DIR / "food_prices_with_drivers.csv"
PRICES_LONG = PROCESSED_DIR / "prices_weekly_long.csv"
WEEKLY_DRIVERS = PROCESSED_DIR / "weekly_drivers.csv"

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42

# --------------------------------------------------------------------------
# Task definition
# --------------------------------------------------------------------------
HORIZONS = (1, 4)                 # weeks ahead (main models: tuned, full evaluation)
LONG_HORIZONS = tuple(range(8, 17))  # extra app horizons 8..16 (src/train_long.py): DCS publishes with a delay,
                                     # so these reach every week of "today" and the month after
APP_HORIZONS = HORIZONS + LONG_HORIZONS
MIN_ITEM_COVERAGE = 0.8           # only model items observed in >= 80% of weeks (106 items)

# Direction label derived from the forecast log return.
# +/-5% is roughly the typical 4-week move of stable packaged goods, so a move beyond it
# is meaningful for a household or small business budget.
DIRECTION_THRESHOLD = 0.05
DIRECTION_LABELS = ("Fall", "Stable", "Rise")

# --------------------------------------------------------------------------
# Time-based validation (years refer to the year of week t)
# --------------------------------------------------------------------------
TEST_START_YEAR = 2025            # hold-out: 2025-01-W1 -> last week with a target
CV_FOLDS = (                      # rolling origin on data <= 2024
    (2021, 2022),                 # train <= 2021, validate 2022
    (2022, 2023),                 # train <= 2022, validate 2023
    (2023, 2024),                 # train <= 2023, validate 2024
)
CONFORMAL_YEAR = 2024             # residuals used for split-conformal intervals
INTERVAL_COVERAGE = 0.80

# --------------------------------------------------------------------------
# Item -> producing / fishing region weather mapping (see report, section 3)
# --------------------------------------------------------------------------
REGION_GROUPS = {
    "upcountry":  ["nuwara_eliya", "badulla"],
    "lowcountry": ["dambulla", "matale", "kurunegala"],
    "jaffna":     ["jaffna"],
    "bigonion":   ["matale", "dambulla"],
    "rice":       ["anuradhapura", "polonnaruwa"],
    "coconut":    ["kurunegala"],
    "fish":       ["negombo", "galle", "trincomalee"],
    "colombo":    ["colombo"],
}

CATEGORY_TO_REGION = {
    "Up Country Vegetables": "upcountry",
    "Potatoes": "upcountry",
    "Low Country Vegetables": "lowcountry",
    "Leaves": "lowcountry",
    "Fruits": "lowcountry",
    "Red Onions": "jaffna",
    "Big Onions": "bigonion",
    "Rice": "rice",
    "Coconut": "coconut",
    "Oils and Fats": "coconut",
    "Sea Fish (Large)": "fish",
    "Sea Fish (Small)": "fish",
    "Dried Fish": "fish",
}
DEFAULT_REGION = "colombo"        # import / FX-driven items: Colombo rain only

# Weather columns available in the dataset (see data/DATA_CARD.md)
TEMP_LOCATIONS = ["nuwara_eliya", "badulla", "dambulla", "jaffna"]
WIND_LOCATIONS = ["negombo", "galle", "trincomalee"]

# Human-readable region names, used in plain-English SHAP reasons
REGION_NAMES = {
    "upcountry": "Nuwara Eliya / Welimada",
    "lowcountry": "Dambulla / Matale / Kurunegala",
    "jaffna": "Jaffna",
    "bigonion": "Matale / Dambulla",
    "rice": "Anuradhapura / Polonnaruwa",
    "coconut": "Kurunegala",
    "fish": "the fishing ports (Negombo, Galle, Trincomalee)",
    "colombo": "Colombo",
}

# Categories treated as "volatile" in the evaluation breakdown: median |4-week log change| >= 5%
# (computed in notebooks/01_eda.ipynb). Leaves look volatile but are stable in most weeks (2.6%).
VOLATILE_CATEGORIES = [
    "Up Country Vegetables", "Low Country Vegetables", "Red Onions", "Big Onions", "Betel Leaves",
    "Eggs", "Potatoes", "Fruits", "Arecanuts", "Sea Fish (Small)", "Sea Fish (Large)",
]

# Showcase items for plots / report (product codes; local big onions have only 23% coverage,
# so the imported variety is used)
SHOWCASE_ITEMS = [
    "Tomatoe_No1._UPCVEG_1kg",
    "Carrot_UPCVEG_1kg",
    "Green_Chillies_LCVEG_1kg",
    "B.Onions_Imported_BIGONIONS_1kg",
    "Coconut_Average_COCONUT_Each",
    "Balaya_SEAFISH_LARGE_1Kg",
]

# Links (filled in once published)
KAGGLE_DATASET_URL = "https://www.kaggle.com/datasets/shinthurie/ri-lanka-food-prices-and-drivers-2017-2026"
GITHUB_URL = "https://github.com/Shinthurie/polaprice-lk"
APP_URL = "https://polaprice-lk-2nymzxtbbxjyp3qrcaxgjc.streamlit.app/"
