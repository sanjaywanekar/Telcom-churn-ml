"""Central settings: paths, random seed, modelling constants and business assumptions."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# The Kaggle / IBM file name. The synthetic sample uses the same name in data/sample.
CSV_NAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# ---- reproducibility and evaluation ---------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.20        # stratified hold-out, touched ONCE at the end
CV_FOLDS = 5            # stratified K-fold on the training part
N_BOOT = 1000           # bootstrap resamples for confidence intervals

# ---- columns -----------------------------------------------------------------
TARGET = "Churn"
ID_COL = "customerID"

# ---- business assumptions for the threshold analysis ---------------------------
# ILLUSTRATIVE numbers, not facts about any company. Change them to match a real case.
# Logic: we contact every customer whose churn probability is above a threshold.
#   * each contact costs OFFER_COST (discount, call, coupon)
#   * if the contacted customer really was going to leave, the offer works with
#     probability SAVE_RATE and keeps CUSTOMER_VALUE of future margin
OFFER_COST = 20.0
CUSTOMER_VALUE = 300.0
SAVE_RATE = 0.30
