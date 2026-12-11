"""Project-wide constants: data locations, column groups and reproducibility settings."""

GITHUB_USER = "dougieboat"
REPO_NAME = "moto-insurance-claim-prediction"
RAW_BASE_URL = f"https://raw.githubusercontent.com/{GITHUB_USER}/{REPO_NAME}/main/data"
APP_URL = "https://moto-insurance-claim-predictor.streamlit.app"
REPO_URL = f"https://github.com/{GITHUB_USER}/{REPO_NAME}"

TRAIN_URL = f"{RAW_BASE_URL}/Train.csv"
TEST_URL = f"{RAW_BASE_URL}/Test.csv"
STATES_URL = f"{RAW_BASE_URL}/NigerianStateNames.csv"
DEFINITIONS_URL = f"{RAW_BASE_URL}/VariableDefinitions.csv"

TARGET = "target"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5

# The cleaning step renames the raw columns to short lower-case names (raw name -> new name).
COLUMN_NAMES = {
    "ID": "id",
    "Policy Start Date": "policy_start_date",
    "Policy End Date": "policy_end_date",
    "Gender": "gender",
    "Age": "age",
    "First Transaction Date": "first_transaction_date",
    "No_Pol": "num_policies",
    "Car_Category": "car_category",
    "Subject_Car_Colour": "car_colour",
    "Subject_Car_Make": "car_make",
    "LGA_Name": "lga",
    "State": "state",
    "ProductName": "product",
}

# Columns produced by the cleaning step and consumed by the model.
# start_quarter is engineered but never used: it repeats start_month
# (very high VIF, see Multicollinearity in the notebook). Whether start_month itself
# is used is decided by the notebook's out-of-time check and stored in its settings file.
BASE_NUMERIC_FEATURES = ["num_policies", "duration_days"]
MONTH_FEATURE = "start_month"
AGE_FEATURES = ["age", "gender"]  # gender is needed to impute age per segment
CATEGORICAL_FEATURES = [
    "gender",
    "age_status",
    "car_category",
    "car_colour",
    "car_make",
    "lga",
    "state",
    "product",
]

# Raw input columns a scoring file must contain (Test.csv layout).
RAW_COLUMNS = [
    "ID",
    "Policy Start Date",
    "Policy End Date",
    "Gender",
    "Age",
    "First Transaction Date",
    "No_Pol",
    "Car_Category",
    "Subject_Car_Colour",
    "Subject_Car_Make",
    "LGA_Name",
    "State",
    "ProductName",
]
# Columns the model cannot work without (the rest may be blank).
REQUIRED_COLUMNS = ["Policy Start Date", "Policy End Date", "ProductName"]

# Written by the notebook: the chosen model, its tuned settings and the holdout results.
SETTINGS_PATH = "notebooks/outputs/model_settings.json"
MODEL_PATH = "model/claim_model.joblib"
METADATA_PATH = "model/model_metadata.json"
