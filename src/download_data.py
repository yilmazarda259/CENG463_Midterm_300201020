"""Downloads the two public datasets into data/ (only if they are missing)."""
from sklearn.datasets import fetch_california_housing, fetch_openml

from common import DATA_DIR

adult = DATA_DIR / "adult.csv"
cal = DATA_DIR / "california_housing.csv"
if not adult.exists():
    # UCI Adult / Census Income, OpenML data id 1590 (name "adult", version 2)
    fetch_openml("adult", version=2, as_frame=True, parser="auto").frame.to_csv(adult, index=False)
if not cal.exists():
    fetch_california_housing(as_frame=True).frame.to_csv(cal, index=False)
print("data ready:", adult.exists(), cal.exists())
