"""Download and prepare the real UCI Bank Marketing dataset."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_data():
    DATA_DIR.mkdir(exist_ok=True)
    csv_path = DATA_DIR / "bank-full.csv"
    if not csv_path.exists():
        request = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            archive = ZipFile(BytesIO(response.read()))
        member = next(name for name in archive.namelist() if name.endswith("bank-full.csv"))
        csv_path.write_bytes(archive.read(member))
    frame = pd.read_csv(csv_path, sep=";")
    y = (frame.pop("y").str.lower() == "yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        frame, y, test_size=0.25, random_state=42, stratify=y
    )
    categorical = X_train.select_dtypes(include="object").columns.tolist()
    numeric = X_train.select_dtypes(exclude="object").columns.tolist()
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])
    return X_train, X_test, y_train, y_test, preprocessor, frame, y
