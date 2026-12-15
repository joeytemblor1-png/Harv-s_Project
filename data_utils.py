"""Data loading, validation and preparation (mirrors the Colab notebook)."""
import io
import pandas as pd

LEVELS = ["Elementary", "Junior High School", "Senior High School"]
REQUIRED = ["School Year", "Geolocation_Code", "Type of School"] + LEVELS
TYPE_CODE_MAP = {1: "Private", 2: "Public", 3: "Total"}


def year_label(y):
    """1 -> '2019-2020', 6 -> '2024-2025' (same mapping used in the Colab projection)."""
    try:
        y = int(y)
        return f"{2018 + y}-{2019 + y}"
    except (TypeError, ValueError):
        return str(y)


def read_any(uploaded):
    """Read a Streamlit UploadedFile (csv / xlsx / xls / json) or a path into a DataFrame."""
    name = getattr(uploaded, "name", str(uploaded)).lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded)
    if name.endswith(".json"):
        return pd.read_json(uploaded)
    raise ValueError("Unsupported file type. Please upload a .csv, .xlsx, .xls or .json file.")


def normalise(df):
    """Make light, safe fixes so slightly different exports still work."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    # Encoded 'Type of School' (1/2/3) -> labels, using School_Type_Code when needed
    if "Type of School" not in df.columns and "School_Type_Code" in df.columns:
        df["Type of School"] = df["School_Type_Code"].map(TYPE_CODE_MAP)
    elif "Type of School" in df.columns and pd.api.types.is_numeric_dtype(df["Type of School"]):
        df["Type of School"] = df["Type of School"].map(TYPE_CODE_MAP)
    if "Geolocation" in df.columns:
        df["Geolocation"] = df["Geolocation"].astype(str).str.lstrip(".").str.strip()
    return df


def missing_columns(df):
    return [c for c in REQUIRED if c not in df.columns]


def drop_total_rows(df):
    """Same rule as the notebook: exclude rows that summarise 'Total' to avoid double counting."""
    return df[df["Type of School"] != "Total"].copy()


def is_national(df):
    """Rows that hold the country-wide aggregate (e.g. 'Philippines')."""
    if "Geolocation" in df.columns:
        return df["Geolocation"].str.lower().isin(["philippines", "national", "nation"])
    return pd.Series(False, index=df.index)


def prepare(df, exclude_national=False):
    out = drop_total_rows(normalise(df))
    if exclude_national:
        out = out[~is_national(out)]
    return out.reset_index(drop=True)


def region_lookup(df):
    """Geolocation_Code -> readable region name."""
    if "Geolocation" in df.columns:
        m = df[["Geolocation_Code", "Geolocation"]].drop_duplicates().set_index("Geolocation_Code")["Geolocation"]
        return m.to_dict()
    return {c: f"Region {c}" for c in df["Geolocation_Code"].unique()}


def info_table(df):
    return pd.DataFrame({
        "Column": df.columns,
        "Data type": [str(t) for t in df.dtypes],
        "Non-null": df.notna().sum().values,
        "Missing": df.isna().sum().values,
        "Unique values": df.nunique().values,
    })
