"""
TOOL 1 - Laboratory reference-range calculator (Python + Pandas, no LLM).

Rule from the brief: flag values outside the SUPPLIED reference ranges.
  * If the user typed low/high for a test -> we use them.
  * Otherwise we use our local table data/reference_ranges.csv.
Pure Python = 100% reproducible, so we can measure "lab flag accuracy".
"""
from pathlib import Path

import pandas as pd

REF_PATH = Path(__file__).resolve().parent.parent / "data" / "reference_ranges.csv"
LAB_COLUMNS = ["test", "value", "unit", "low", "high"]


def load_reference_table() -> pd.DataFrame:
    return pd.read_csv(REF_PATH)


def _canonical_name(name: str, ref: pd.DataFrame):
    """'Hb' -> 'Hemoglobin', 'wbc count' -> 'WBC' ..."""
    key = str(name).strip().lower()
    for _, row in ref.iterrows():
        aliases = [row["test"].lower()] + str(row["aliases"]).lower().split("|")
        if key in aliases:
            return row
    return None


def _to_float(x):
    try:
        if x is None or (isinstance(x, str) and x.strip() == ""):
            return None
        value = float(x)
        return None if pd.isna(value) else value
    except (TypeError, ValueError):
        return None


def flag_labs(labs) -> pd.DataFrame:
    """
    labs: DataFrame / list of dicts with columns test, value, [unit, low, high]
    returns: DataFrame with an extra 'status' column: LOW / HIGH / NORMAL / UNKNOWN
    """
    df = pd.DataFrame(labs).copy()
    if df.empty:
        return pd.DataFrame(columns=LAB_COLUMNS + ["status", "range_source"])
    for col in LAB_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[df["test"].astype(str).str.strip() != ""]          # drop empty rows from the UI table

    ref = load_reference_table()
    rows = []
    for _, r in df.iterrows():
        value, low, high = _to_float(r["value"]), _to_float(r["low"]), _to_float(r["high"])
        unit, source = r["unit"], "supplied"
        if low is None or high is None:                        # no range typed -> use local table
            ref_row = _canonical_name(r["test"], ref)
            if ref_row is not None:
                low = ref_row["low"] if low is None else low
                high = ref_row["high"] if high is None else high
                unit = unit if isinstance(unit, str) and unit.strip() else ref_row["unit"]
                source = "local table"
            else:
                source = "none"

        if value is None or low is None or high is None:
            status = "UNKNOWN"
        elif value < low:
            status = "LOW"
        elif value > high:
            status = "HIGH"
        else:
            status = "NORMAL"
        rows.append({"test": str(r["test"]).strip(), "value": value, "unit": unit,
                     "low": low, "high": high, "status": status, "range_source": source})
    return pd.DataFrame(rows)


def abnormal_only(flagged: pd.DataFrame) -> list[dict]:
    return flagged[flagged["status"].isin(["LOW", "HIGH"])].to_dict("records")
