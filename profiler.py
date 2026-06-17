"""
profiler.py - inspect an uploaded dataset before validation.

Column roles are detected using two signals: the header name (synonyms) first,
and - when the header is unfamiliar - the actual values in the column. This lets
the platform handle datasets whose headers do not match the expected names.
"""
import re
from datetime import datetime

import pandas as pd

import rules as R


def _norm(text):
    """Lower-case and strip non-alphanumerics for fuzzy header matching."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def detect_by_header(df):
    """Map each role to a column using header-name synonyms."""
    norm_to_actual = {_norm(c): c for c in df.columns}
    mapping = {}
    for role, synonyms in R.COLUMN_SYNONYMS.items():
        found = None
        for syn in synonyms:
            if _norm(syn) in norm_to_actual:
                found = norm_to_actual[_norm(syn)]
                break
        if not found:
            for norm_col, actual in norm_to_actual.items():
                if any(_norm(syn) in norm_col for syn in synonyms):
                    found = actual
                    break
        mapping[role] = found
    return mapping


def _sample(series, n=50):
    values = [str(v).strip() for v in series.tolist() if str(v).strip().lower() not in ("", "nan")]
    return values[:n]


def _frac(values, predicate):
    if not values:
        return 0.0
    return sum(1 for v in values if predicate(v)) / len(values)


def _is_phone(v):
    digits = re.sub(r"\D", "", v)
    return 7 <= len(digits) <= 15 and len(digits) / max(len(v), 1) >= 0.5


def _is_date(v):
    for fmt in R.ALLOWED_DATETIME_FORMATS:
        try:
            datetime.strptime(v, fmt)
            return True
        except ValueError:
            continue
    return False


def _is_float(v):
    try:
        float(v.replace(",", ""))
        return True
    except ValueError:
        return False


def _is_country(v):
    key = v.strip().lower()
    return key in R.COUNTRY_NAME_TO_ISO or (len(key) == 2 and key.upper() in R.DEFAULT_COUNTRY_PHONE_RULES)


def _is_payment(v):
    norm = re.sub(r"[\s\-]+", "_", v.strip().lower())
    return norm in {m.lower() for m in R.ALLOWED_PAYMENT_MODES}


def detect_by_values(df, role, candidates):
    """Score each candidate column for a role by examining its values."""
    best, best_score = None, 0.0
    for col in candidates:
        values = _sample(df[col])
        if not values:
            continue
        if role == "phone":
            score = _frac(values, _is_phone)
        elif role == "datetime":
            score = _frac(values, _is_date)
        elif role == "amount":
            # weight toward columns with decimal points so integer IDs are not picked
            score = _frac(values, _is_float) * (0.5 + 0.5 * _frac(values, lambda v: "." in v))
        elif role == "country":
            score = _frac(values, _is_country)
        elif role == "payment_mode":
            score = _frac(values, _is_payment)
        elif role == "order_id":
            distinct = df[col].nunique() / max(len(df), 1)
            score = distinct if distinct >= 0.9 else 0.0
        else:
            score = 0.0
        if score > best_score:
            best, best_score = col, score
    return best if best_score >= 0.6 else None


def detect_columns(df):
    """Header detection first, then fill any unmapped roles from the values."""
    mapping = detect_by_header(df)
    used = {c for c in mapping.values() if c}
    for role in ["country", "payment_mode", "datetime", "phone", "amount", "order_id"]:
        if mapping.get(role):
            continue
        candidates = [c for c in df.columns if c not in used]
        found = detect_by_values(df, role, candidates)
        if found:
            mapping[role] = found
            used.add(found)
    return mapping


def profile_dataframe(df):
    """Return a profile describing the dataset shape and detected columns."""
    column_map = detect_columns(df)

    null_rates = {
        col: round(float(df[col].isna().mean() + (df[col].astype(str).str.strip() == "").mean()), 3)
        for col in df.columns
    }

    def distinct(role):
        col = column_map.get(role)
        if col and col in df.columns:
            return int(df[col].astype(str).str.strip().nunique())
        return 0

    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns": list(df.columns),
        "null_rates": null_rates,
        "column_map": column_map,
        "distinct_countries": distinct("country"),
        "distinct_payment_modes": distinct("payment_mode"),
    }
