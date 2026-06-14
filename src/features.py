"""features.py — Feature engineering for fraud detection.

This is a REUSABLE module, not buried in a notebook, for one important reason:
the API in Phase 4 must compute features EXACTLY the same way as during training.
If training and serving compute features differently ("training-serving skew"),
the model sees inputs it was never trained on and silently makes bad predictions.
By centralizing the logic here, both the notebook and the API call the same code.

Two groups of features:
  1. Per-row features  — computed from a single transaction (distance, age, hour).
  2. Behavioral features — computed from a card's HISTORY (velocity, amount z-score).
     These are LEAK-FREE: each row only uses transactions that happened BEFORE it.
"""
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# 1. PER-ROW FEATURES (safe — depend only on the current transaction)
# ----------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two lat/long points (vectorized).

    Fraud signal: a transaction physically far from the cardholder's home is
    more suspicious. This turns 4 raw columns into 1 powerful feature.
    """
    R = 6371.0  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def add_per_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add distance, age, and time-of-day features. Order-independent."""
    df = df.copy()

    # Make sure datetime columns are real datetimes
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])

    # Distance from cardholder home to merchant
    df["distance_km"] = haversine_km(
        df["lat"], df["long"], df["merch_lat"], df["merch_long"]
    )

    # Age (in years) at the time of the transaction
    df["age"] = (
        (df["trans_date_trans_time"] - df["dob"]).dt.days / 365.25
    ).round(1)

    # Time-of-day signals — fraud often clusters at unusual hours
    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["day_of_week"] = df["trans_date_trans_time"].dt.dayofweek  # 0=Mon
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_night"] = df["hour"].between(0, 5).astype(int)  # midnight–5am

    return df


# ----------------------------------------------------------------------------
# 2. BEHAVIORAL FEATURES (leak-free — only use each card's PAST transactions)
# ----------------------------------------------------------------------------

def add_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-card velocity and spending-pattern features without leakage.

    KEY IDEA: we sort each card's transactions by time, then for every row we
    only look at what came BEFORE it. Using future transactions would leak
    information the model wouldn't have in real life.
    """
    df = df.copy()
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])

    # Sort so "past" is well-defined within each card
    df = df.sort_values(["cc_num", "trans_date_trans_time"]).reset_index(drop=True)

    grp = df.groupby("cc_num", group_keys=False)

    # (a) Seconds since this card's previous transaction (rapid bursts = risky)
    df["secs_since_last_txn"] = (
        grp["trans_date_trans_time"].diff().dt.total_seconds()
    )

    # (b) Card's average amount BEFORE this transaction (expanding, shifted by 1)
    #     shift(1) ensures the current row is excluded -> no leakage.
    past_mean = grp["amt"].apply(lambda s: s.shift(1).expanding().mean())
    past_std = grp["amt"].apply(lambda s: s.shift(1).expanding().std())
    df["amt_vs_card_mean"] = df["amt"] - past_mean
    # z-score: how unusual is this amount vs the card's own history?
    # If past_std is 0 (all past amounts identical) or NaN (too little history),
    # the division yields inf/NaN -> we clean those up below.
    df["amt_zscore"] = (df["amt"] - past_mean) / past_std
    df["amt_zscore"] = df["amt_zscore"].replace([np.inf, -np.inf], np.nan)

    # (c) How many transactions this card made in the previous 24 hours
    def rolling_24h_count(g):
        s = g.set_index("trans_date_trans_time")["amt"]
        # closed='left' excludes the current timestamp -> counts only the past
        return s.rolling("24h", closed="left").count()

    counts = grp.apply(rolling_24h_count).reset_index(level=0, drop=True)
    df["txn_count_24h"] = counts.values

    # First-ever transaction of a card has no history -> fill sensible defaults
    df["secs_since_last_txn"] = df["secs_since_last_txn"].fillna(-1)
    df["amt_vs_card_mean"] = df["amt_vs_card_mean"].fillna(0)
    df["amt_zscore"] = df["amt_zscore"].fillna(0)
    df["txn_count_24h"] = df["txn_count_24h"].fillna(0)

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline: per-row features then behavioral features."""
    df = add_per_row_features(df)
    df = add_behavioral_features(df)
    return df


# Columns the model will actually use (raw IDs/names are dropped)
FEATURE_COLUMNS = [
    "amt", "distance_km", "age", "hour", "day_of_week", "is_weekend",
    "is_night", "secs_since_last_txn", "amt_vs_card_mean", "amt_zscore",
    "txn_count_24h", "category", "gender", "city_pop",
]
