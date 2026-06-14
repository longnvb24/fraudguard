"""load_data.py — Load the Sparkov CSV files into PostgreSQL.

Why this approach:
- We read the CSV in CHUNKS so we never hold all 1.85M rows in memory at once
  (kind to laptops with limited RAM).
- We use PostgreSQL's COPY command (via psycopg2) which is far faster than
  inserting rows one by one — the right tool for bulk loading.

Usage:
    python src/load_data.py
"""
import io
import os
import sys

import pandas as pd
from sqlalchemy import text

# Make 'src' importable whether you run from project root or src/
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from db import get_engine, get_connection_url

# The exact columns our table expects, in order (matches sql/schema.sql)
TABLE_COLUMNS = [
    "trans_date_trans_time", "cc_num", "merchant", "category", "amt",
    "first", "last", "gender", "street", "city", "state", "zip",
    "lat", "long", "city_pop", "job", "dob", "trans_num", "unix_time",
    "merch_lat", "merch_long", "is_fraud",
]

CHUNK_SIZE = 100_000  # rows per chunk


def create_schema(engine):
    """Create the transactions table by running sql/schema.sql."""
    schema_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sql", "schema.sql",
    )
    with open(schema_path, "r") as f:
        schema_sql = f.read()
    with engine.begin() as conn:
        conn.execute(text(schema_sql))
    print("Schema created (table 'transactions' is ready).")


def copy_chunk(raw_conn, df_chunk):
    """COPY one DataFrame chunk into the transactions table."""
    buffer = io.StringIO()
    # Write chunk to an in-memory CSV buffer (no header, tab-separated)
    df_chunk.to_csv(buffer, index=False, header=False, sep="\t", na_rep="\\N")
    buffer.seek(0)

    cursor = raw_conn.cursor()
    cursor.copy_expert(
        f"COPY transactions ({', '.join(TABLE_COLUMNS)}) "
        f"FROM STDIN WITH (FORMAT csv, DELIMITER E'\\t', NULL '\\N')",
        buffer,
    )
    cursor.close()


def load_csv(csv_path, engine):
    """Stream a CSV file into PostgreSQL chunk by chunk."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    print(f"Loading {csv_path} ...")
    total = 0
    raw_conn = engine.raw_connection()
    try:
        # index_col=0 drops the unnamed index column the Sparkov CSVs include
        for chunk in pd.read_csv(csv_path, index_col=0, chunksize=CHUNK_SIZE):
            chunk = chunk[TABLE_COLUMNS]  # keep only expected columns, in order
            copy_chunk(raw_conn, chunk)
            total += len(chunk)
            print(f"  ... {total:,} rows loaded")
        raw_conn.commit()
    finally:
        raw_conn.close()
    print(f"Finished {csv_path}: {total:,} rows.\n")
    return total


def main():
    engine = get_engine()
    create_schema(engine)

    train_csv = os.getenv("TRAIN_CSV", "data/fraudTrain.csv")
    test_csv = os.getenv("TEST_CSV", "data/fraudTest.csv")

    n_train = load_csv(train_csv, engine)
    n_test = load_csv(test_csv, engine)

    # Verify what landed in the database
    with engine.connect() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM transactions")).scalar()
        frauds = conn.execute(
            text("SELECT COUNT(*) FROM transactions WHERE is_fraud = 1")
        ).scalar()

    print("=" * 50)
    print(f"Train rows loaded: {n_train:,}")
    print(f"Test rows loaded:  {n_test:,}")
    print(f"Total in database: {total:,}")
    print(f"Fraud cases:       {frauds:,} ({frauds / total * 100:.3f}%)")
    print("=" * 50)


if __name__ == "__main__":
    main()
