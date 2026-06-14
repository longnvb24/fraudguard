-- schema.sql — Defines the structure of the raw transactions table.
-- Run this once before loading data. The load script also runs it automatically.

DROP TABLE IF EXISTS transactions;

CREATE TABLE transactions (
    trans_date_trans_time  TIMESTAMP,        -- when the transaction happened
    cc_num                 BIGINT,           -- credit card number (big integer)
    merchant               TEXT,             -- merchant name
    category               TEXT,             -- spending category (grocery, gas, ...)
    amt                    NUMERIC(12, 2),   -- transaction amount, 2 decimal places
    first                  TEXT,             -- cardholder first name
    last                   TEXT,             -- cardholder last name
    gender                 CHAR(1),          -- 'M' or 'F'
    street                 TEXT,
    city                   TEXT,
    state                  TEXT,
    zip                    TEXT,             -- TEXT, not INT: zip codes can have leading zeros
    lat                    DOUBLE PRECISION, -- cardholder latitude
    long                   DOUBLE PRECISION, -- cardholder longitude
    city_pop               INTEGER,          -- population of cardholder's city
    job                    TEXT,
    dob                    DATE,             -- date of birth -> used to compute age
    trans_num              TEXT,             -- unique transaction id (hash)
    unix_time              BIGINT,           -- transaction time as unix timestamp
    merch_lat              DOUBLE PRECISION, -- merchant latitude
    merch_long             DOUBLE PRECISION, -- merchant longitude
    is_fraud               SMALLINT          -- target: 1 = fraud, 0 = legit
);

-- Indexes speed up the EDA queries we'll run later.
CREATE INDEX idx_is_fraud   ON transactions (is_fraud);
CREATE INDEX idx_cc_num     ON transactions (cc_num);
CREATE INDEX idx_trans_time ON transactions (trans_date_trans_time);
