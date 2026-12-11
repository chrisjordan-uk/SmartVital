from pathlib import Path
import sqlite3
import hashlib
import secrets
import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "smart_vitals.db"
MODEL = ROOT / "models" / "vitals_model.joblib"

FEATURES = [
    "heart_rate",
    "spo2",
    "systolic_bp",
    "diastolic_bp",
    "temperature",
    "respiratory_rate"
]

LABELS = ["Normal", "Warning", "Critical"]


# --------------------------------------------------
# 1. VITAL SIGNS CLASSIFICATION
# --------------------------------------------------

def label_vitals(hr, spo2, sys, dia, temp, rr):
    score = 0

    score += 3 if spo2 < 90 else 2 if spo2 < 94 else 1 if spo2 < 96 else 0
    score += 3 if hr < 40 or hr > 130 else 2 if hr < 50 or hr > 110 else 1 if hr < 60 or hr > 100 else 0
    score += 3 if sys < 90 or sys > 200 else 2 if sys < 100 or sys > 180 else 1 if sys < 110 or sys > 160 else 0
    score += 2 if temp < 35 or temp > 39 else 1 if temp < 36 or temp > 38 else 0
    score += 2 if rr < 8 or rr > 25 else 1 if rr < 10 or rr > 20 else 0

    if score >= 5:
        return "Critical"
    if score >= 2:
        return "Warning"
    return "Normal"


def generate_training_data(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []

    for _ in range(n):
        hr = float(rng.normal(78, 22))
        spo2 = float(rng.normal(97, 3))
        sys = float(rng.normal(122, 24))
        dia = float(rng.normal(79, 15))
        temp = float(rng.normal(36.8, 1.0))
        rr = float(rng.normal(16, 4))

        vals = [
            np.clip(hr, 25, 190),
            np.clip(spo2, 70, 100),
            np.clip(sys, 60, 240),
            np.clip(dia, 35, 150),
            np.clip(temp, 32, 42),
            np.clip(rr, 4, 45)
        ]

        rows.append(vals + [label_vitals(*vals)])

    return pd.DataFrame(rows, columns=FEATURES + ["status"])


def train_model():
    data = generate_training_data()

    X = data[FEATURES]
    y = data["status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=LABELS
        ).tolist(),
        "labels": LABELS
    }

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL)

    return metrics


def get_model():
    if not MODEL.exists():
        train_model()

    return joblib.load(MODEL)


# --------------------------------------------------
# 2. DATABASE
# --------------------------------------------------

def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        DB,
        check_same_thread=False,
        timeout=10
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def init_db():
    with connect() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY,
            username TEXT UNIQUE,
            password TEXT,
            role TEXT,
            active INTEGER DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            age INTEGER,
            risk TEXT,
            clinician TEXT,
            threshold_spo2 REAL DEFAULT 94,
            threshold_hr_high REAL DEFAULT 110
        );

        CREATE TABLE IF NOT EXISTS readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER,
            heart_rate REAL,
            spo2 REAL,
            systolic_bp REAL,
            diastolic_bp REAL,
            temperature REAL,
            respiratory_rate REAL,
            status TEXT,
            created_at TEXT,
            UNIQUE(patient_id, created_at),
            FOREIGN KEY(patient_id) REFERENCES patients(id)
        );

        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER,
            status TEXT,
            message TEXT,
            created_at TEXT,
            acknowledged INTEGER DEFAULT 0,
            FOREIGN KEY(patient_id) REFERENCES patients(id)
        );

        CREATE TABLE IF NOT EXISTS ingestion_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER,
            result TEXT,
            message TEXT,
            created_at TEXT
        );
        """)

        # Migrate older databases safely.
        columns = {
            row["name"]
            for row in c.execute("PRAGMA table_info(patients)").fetchall()
        }

        if "threshold_spo2" not in columns:
            c.execute(
                "ALTER TABLE patients ADD COLUMN threshold_spo2 REAL DEFAULT 94"
            )

        if "threshold_hr_high" not in columns:
            c.execute(
                "ALTER TABLE patients ADD COLUMN threshold_hr_high REAL DEFAULT 110"
            )

        # Keep compatibility with the existing demonstration accounts.
        _create_demo_user(c, "clinician", "Vitals123!", "clinician")
        _create_demo_user(c, "admin", "Admin123!", "admin")

        if c.execute("SELECT COUNT(*) FROM patients").fetchone()[0] == 0:
            c.executemany(
                """
                INSERT INTO patients(name, age, risk, clinician)
                VALUES (?, ?, ?, ?)
                """,
                [
                    ("Alex Morgan", 54, "High", "clinician"),
                    ("Jamie Taylor", 42, "Medium", "clinician"),
                    ("Sam Lee", 29, "Low", "clinician")
                ]
            )


# --------------------------------------------------
# 3. PASSWORD SECURITY
# --------------------------------------------------

def _hash_password(password, salt=None):
    if salt is None:
        salt = secrets.token_hex(16)

    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        200000
    ).hex()

    return f"pbkdf2_sha256${salt}${hashed}"


def _verify_password(password, stored):
    # New password format.
    if stored.startswith("pbkdf2_sha256$"):
        try:
            _, salt, expected = stored.split("$", 2)
            actual = _hash_password(password, salt).split("$", 2)[2]
            return secrets.compare_digest(actual, expected)
        except ValueError:
            return False

    # Backwards compatibility with old SHA-256 accounts.
    old_hash = hashlib.sha256(password.encode()).hexdigest()
    return secrets.compare_digest(old_hash, stored)


def _create_demo_user(connection, username, password, role):
    existing = connection.execute(
        "SELECT password FROM users WHERE username=?",
        (username,)
    ).fetchone()

    if existing is None:
        connection.execute(
            """
            INSERT INTO users(username, password, role)
            VALUES (?, ?, ?)
            """,
            (username, _hash_password(password), role)
        )
    elif not existing["password"].startswith("pbkdf2_sha256$"):
        connection.execute(
            "UPDATE users SET password=? WHERE username=?",
            (_hash_password(password), username)
        )


def authenticate(username, password):
    with connect() as c:
        row = c.execute(
            """
            SELECT * FROM users
            WHERE username=? AND active=1
            """,
            (username,)
        ).fetchone()

        if not row:
            return None

        if not _verify_password(password, row["password"]):
            return None

        # Upgrade older password hashes after successful login.
        if not row["password"].startswith("pbkdf2_sha256$"):
            c.execute(
                "UPDATE users SET password=? WHERE id=?",
                (_hash_password(password), row["id"])
            )

        return dict(row)


# --------------------------------------------------
# 4. PATIENTS
# --------------------------------------------------

def patients(user):
    with connect() as c:
        if user["role"] == "admin":
            rows = c.execute(
                "SELECT * FROM patients ORDER BY id"
            ).fetchall()
        else:
            rows = c.execute(
                """
                SELECT * FROM patients
                WHERE clinician=?
                ORDER BY id
                """,
                (user["username"],)
            ).fetchall()

        return pd.DataFrame([dict(row) for row in rows])


def add_patient(name, age, risk, clinician):
    with connect() as c:
        c.execute(
            """
            INSERT INTO patients(name, age, risk, clinician)
            VALUES (?, ?, ?, ?)
            """,
            (name, int(age), risk, clinician)
        )


def get_patient(patient_id):
    with connect() as c:
        row = c.execute(
            "SELECT * FROM patients WHERE id=?",
            (int(patient_id),)
        ).fetchone()

        return dict(row) if row else None


def update_threshold(patient_id, spo2, hr):
    if not 70 <= float(spo2) <= 100:
        raise ValueError("SpO2 threshold must be between 70 and 100.")

    if not 40 <= float(hr) <= 200:
        raise ValueError("Heart rate threshold must be between 40 and 200.")

    with connect() as c:
        c.execute(
            """
            UPDATE patients
            SET threshold_spo2=?, threshold_hr_high=?
            WHERE id=?
            """,
            (float(spo2), float(hr), int(patient_id))
        )


# --------------------------------------------------
# 5. READING CLASSIFICATION AND STORAGE
# --------------------------------------------------

def validate_reading(values):
    if values is None or len(values) != 6:
        return False, "Exactly six vital sign values are required."

    try:
        numbers = [float(value) for value in values]
    except (TypeError, ValueError):
        return False, "Reading contains missing or non-numeric values."

    if not all(np.isfinite(numbers)):
        return False, "Reading contains invalid numeric values."

    hr, spo2, sys, dia, temp, rr = numbers

    limits = [
        (hr, 20, 250, "Heart rate"),
        (spo2, 50, 100, "SpO2"),
        (sys, 50, 300, "Systolic blood pressure"),
        (dia, 20, 200, "Diastolic blood pressure"),
        (temp, 25, 45, "Temperature"),
        (rr, 2, 60, "Respiratory rate")
    ]

    for value, minimum, maximum, name in limits:
        if not minimum <= value <= maximum:
            return False, f"{name} is outside the accepted sensor range."

    return True, numbers


def classify_reading(patient_id, values):
    model = get_model()

    prediction = str(
        model.predict(
            pd.DataFrame([values], columns=FEATURES)
        )[0]
    )

    patient = get_patient(patient_id)

    if patient:
        if values[1] < patient["threshold_spo2"]:
            prediction = "Critical"

        if values[0] > patient["threshold_hr_high"]:
            prediction = "Critical"

    return prediction


def save_reading(patient_id, values, timestamp=None):
    valid, result = validate_reading(values)

    if not valid:
        return "Invalid", result

    values = result
    timestamp = timestamp or datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )

    try:
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return "Invalid", "Invalid timestamp."

    status = classify_reading(patient_id, values)

    with connect() as c:
        patient = c.execute(
            "SELECT id FROM patients WHERE id=?",
            (int(patient_id),)
        ).fetchone()

        if not patient:
            return "Invalid", "Patient does not exist."

        exists = c.execute(
            """
            SELECT id FROM readings
            WHERE patient_id=? AND created_at=?
            """,
            (int(patient_id), timestamp)
        ).fetchone()

        if exists:
            return status, "duplicate"

        c.execute(
            """
            INSERT INTO readings(
                patient_id, heart_rate, spo2, systolic_bp,
                diastolic_bp, temperature, respiratory_rate,
                status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (int(patient_id), *values, status, timestamp)
        )

        if status == "Critical":
            message = (
                f"Critical vitals: HR {values[0]}, "
                f"SpO2 {values[1]}%, "
                f"BP {values[2]}/{values[3]}"
            )

            c.execute(
                """
                INSERT INTO alerts(patient_id, status, message, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (int(patient_id), status, message, timestamp)
            )

    return status, "saved"


# --------------------------------------------------
# 6. IOT INGESTION
# --------------------------------------------------

def log_ingestion(patient_id, result, message):
    with connect() as c:
        c.execute(
            """
            INSERT INTO ingestion_logs(
                patient_id, result, message, created_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                patient_id,
                result,
                str(message),
                datetime.now(timezone.utc).isoformat(timespec="seconds")
            )
        )


def ingest_reading(patient_id, values, timestamp=None):
    """
    Processes an incoming simulated IoT sensor message.

    Handles:
    - Missing values
    - Invalid sensor values
    - Delayed readings
    - Duplicate messages
    """

    if values is None or len(values) != 6:
        log_ingestion(patient_id, "missing", "Missing vital sign values.")
        return "Invalid", "missing"

    if timestamp is not None:
        try:
            reading_time = datetime.fromisoformat(
                timestamp.replace("Z", "+00:00")
            )

            if reading_time.tzinfo is None:
                reading_time = reading_time.replace(tzinfo=timezone.utc)

            age = (
                datetime.now(timezone.utc) - reading_time.astimezone(timezone.utc)
            )

            if age > timedelta(minutes=5):
                log_ingestion(
                    patient_id,
                    "delayed",
                    "Reading arrived more than five minutes late."
                )
                return "Delayed", "delayed"

            if age < timedelta(minutes=-1):
                log_ingestion(
                    patient_id,
                    "invalid",
                    "Reading timestamp is in the future."
                )
                return "Invalid", "future_timestamp"

        except (ValueError, AttributeError):
            log_ingestion(patient_id, "invalid", "Invalid timestamp.")
            return "Invalid", "invalid_timestamp"

    valid, result = validate_reading(values)

    if not valid:
        log_ingestion(patient_id, "invalid", result)
        return "Invalid", "invalid"

    status, outcome = save_reading(
        patient_id,
        result,
        timestamp=timestamp
    )

    log_ingestion(patient_id, outcome, f"Reading result: {status}")

    return status, outcome


def get_ingestion_logs(limit=100):
    with connect() as c:
        return pd.read_sql_query(
            """
            SELECT * FROM ingestion_logs
            ORDER BY id DESC LIMIT ?
            """,
            c,
            params=(int(limit),)
        )


# --------------------------------------------------
# 7. SIMULATED SENSOR
# --------------------------------------------------

def simulate_one(patient_id):
    values = [
        random.gauss(78, 15),
        random.gauss(97, 2),
        random.gauss(122, 18),
        random.gauss(80, 12),
        random.gauss(36.8, 0.5),
        random.gauss(16, 3)
    ]

    values = [round(float(value), 1) for value in values]

    # Simulate occasional abnormal sensor readings.
    if random.random() < 0.18:
        index = random.randrange(6)
        values[index] *= random.choice([0.65, 1.4])
        values[index] = round(float(values[index]), 1)

    return values, save_reading(patient_id, values)


def simulate_iot_event(patient_id, event_type="normal"):
    """
    Test helper for different IoT conditions.
    """

    values = [78, 97, 122, 80, 36.8, 16]

    if event_type == "missing":
        return ingest_reading(patient_id, None)

    if event_type == "abnormal":
        values = [145, 85, 210, 120, 39.5, 30]

    if event_type == "invalid":
        values = [78, 150, 122, 80, 36.8, 16]

    if event_type == "delayed":
        old_timestamp = (
            datetime.now(timezone.utc) - timedelta(minutes=10)
        ).isoformat(timespec="seconds")

        return ingest_reading(
            patient_id,
            values,
            timestamp=old_timestamp
        )

    if event_type == "duplicate":
        timestamp = datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )

        first = ingest_reading(patient_id, values, timestamp)
        second = ingest_reading(patient_id, values, timestamp)

        return first, second

    return ingest_reading(patient_id, values)


# --------------------------------------------------
# 8. READINGS AND ALERTS
# --------------------------------------------------

def readings(patient_id=None, limit=500):
    with connect() as c:
        query = """
            SELECT r.*, p.name AS patient_name
            FROM readings r
            JOIN patients p ON p.id = r.patient_id
        """

        args = []

        if patient_id is not None:
            query += " WHERE r.patient_id=?"
            args.append(int(patient_id))

        query += " ORDER BY r.id DESC LIMIT ?"
        args.append(int(limit))

        return pd.read_sql_query(query, c, params=args)


def alerts(user=None):
    with connect() as c:
        query = """
            SELECT a.*, p.name AS patient_name
            FROM alerts a
            JOIN patients p ON p.id = a.patient_id
        """

        args = []

        if user and user.get("role") != "admin":
            query += " WHERE p.clinician=?"
            args.append(user["username"])

        query += " ORDER BY a.id DESC"

        return pd.read_sql_query(query, c, params=args)


def acknowledge(alert_id):
    with connect() as c:
        c.execute(
            "UPDATE alerts SET acknowledged=1 WHERE id=?",
            (int(alert_id),)
        )


# --------------------------------------------------
# 9. USER ACCESS
# --------------------------------------------------

def get_users():
    with connect() as c:
        return pd.read_sql_query(
            """
            SELECT id, username, role, active
            FROM users
            ORDER BY username
            """,
            c
        )


def set_user_active(user_id, active):
    with connect() as c:
        c.execute(
            "UPDATE users SET active=? WHERE id=?",
            (1 if active else 0, int(user_id))
        )


# --------------------------------------------------
# 10. MODEL EVALUATION
# --------------------------------------------------

def evaluate_model():
    data = generate_training_data()

    X = data[FEATURES]
    y = data["status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=LABELS
        ).tolist(),
        "labels": LABELS
    }
