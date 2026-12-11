import pytest

from app import core


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "DB", tmp_path / "test.db")
    monkeypatch.setattr(
        core, "MODEL",
        tmp_path / "models" / "model.joblib"
    )

    core.init_db()

    return core


def test_labels():
    assert core.label_vitals(78, 98, 120, 80, 36.8, 16) == "Normal"
    assert core.label_vitals(145, 85, 210, 120, 39.5, 30) == "Critical"


def test_training_data():
    data = core.generate_training_data(100)

    assert len(data) == 100
    assert "status" in data.columns
    assert set(data["status"]).issubset(
        {"Normal", "Warning", "Critical"}
    )


def test_model_trains(database):
    metrics = database.train_model()

    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["f1"] <= 1
    assert len(metrics["confusion_matrix"]) == 3


def test_login(database):
    user = database.authenticate("clinician", "Vitals123!")

    assert user is not None
    assert user["role"] == "clinician"

    assert database.authenticate("clinician", "wrong") is None


def test_patient_access(database):
    user = database.authenticate("clinician", "Vitals123!")
    patients = database.patients(user)

    assert len(patients) == 3


def test_normal_reading_saved(database):
    status, result = database.save_reading(
        1, [78, 98, 120, 80, 36.8, 16]
    )

    assert result == "saved"
    assert status in ["Normal", "Warning", "Critical"]


def test_critical_reading_creates_alert(database):
    status, result = database.save_reading(
        1, [145, 85, 210, 120, 39.5, 30]
    )

    assert status == "Critical"
    assert result == "saved"

    alerts = database.alerts()

    assert len(alerts) >= 1


def test_invalid_reading_rejected(database):
    status, result = database.save_reading(
        1, [78, 150, 120, 80, 36.8, 16]
    )

    assert status == "Invalid"


def test_missing_reading(database):
    status, result = database.ingest_reading(1, None)

    assert result == "missing"


def test_delayed_reading(database):
    from datetime import datetime, timedelta, timezone

    old_timestamp = (
        datetime.now(timezone.utc) - timedelta(minutes=10)
    ).isoformat()

    status, result = database.ingest_reading(
        1,
        [78, 97, 122, 80, 36.8, 16],
        old_timestamp
    )

    assert status == "Delayed"
    assert result == "delayed"


def test_duplicate_reading(database):
    from datetime import datetime, timezone

    timestamp = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )

    values = [78, 97, 122, 80, 36.8, 16]

    first = database.ingest_reading(1, values, timestamp)
    second = database.ingest_reading(1, values, timestamp)

    assert first[1] == "saved"
    assert second[1] == "duplicate"


def test_thresholds(database):
    database.update_threshold(1, 95, 100)

    patient = database.get_patient(1)

    assert patient["threshold_spo2"] == 95
    assert patient["threshold_hr_high"] == 100


def test_threshold_triggers_critical_alert(database):
    database.update_threshold(1, 95, 100)

    status, result = database.save_reading(
        1, [105, 97, 120, 80, 36.8, 16]
    )

    assert status == "Critical"
    assert result == "saved"


def test_acknowledge_alert(database):
    database.save_reading(
        1, [145, 85, 210, 120, 39.5, 30]
    )

    alert_id = int(database.alerts().iloc[0]["id"])

    database.acknowledge(alert_id)

    updated = database.alerts()

    assert int(updated.iloc[0]["acknowledged"]) == 1
