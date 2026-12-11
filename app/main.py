
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import pandas as pd
import core


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Vitals IPMS",
    page_icon="🩺",
    layout="wide"
)

core.init_db()

if "user" not in st.session_state:
    st.session_state.user = None


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🩺 Smart Vitals | Intelligent Patient Monitoring System")
st.caption(
    "MedLink Community Health Trust · Educational prototype · Synthetic data only"
)


# --------------------------------------------------
# LOGIN
# --------------------------------------------------

if not st.session_state.user:

    a, b = st.columns(2)

    with a:
        st.subheader("Clinician sign in")

        with st.form("login"):
            username = st.text_input(
                "Username",
                value="clinician"
            )

            password = st.text_input(
                "Password",
                type="password",
                value="Vitals123!"
            )

            login_button = st.form_submit_button(
                "Sign in",
                use_container_width=True
            )

        if login_button:

            user = core.authenticate(username, password)

            if user:
                st.session_state.user = user
                st.rerun()

            else:
                st.error("Invalid login or inactive account")

    with b:
        st.info(
            """
            **Demo accounts**

            Clinician:
            `clinician` / `Vitals123!`

            Admin:
            `admin` / `Admin123!`
            """
        )

    st.stop()


# --------------------------------------------------
# USER SESSION
# --------------------------------------------------

user = st.session_state.user

with st.sidebar:

    st.write(
        f"Signed in: **{user['username']}** ({user['role']})"
    )

    if st.button("Log out"):
        st.session_state.user = None
        st.rerun()

    st.divider()

    st.caption(
        "Synthetic demonstration data only. Not for clinical use."
    )


# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

tabs = st.tabs([
    "Overview",
    "Patients",
    "Live Simulator",
    "Manual Entry",
    "Readings & Trends",
    "Alerts",
    "ML Evaluation",
    "Settings"
])

ps = core.patients(user)


# --------------------------------------------------
# TAB 1: OVERVIEW
# --------------------------------------------------

with tabs[0]:

    st.subheader("Clinical overview")

    readings = core.readings(limit=1000)
    alerts = core.alerts()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Patients", len(ps))
    col2.metric("Readings", len(readings))

    critical_alerts = (
        int((alerts.status == "Critical").sum())
        if len(alerts) else 0
    )

    col3.metric("Critical alerts", critical_alerts)

    high_risk = (
        int((ps.risk == "High").sum())
        if len(ps) else 0
    )

    col4.metric("High-risk patients", high_risk)

    if len(readings):

        chart1, chart2 = st.columns(2)

        with chart1:
            st.write("Latest readings")

            st.dataframe(
                readings.head(10),
                use_container_width=True,
                hide_index=True
            )

        with chart2:
            st.write("Classification distribution")

            st.bar_chart(
                readings.status.value_counts()
            )

    else:
        st.info(
            "No readings yet. Use Manual Entry or the Live Simulator."
        )


# --------------------------------------------------
# TAB 2: PATIENT MANAGEMENT
# --------------------------------------------------

with tabs[1]:

    st.subheader("Patient management")

    st.dataframe(
        ps,
        use_container_width=True,
        hide_index=True
    )

    with st.form("add_patient"):

        st.write("Add patient")

        name = st.text_input("Patient name")

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=110,
            value=40
        )

        risk = st.selectbox(
            "Risk group",
            ["Low", "Medium", "High"]
        )

        clinician = st.text_input(
            "Assigned clinician",
            value=user["username"]
        )

        submitted = st.form_submit_button("Add patient")

        if submitted:

            if name.strip():

                core.add_patient(
                    name.strip(),
                    age,
                    risk,
                    clinician
                )

                st.success("Patient added successfully")
                st.rerun()

            else:
                st.error("Enter a patient name")


# --------------------------------------------------
# TAB 3: LIVE SENSOR SIMULATOR
# --------------------------------------------------

with tabs[2]:

    st.subheader("IoT-style live sensor simulator")

    if len(ps):

        selected_patient = st.selectbox(
            "Patient",
            ps.id.tolist(),
            format_func=lambda i:
                f"{ps.loc[ps.id == i, 'name'].iloc[0]} (ID {i})",
            key="simulator_patient"
        )

        count = st.slider(
            "Number of simulated readings",
            1,
            20,
            5
        )

        if st.button("Generate readings", type="primary"):

            latest_status = None

            for _ in range(count):

                values, result = core.simulate_one(
                    int(selected_patient)
                )

                latest_status = result[0]

            st.success(
                f"Generated {count} reading(s). "
                f"Latest classification: {latest_status}"
            )

            st.dataframe(
                core.readings(int(selected_patient), count),
                use_container_width=True,
                hide_index=True
            )

    else:
        st.warning("Add a patient first.")

    st.caption(
        "The simulator produces synthetic sensor readings, "
        "including occasional abnormal values."
    )


# --------------------------------------------------
# TAB 4: MANUAL VITAL SIGNS ENTRY
# --------------------------------------------------

with tabs[3]:

    st.subheader("Manual Vital Signs Entry")

    st.write(
        "Enter patient measurements manually. "
        "The machine learning model will classify the reading."
    )

    if len(ps):

        with st.form("manual_vitals_form"):

            patient_id = st.selectbox(
                "Select patient",
                ps.id.tolist(),
                format_func=lambda i:
                    f"{ps.loc[ps.id == i, 'name'].iloc[0]} (ID {i})",
                key="manual_patient"
            )

            st.divider()

            st.write("Enter vital signs")

            col1, col2, col3 = st.columns(3)

            with col1:

                heart_rate = st.number_input(
                    "Heart Rate (bpm)",
                    min_value=20.0,
                    max_value=220.0,
                    value=75.0,
                    step=1.0
                )

                spo2 = st.number_input(
                    "SpO₂ (%)",
                    min_value=50.0,
                    max_value=100.0,
                    value=98.0,
                    step=1.0
                )

            with col2:

                systolic_bp = st.number_input(
                    "Systolic BP (mmHg)",
                    min_value=50.0,
                    max_value=250.0,
                    value=120.0,
                    step=1.0
                )

                diastolic_bp = st.number_input(
                    "Diastolic BP (mmHg)",
                    min_value=30.0,
                    max_value=150.0,
                    value=80.0,
                    step=1.0
                )

            with col3:

                temperature = st.number_input(
                    "Temperature (°C)",
                    min_value=30.0,
                    max_value=45.0,
                    value=36.8,
                    step=0.1
                )

                respiratory_rate = st.number_input(
                    "Respiratory Rate (/min)",
                    min_value=4.0,
                    max_value=60.0,
                    value=16.0,
                    step=1.0
                )

            st.divider()

            submitted = st.form_submit_button(
                "Save Vital Signs",
                type="primary",
                use_container_width=True
            )

            if submitted:

                values = [
                    heart_rate,
                    spo2,
                    systolic_bp,
                    diastolic_bp,
                    temperature,
                    respiratory_rate
                ]

                status, result = core.save_reading(
                    int(patient_id),
                    values
                )

                if result == "saved":

                    st.success(
                        f"Vital signs saved successfully. "
                        f"AI classification: {status}"
                    )

                    if status == "Critical":
                        st.error(
                            "CRITICAL ALERT: Abnormal vital signs detected!"
                        )

                    elif status == "Warning":
                        st.warning(
                            "WARNING: Abnormal vital signs detected."
                        )

                    else:
                        st.info(
                            "Normal classification."
                        )

                    st.rerun()

                elif result == "duplicate":

                    st.warning(
                        "Duplicate reading detected. "
                        "Please wait a moment and try again."
                    )

    else:

        st.warning(
            "No patients available. Add a patient before entering vital signs."
        )


# --------------------------------------------------
# TAB 5: READINGS AND TRENDS
# --------------------------------------------------

with tabs[4]:

    st.subheader("Patient history and trends")

    if len(ps):

        patient_id = st.selectbox(
            "Select patient",
            ps.id.tolist(),
            format_func=lambda i:
                f"{ps.loc[ps.id == i, 'name'].iloc[0]} · ID {i}",
            key="history_patient"
        )

        patient_readings = core.readings(
            int(patient_id),
            500
        )

        if len(patient_readings):

            patient_readings = patient_readings.sort_values(
                "created_at"
            )

            st.write("Vital signs trends")

            st.line_chart(
                patient_readings.set_index("created_at")[
                    [
                        "heart_rate",
                        "spo2",
                        "systolic_bp",
                        "temperature"
                    ]
                ]
            )

            st.write("Reading history")

            st.dataframe(
                patient_readings,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No history for this patient yet."
            )

    else:

        st.warning("No patients available.")


# --------------------------------------------------
# TAB 6: ALERTS
# --------------------------------------------------

with tabs[5]:

    st.subheader("Health alerts")

    alerts = core.alerts()

    if len(alerts):

        st.dataframe(
            alerts,
            use_container_width=True,
            hide_index=True
        )

        pending_alerts = alerts[
            alerts.acknowledged == 0
        ]

        if len(pending_alerts):

            alert_id = st.selectbox(
                "Acknowledge alert ID",
                pending_alerts.id.tolist()
            )

            if st.button("Acknowledge selected alert"):

                core.acknowledge(alert_id)

                st.success("Alert acknowledged")
                st.rerun()

    else:

        st.success("No alerts generated.")


# --------------------------------------------------
# TAB 7: MACHINE LEARNING EVALUATION
# --------------------------------------------------

with tabs[6]:

    st.subheader("Machine learning evaluation")

    if st.button(
        "Train / evaluate Random Forest",
        type="primary"
    ):

        with st.spinner(
            "Training on synthetic labelled data..."
        ):

            metrics = core.train_model()

        st.session_state.metrics = metrics

        st.success("Model training completed.")

    metrics = st.session_state.get("metrics")

    if metrics is None:

        if core.MODEL.exists():

            st.info(
                "Model is saved. Press Train / evaluate "
                "to generate evaluation metrics."
            )

        else:

            st.info(
                "Train the model to display evaluation metrics."
            )

    else:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Accuracy",
            f"{metrics['accuracy']:.3f}"
        )

        col2.metric(
            "Precision",
            f"{metrics['precision']:.3f}"
        )

        col3.metric(
            "Recall",
            f"{metrics['recall']:.3f}"
        )

        col4.metric(
            "F1 score",
            f"{metrics['f1']:.3f}"
        )

        st.write(
            "Confusion matrix "
            "(rows = actual; columns = predicted)"
        )

        st.dataframe(
            pd.DataFrame(
                metrics["confusion_matrix"],
                index=metrics["labels"],
                columns=metrics["labels"]
            ),
            use_container_width=True
        )

        st.caption(
            "Metrics are generated from a held-out random test split "
            "of synthetic records. This is an educational prototype."
        )


# --------------------------------------------------
# TAB 8: SETTINGS
# --------------------------------------------------

with tabs[7]:

    st.subheader("Patient-specific alert thresholds")

    if len(ps):

        patient_id = st.selectbox(
            "Select patient",
            ps.id.tolist(),
            format_func=lambda i:
                f"{ps.loc[ps.id == i, 'name'].iloc[0]} · ID {i}",
            key="threshold_patient"
        )

        patient = ps[
            ps.id == patient_id
        ].iloc[0]

        spo2_threshold = st.number_input(
            "SpO₂ warning threshold (%)",
            min_value=70.0,
            max_value=100.0,
            value=float(patient.threshold_spo2)
        )

        heart_rate_threshold = st.number_input(
            "High heart-rate threshold (bpm)",
            min_value=60.0,
            max_value=200.0,
            value=float(patient.threshold_hr_high)
        )

        if st.button("Save thresholds"):

            core.update_threshold(
                patient_id,
                spo2_threshold,
                heart_rate_threshold
            )

            st.success("Thresholds saved successfully.")

    st.divider()

    st.write("**Access control**")

    st.write(
        "Clinicians see only patients assigned to their username. "
        "Administrators can see all patients."
    )

    st.write("**Privacy and security**")

    st.write(
        "All demonstration records are synthetic. "
        "Passwords are stored as SHA-256 hashes. "
        "Use HTTPS and a stronger password-hashing scheme "
        "before any real deployment."
    )
