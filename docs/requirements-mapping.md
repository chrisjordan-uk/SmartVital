# Smart Vitals IPMS - Requirements Mapping

| Requirement | Implementation | Evidence |
|---|---|---|
| R1 | Patients grouped into Low, Medium and High risk | Patients tab |
| R2 | Simulated IoT sensor generates repeated readings | Live Simulator |
| R3 | Random Forest classifies Normal, Warning and Critical | ML Evaluation |
| R4 | Critical readings generate timestamped alerts | Alerts tab |
| R5 | Login with clinician and administrator roles | Login and patient filtering |
| R6 | Readings and alerts stored in SQLite | Readings and Trends |
| R7 | Synthetic data only; no real patient information | Data and ethics documentation |
| R8 | Vital sign history displayed through dashboard charts | Readings and Trends |
| R9 | Missing, delayed, duplicate and invalid readings handled by ingestion functions | IoT ingestion tests |
| R10 | Individual SpO2 and heart-rate thresholds affect critical classification | Settings and threshold tests |
| R11 | Docker and Docker Compose provide containerised deployment | Dockerfile and docker-compose.yml |

## Known limitations

- The sensor feed is simulated rather than connected to physical IoT hardware.
- The prototype uses a single application rather than separate REST microservices.
- SQLite is used for demonstration and is not a production clinical database.
- The model is trained on synthetic data and has not been clinically validated.
- Labels are generated using threshold rules, meaning the model learns those rules.
- Model evaluation uses a random train/test split, not an independent patient-level split.
- The prototype is not a medical device and must not be used for clinical decisions.
