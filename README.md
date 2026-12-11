# Smart Vitals IPMS — CMS22301
 
Educational intelligent patient monitoring prototype for MedLink Community Health Trust. Synthetic data only; not a medical device.
 
## Run locally (Python 3.11 recommended)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/main.py
```
Open http://localhost:8501
 
Demo accounts: `clinician` / `Vitals123!`; administrator: `admin` / `Admin123!`.
 
## Docker
```bash
docker compose up --build
```
Open http://localhost:8501
 
## Tests
```bash
pytest -q
```
 
## Architecture
Sensor simulator → ingestion/classification service (`app/core.py`) → SQLite history and alert store → Streamlit clinician dashboard. Model: Random Forest trained on synthetic labelled vital signs. Model file is generated in `models/` on first use.
 
## Limitations
This is an academic prototype, not clinical software. The labels are generated from transparent threshold rules, so the model learns those rules. Evaluation uses synthetic data and a held-out random split; formal evaluation should split by patient. SQLite and SHA-256 password hashing are demonstration choices, not production security. Threshold settings are stored per patient; clinical escalation workflows and real MQTT/cloud deployment are not implemented.
 
## AI and resources declaration
This project was designed, built and tested by me, Kristiyan Yordanov.
 
I used AI tools as a support tool during development: to suggest an initial code structure, to help me understand and fix errors while debugging, and to review the wording of the documentation. I also relied on the official online documentation for Streamlit, scikit-learn, pandas, SQLite and Docker.
 
I reviewed, tested and adapted all of the code, ran the automated tests myself, and I understand and can explain how every part of the system works. The design decisions, the evaluation of the model and the limitations described are my own.
 