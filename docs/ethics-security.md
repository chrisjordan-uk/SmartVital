# Ethics, security, privacy and sustainability

- **Safety:** False negatives could delay care; false positives can cause alarm fatigue. A clinician must make all decisions. The prototype must never be used for real diagnosis or treatment.
- **Bias and fairness:** Synthetic data may not represent age, sex, disability, ethnicity or comorbidities. Performance may differ across groups; subgroup testing is required before deployment.
- **Privacy:** Use synthetic data only. A real deployment would require a lawful basis, data minimisation, retention limits, access logging, encryption, a DPIA and appropriate processor/controller agreements under UK GDPR and the Data Protection Act 2018.
- **Security:** Role-based access is demonstrated. Production needs HTTPS, secure password hashing (Argon2/bcrypt), secrets management, encrypted backups, audit logging, patching and penetration testing.
- **Societal impact:** Remote monitoring may improve access but can exclude people without reliable connectivity or digital skills. Provide accessible alternatives and human oversight.
- **Sustainability:** Small models and local processing can reduce network and compute demand. Measure energy use before making quantitative claims; avoid unnecessary retraining and retain only necessary readings.
