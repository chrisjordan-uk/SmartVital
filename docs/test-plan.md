# Test plan
| Test | Action | Expected result |
|---|---|---|
| T1 | Submit normal synthetic vitals | Normal or Warning prediction; reading saved |
| T2 | Submit extreme vitals | Critical prediction and alert row created |
| T3 | Sign in with wrong password | Access denied |
| T4 | Sign in as clinician | Only assigned patients displayed |
| T5 | Sign in as admin | All patients displayed |
| T6 | Generate repeated simulator readings | New timestamped records stored |
| T7 | Review history | Patient readings and chart displayed |
| T8 | Save patient thresholds | Threshold values persist in SQLite |
| T9 | Train model | Accuracy, precision, recall, F1 and confusion matrix produced |
| T10 | Run pytest | Automated unit tests pass |

Run `pytest -q`. Capture screenshots of each UI tab and test output for the report. The current automated tests cover labels, synthetic data generation and model training; remaining tests require manual verification.
