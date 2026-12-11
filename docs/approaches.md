# Critical comparison of approaches

## Approach A: rule-based early warning score
A transparent rules engine maps vital-sign ranges to Normal, Warning or Critical. Advantages: fast, explainable, easy to audit and works without a training dataset. Disadvantages: rigid thresholds, limited ability to model interactions, and requires expert validation.

## Approach B: supervised Random Forest (selected)
A Random Forest learns patterns from labelled synthetic observations and predicts one of three classes. Advantages: captures non-linear interactions, handles mixed ranges, and provides feature importance. Disadvantages: less transparent than rules, can reproduce bias in labels, needs representative data and monitoring.

## Decision
Use Random Forest for the required trained classification, with explicit threshold/rule logic retained as a transparent safety baseline. This is an educational prototype, not a clinical decision-maker. Labels are rule-generated, so the model largely learns the labelling rule; this is a key validity limitation.
