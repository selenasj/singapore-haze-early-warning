# Methodology notes

## Prediction time and target

Each candidate row represents information available at 06:00 Singapore time. The binary target is one only when the maximum national 24-hour PSI in `(06:00, next-day 06:00]` reaches at least 101. Requiring all 24 future hourly observations prevents a partial future window from being treated as a complete label.

Target-side fields are retained only for checking the label. They are forbidden as model features.

## Quality checks

The public utilities check:

1. required fields;
2. valid and unique ISO timestamps;
3. exact 06:00 alignment;
4. binary targets and warnings;
5. probability bounds;
6. non-negative PSI; and
7. explicit exclusion of target and future PSI fields from the feature list.

The original academic work also used checks across shared PSI, hotspot, and weather sources. Those raw datasets and team pipeline are not redistributed here.

## Season-held-out evaluation

Random row splits can mix days from the same haze season across training and test sets. This repository therefore exposes leave-one-season-out folds: one complete season is held out at a time.

The optional XGBoost script uses a small fixed configuration and a 0.5 warning threshold so that the public demonstration stays readable. It does not recreate the team's nested tuning protocol or claim identical results.

## Rare-event interpretation

Episode coverage and cutoff recall answer different questions. Several positive cutoff mornings can belong to one haze episode; episode coverage counts the episode once. False-alert rate uses eligible negative mornings as its denominator. Average precision evaluates ranking under class imbalance and should not be reported as accuracy.

The reviewed team comparison showed no early-warning advantage for the XGBoost candidate over the simpler benchmark. This is a useful model-selection result: added complexity should be rejected when it does not improve the decision-relevant measures.
