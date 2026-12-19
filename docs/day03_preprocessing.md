# Day 3 - Data Preprocessing and Feature Engineering

## Data Preprocessing

- Original observations: 7409
- Complete observations: 7355
- Excluded incomplete observations: 54
- Original sensor features: 19

## Feature Engineering

- Original sensor features: 19
- Absolute magnitude features: 13
- Rolling mean features: 13
- Rolling standard deviation features: 13
- Total engineered features: 58
- Rolling window size: 5 observations
- Continuous segments: 325

## Final Feature Dataset

- Total observations: 6083
- Excluded incomplete windows: 1272
- Normal observations: 5639
- Fault observations: 444
- Missing feature values: 0

## Data Splitting Strategy

Recording Block 1:
- First 80% of operation cycles: training
- Remaining 20% of operation cycles: validation

Recording Block 2:
- Entire later recording reserved for final testing
- Total testing observations: 3732

## Automated Validation

- No overlapping training and validation cycles
- Chronological separation verified
- Both classes present in every dataset
- Total observation count preserved

## Limitations

The initial preprocessing strategy excludes incomplete
observations and incomplete rolling windows.

Rolling-window parameters are preliminary engineering choices.
Their impact will be evaluated during model development.