# Day 2 - Sensor Data Analysis and Visualization

## Dataset Validation

- Total observations: 7409
- Initial invalid timestamps: 863
- Root cause: Additional quotation marks in timestamp strings
- Valid timestamps after correction: 7409
- Timestamp conversion success: 100%
- Median measurement interval: 1.005 seconds
- Recording gaps exceeding 60 seconds after correction: 1

## Fault Distribution

- Normal observations: 6837
- Fault observations: 518
- Incomplete observations: 54
- Fault class proportion: 7.04%

## Joint 0 Sensor Analysis

### Mean Absolute Motor Current

- Normal: 0.378903 A
- Fault: 0.256222 A
- Approximate reduction: 32.4%

### Mean Absolute Joint Speed

- Normal: 0.073659 degrees/second
- Fault: 0.039809 degrees/second
- Approximate reduction: 46%

## Engineering Conclusion

Joint 0 current and speed distributions differ between recorded
normal and fault operating conditions.

However, the distributions overlap, and these differences do
not establish causation or early fault prediction capability.

Multi-sensor analysis will be investigated in the next stage.

## Dataset Reference

https://doi.org/10.24432/C5J891

## Research Reference

https://doi.org/10.1007/978-3-031-63851-0_6