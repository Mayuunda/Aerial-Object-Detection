# Failure Analysis — YOLO11s @ 640

## Test-set headline metrics

- **Precision:** 0.665
- **Recall:** 0.588
- **mAP50:** 0.574
- **mAP50-95:** 0.313

## Per-class breakdown

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| tank | 235 | 498 | 0.739 | 0.572 | 0.598 | 0.306 |
| drone | 135 | 144 | 0.752 | 0.576 | 0.560 | 0.221 |
| people | 249 | 297 | 0.770 | 0.906 | 0.891 | 0.624 |
| soldier | 54 | 154 | 0.400 | 0.299 | 0.248 | 0.101 |

## What is failing

1. **Soldier is the weakest class by far.**
   - Lowest recall and lowest mAP in the model.
   - The confusion matrix shows many soldier instances falling into **background** or being confused with **tank/people**.
   - This is the main bottleneck to raise overall performance.
   - The test split still has 154 soldier instances, so the issue is not only scarcity; it is also label ambiguity and harder visual structure.

2. **Drone is the next weakest.**
   - Drones are detected reasonably well when large and centered.
   - Small distant drones and sky-background drones are missed more often.
   - The error pattern suggests a small-object problem more than a class-definition problem.

3. **Soldier vs. people is semantically fuzzy.**
   - Some misses are not purely visual failures; the class boundary is ambiguous in the dataset.
   - That makes `soldier` harder than `people` even before considering object scale or occlusion.

4. **Tank is middling, but still unstable in crowded scenes.**
   - Often works on isolated tanks.
   - Confusion appears when tanks are partially occluded or appear with soldiers / other vehicles.

5. **People is the strongest class.**
   - The baseline found 90.6% of labeled people in the test split.

## Confusion-matrix takeaways

- **True tank** is mostly correct, but some samples are confused as **drone** or **soldier**, and some are missed as background.
- **True drone** has a noticeable background miss rate and some tank/people confusion.
- **True people** is mostly correct.
- **True soldier** is the hardest: roughly one third becomes background, and the rest is split across tank/people/soldier confusion.

## Visual patterns from the saved predictions

Observed examples in `runs/detect/val-2/val_batch*_pred.jpg` show:

- large, centered drones are detected confidently
- tiny or far drones are missed more often
- people in clear view are detected very well
- soldiers near vehicles or in clutter are much harder
- some tank scenes have extra low-confidence false positives on nearby objects

## Follow-up

The 896-pixel model combines `people` and `soldier` into a single class. The [final report](FINAL_REPORT.md) compares the two runs and describes the limits of this comparison.
