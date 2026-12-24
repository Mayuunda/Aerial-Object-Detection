# Day 1 Calibration Summary

- Model: YOLO11n
- Image size: 640
- Epochs: 3
- Device: MPS (Apple M5)
- Runtime: 0.166 hours
- Cache behavior: RAM caching was skipped because Ultralytics estimated 11.8 GB needed for safe caching but only 9.6 / 24.0 GB was available
- Validation (`test/`):
  - mAP50: 0.758
  - mAP50-95: 0.466
  - tank mAP50-95: 0.707
  - drone mAP50-95: 0.310
  - people mAP50-95: 0.484
  - soldier mAP50-95: 0.362
- Speed: 1.0 ms inference / image
