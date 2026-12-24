# Aerial Object Detection

The four-class YOLO11s model achieved a test mAP50–95 of **0.313** at 640 pixels. The three-class model reached **0.360** at 896 pixels after combining the `people` and `soldier` labels. The two runs used different resolutions and class definitions, so the comparison cannot isolate the effect of either change.

## Dataset

The local dataset contains **6,989 images** and **15,957 labeled boxes**. Each image has a matching label file. No identical images appeared across splits.

| Split | Images | Labels | Boxes |
|---|---:|---:|---:|
| Train | 4,923 | 4,923 | 12,569 |
| Validation | 1,399 | 1,399 | 2,295 |
| Test | 667 | 667 | 1,093 |

The source configuration used a Colab path and named the validation directory `valid`. The project configs use the local dataset and its `Val` directory. The [dataset summary](day1_eda.txt) lists the class counts and resolutions.

## Training runs

### 1) Baseline 4-class model

- Model: YOLO11s
- Image size: 640
- Epochs: 50
- Checkpoint: `runs/yolo11s_640-2/weights/best.pt`

#### Test metrics

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| tank | 0.739 | 0.572 | 0.598 | 0.306 |
| drone | 0.752 | 0.576 | 0.560 | 0.221 |
| people | 0.770 | 0.906 | 0.891 | 0.624 |
| soldier | 0.400 | 0.299 | 0.248 | 0.101 |
| **all** | **0.665** | **0.588** | **0.574** | **0.313** |

### 2) High-resolution 3-class merged model

To reduce the `people` / `soldier` ambiguity, we merged those labels into `military_personnel`.

- Model: YOLO11s
- Image size: 896
- Epochs: 20
- Checkpoint: `runs/detect/runs/yolo11s_896_3class_ft/weights/best.pt`

#### Test metrics

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| tank | 0.761 | 0.616 | 0.639 | 0.339 |
| drone | 0.856 | 0.538 | 0.609 | 0.262 |
| military_personnel | 0.702 | 0.701 | 0.727 | 0.478 |
| **all** | **0.773** | **0.618** | **0.658** | **0.360** |

## Failure analysis

The baseline missed most soldiers in the test set. Recall was 0.299 for `soldier` and 0.906 for `people`. The [confusion matrix review](failure_analysis.md) found that the model missed some soldiers entirely and confused others with tanks or people. The model also struggled with small, distant drones.

The merged model uses the label `military_personnel` for both people and soldiers. This label alone says nothing about a person's role. The baseline preserves the distinction but has low precision and recall for soldiers.

## Strike data

The [strike summary](day1_intel_summary.txt) covers 4,224 rows in `missile_attacks_daily.csv`. The records list 148,738 launches and 116,536 destroyed munitions, a ratio of **78.3%**. Shahed-136/131 accounted for 83% of reported launches.

The `drone` images mostly show small quadcopters. The test scores apply to this image dataset. The strike records contain missing values and combined model names, which limit comparisons across individual systems.

## Export and benchmark

The [benchmark](export_benchmark.md) measured the merged model on the test split.

| Backend | Precision | Recall | mAP50 | mAP50-95 | Inference ms | FPS | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch/MPS | 0.773 | 0.618 | 0.658 | 0.360 | 1.79 | 558.83 | 18.3 |
| ONNX/CPU | 0.769 | 0.602 | 0.643 | 0.360 | 63.96 | 15.63 | 36.3 |

CoreML conversion failed with `TypeError: only 0-dimensional arrays can be converted to Python scalars`. The ONNX export completed and matched the PyTorch model's reported mAP50–95 to three decimal places.

## Demo

The [web app](../web/) defaults to the merged model. Select the baseline to compare its predictions on the same image. The [setup instructions](../README.md) list both checkpoints.

The [calibration run](day1_calibration.md) used YOLO11n for three epochs and preceded these two runs.
