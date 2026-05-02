# ArcheryXpert: AI-Powered Score Detection

**ArcheryXpert** is a cutting-edge computer vision solution designed to modernize archery scoring. By transitioning from manual logging to an automated, high-precision system, it captures and analyzes target face images to detect arrow placements and calculate scores in real-time. This project bridges the gap between traditional sport and modern data analytics, streamlining both high-volume training sessions and professional tournaments.

## Table of Contents
- [1. Project Vision & Scope](#1-project-vision--scope)
- [2. Data Engineering & Methodology](#2-data-engineering--methodology)
- [3. Model Architecture: YOLO26](#3-model-architecture-yolo26)
- [4. Training Hyperparameters & Performance Metrics](#4-training-hyperparameters--performance-metrics)
- [5. Performance Results & Analysis](#5-performance-results--analysis)
- [6. Scoring Logic & Integration Pipeline](#6-scoring-logic--integration-pipeline)

---

## 1. Project Vision & Scope
The core objective is the **automation of the scoring pipeline**. Traditionally, archers must walk to the target and manually record scores, a process prone to human error and fatigue. ArcheryXpert allows users to simply photograph the target; the AI then identifies the arrows and computes their values instantly.

### Target-Agnostic Design
While the MVP (Minimum Viable Product) focuses on **World Archery (WA) outdoor target faces** (122cm and 80cm) using the standard **10-zone scoring system**, the architectural logic is "target-agnostic." By identifying universal structural markers rather than predicting static scores, the system is designed for seamless adaptation to:
- **Indoor Archery:** Triple-spot or 40cm faces.
- **Custom Targets:** Proprietary club or training faces.

---

## 2. Data Engineering & Methodology
A high-performance model is only as good as the data it consumes. The ArcheryXpert dataset was engineered to maintain reliability across extreme lighting conditions, various camera angles, and differing arrow densities.

### Data Sourcing & Curation
We aggregated a raw pool of **3,700 images** from four specialized repositories on Roboflow:
- `archery-skmsa/archery`
- `uni-oidi4/archery`
- `archery-scoring/Archery Scoring`
- `shrutiharshil/DJS Phoenix`

Through a rigorous **filtering phase**, we discarded low-resolution frames, redundant images, and poorly labeled samples. This resulted in a refined set of **250 high-variance images** chosen specifically for the fine-tuning phase.

### Geometric Pre-processing (Segmentation to Detection)
A significant challenge identified during data auditing was a label format mismatch: several classes (notably `arrow_shaft`) were labeled as **polygons (segmentation)** rather than **bounding boxes (detection)**. To maintain consistency without the labor-intensive process of manual re-labeling, we implemented a custom Python script:

> **The Solution:** The script calculates the extreme coordinates of the polygon vertices ($x_{\min}, y_{\min}, x_{\max}, y_{\max}$) to derive the bounding box center ($c_x, c_y$) and dimensions ($w, h$), effectively converting segmentation masks into YOLO-compatible detection labels.

### Augmentation Strategy
To increase model robustness, we applied the following augmentations via Roboflow, expanding our training set to **525 images** (70/20/10 split):
- **Horizontal Flip:** Mirrors the target to handle different approach angles.
- **Brightness (-25% to +25%):** Simulates varying outdoor conditions (overcast vs. direct sun).
- **Blur & Noise:** Mimics low-quality smartphone sensors or slight motion blur during handheld capture.

### Labeling Strategy for Geometric Scoring
- **`arrow_shaft`**: Identifies the arrow body to assist the model in distinguishing arrows from target lines.
- **`arrow_tip`**: The **primary key** for scoring; represents the precise point of impact.
- **`target_center`**: Defines the absolute origin (0,0) in the target's coordinate system.
- **`target_face`**: A 4-point detection identifying target boundaries for **perspective correction**.

> **Dataset Access:** The finalized data is hosted on Roboflow under the **archeryxpert-score-detection**.

### Samples

![Archery target sample](./images/sample.png)

**Class Distribution:**
- arrow_shaft: 2742
- arrow_tip: 2577
- target_center: 519
- target_face: 519

---

## 3. Model Architecture: YOLO26
ArcheryXpert utilizes **YOLO26**, the state-of-the-art standard in the "You Only Look Once" family as of early 2026.

### Architectural Advantages
- **NMS-Free (End-to-End):** Traditional models use Non-Maximum Suppression to filter duplicate boxes, which adds latency. YOLO26 uses a direct prediction method, making it significantly faster for mobile deployment.
- **CPU Optimization:** The **Nano variant (YOLO26n)** is specifically tuned for edge hardware, showing a ~43% speed increase on mobile CPUs compared to YOLO11.
- **MuSGD Optimizer:** By integrating **Muon-style optimization** (initially seen in LLMs), the model achieves more stable convergence, which is vital when training on smaller, specialized datasets.

### Dataset Structure
The model expects a standardized directory structure:
- **/images & /labels:** Paired files where each `.txt` label contains the format: `class_id | cx | cy | w | h`.
- **data.yaml:** Defines the paths and class names: `['arrow_shaft', 'arrow_tip', 'target_center', 'target_face']`.

---

## 4. Training Hyperparameters & Performance Metrics: YOLO26 vs YOLO12

### Fine-Tuning Configuration
```yaml
epochs=100
imgsz=640
batch=16
optimizer='AdamW'
lr0=0.001
lrf=0.01
warmup_epochs=3
weight_decay=0.0005
hsv_h=0.015
hsv_s=0.7
hsv_v=0.4
translate=0.1
scale=0.5
fliplr=0.5
mosaic=1.0
degrees=0.0
dropout=0.1
patience=20
save=True
save_period=10
plots=True
project='archery_yolo26'
name='v1'
exist_ok=True
device=0
workers=2
cache=True
```

#### Core Settings
- **epochs=100**: One epoch = the model sees every training image once. 100 epochs means it sees every image 100 times, getting slightly better each time. With patience=20 it will stop early if it stops improving, so it won't necessarily run all 100.
- **imgsz=640**: Every image gets resized to 640×640 before the model sees it. This is fixed for the entire training run and must match at inference time. 640 is the standard — large enough to see small objects like arrow tips, small enough to run fast.
- **batch=16**: Instead of processing one image at a time, it processes 16 simultaneously. Larger batches = more stable training = faster training. If you get a CUDA out of memory error, reduce this to 8.

#### Optimizer Settings
- **optimizer='AdamW'**: The algorithm that adjusts the model weights after each batch. AdamW is better than the default SGD for small datasets because it adapts the learning rate per parameter automatically. Think of it as a smarter version of gradient descent.
- **lr0=0.001**: Initial learning rate — how big each weight update step is. 0.001 is a standard starting value. Too high and the model overshoots and learns nothing. Too low and training takes forever.
- **lrf=0.01**: Final learning rate as a fraction of lr0. So the learning rate decays from 0.001 down to 0.001 × 0.01 = 0.00001 over training. This is called learning rate scheduling — start with bigger steps to learn fast, finish with tiny steps to fine-tune precisely.
- **warmup_epochs=3**: For the first 3 epochs the learning rate starts near zero and gradually increases to lr0. Without warmup, the first few batches can cause large unstable weight updates that hurt the whole training run. Warmup prevents this.
- **weight_decay=0.0005**: Regularization technique that adds a small penalty for having large weights. This prevents overfitting by discouraging the model from memorizing training images. Think of it as keeping the model general rather than specialized.

#### Augmentation Settings
These are applied randomly to training images every epoch. The model sees a slightly different version of each image every time, which artificially multiplies your dataset and teaches robustness.
- **hsv_h=0.015**: Randomly shifts the hue of the image by up to 1.5%. Teaches the model that slightly different colored arrows and targets are the same thing.
- **hsv_s=0.7**: Randomly changes saturation by up to 70%. This is a large range and is important for you — it simulates everything from vivid outdoor colors to washed-out overcast lighting. The target rings can look very different under different lighting conditions.
- **hsv_v=0.4**: Randomly changes brightness by up to 40%. Handles indoor dim ranges vs bright outdoor conditions.
- **translate=0.1**: Randomly shifts the image up/down/left/right by up to 10% of image size. Teaches the model that objects can appear anywhere in frame.
- **scale=0.5**: Randomly zooms in or out by up to 50%. This is critical for you because archers photograph from different distances. An arrow tip that's 8px wide from 3 meters becomes 4px from 6 meters. This augmentation teaches the model to handle both.
- **fliplr=0.5**: Randomly flips the image horizontally with 50% probability. A target looks the same flipped. An arrow shaft pointing left is the same as one pointing right. This doubles your effective dataset for free.
- **mosaic=1.0**: Takes 4 training images and combines them into one 2×2 grid, with labels from all 4. This forces the model to detect objects at smaller scales and in unusual contexts. It's one of the most effective augmentations YOLO uses — essentially quadruples your training variety.
- **degrees=0.0**: Rotation augmentation — set to zero because your labels aren't drawn to handle rotation correctly. If you rotated images the bounding boxes would stay axis-aligned but the objects would be rotated inside them, giving the model wrong information.

#### Regularization
- **dropout=0.1**: During training, randomly sets 10% of neurons to zero each forward pass. This prevents any single neuron from becoming too important and forces the network to learn redundant representations. Result: better generalization to images it hasn't seen.

#### Behavior Settings
- **patience=20**: If mAP50 on the validation set doesn't improve for 20 consecutive epochs, training stops automatically. This is early stopping — it prevents wasting time training past the point of improvement and prevents overfitting. Your actual training might stop at epoch 45 or 60 rather than 100.
- **save=True**: save_period=10: save=True saves best.pt (best validation performance) and last.pt (final epoch) automatically. save_period=10 also saves a checkpoint every 10 epochs — useful if Colab disconnects mid-training so you don't lose everything.
- **plots=True**: Automatically generates result charts after training: loss curves, mAP curves, confusion matrix, sample predictions. These are saved to your output folder and are how you evaluate whether training worked.

#### Output Settings
- **project='archery_yolo26'**: name='v1': exist_ok=True: Results save to archery_yolo26/v1/. If you retrain with name='v2' the new results go to archery_yolo26/v2/ without overwriting v1. exist_ok=True means if v1 already exists it overwrites rather than erroring.

#### Hardware Settings
- **device=0**: Use GPU 0 (the first and only GPU in Colab). Without this it would use CPU and training would take hours instead of minutes.
- **workers=2**: Number of CPU threads loading images in parallel while the GPU trains. 2 is safe for Colab — higher values can cause memory errors in the Colab environment.
- **cache=True**: Loads all training images into RAM at the start. After that, each epoch reads from RAM instead of disk. Makes training significantly faster after the first epoch. Only works if your dataset fits in RAM — at your size it definitely does.

### Performance Metrics
1. **Precision (The "Quality" Metric)**  
   Plain English: When the model says "I found an arrow," how often is it actually an arrow?  
   In Archery: If the model draws a box around a hole in the target (not an arrow) and calls it "Arrow," your Precision goes down.

2. **Recall (The "Quantity" Metric)**  
   Plain English: Of all the arrows actually on the target, how many did the model manage to find?  
   In Archery: If there are 6 arrows on the target but the model only detects 4, your Recall is 0.66 (66%).

3. **mAP50**  
   Mean Average Precision at 0.5 IoU (Overall accuracy). Measures how much your predicted box overlaps with your labeled box. At 50% threshold, a detection counts as correct if the predicted box overlaps at least 50% with the ground truth box.

4. **mAP50-95**  
   Precision across varying thresholds (Strictness metric). Same but averaged across IoU thresholds from 50% to 95%. This is stricter and more meaningful for precise localization tasks.

---

## 5. Performance Results & Analysis

This section presents a comprehensive evaluation of the YOLO26 model's performance on the archery scoring detection task. We analyze the results across validation and test sets, highlighting key metrics, visualizations, and insights into model strengths and limitations.

### Model Summary and Initial Validation
The trained YOLO26s model demonstrates strong overall performance with efficient inference capabilities:

```
YOLO26s summary (fused): 122 layers, 9,466,728 parameters, 0 gradients, 20.5 GFLOPs
        Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 2/2 2.9it/s 0.7s
          all         50        624      0.908       0.87      0.912      0.698
  arrow_shaft         50        267      0.893      0.816      0.914      0.795
    arrow_tip         50        257      0.829      0.751      0.772      0.278
target_center         50         50      0.979      0.913      0.974       0.74
  target_face         50         50       0.93          1      0.988      0.979
Speed: 0.3ms preprocess, 5.3ms inference, 0.0ms loss, 1.0ms postprocess per image
```

```
YOLOv12s summary (fused): 159 layers, 9,232,428 parameters, 0 gradients, 21.2 GFLOPs
        Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 2/2 1.9it/s 1.1s
          all         50        624      0.911       0.89      0.924      0.705
  arrow_shaft         50        267      0.934      0.899      0.949      0.818
    arrow_tip         50        257      0.859       0.76      0.783      0.277
target_center         50         50      0.947        0.9      0.972      0.732
  target_face         50         50      0.905          1      0.993      0.993
Speed: 0.2ms preprocess, 8.7ms inference, 0.0ms loss, 4.7ms postprocess per image
```
### Visual Performance Insights

#### Confusion Matrix
The confusion matrix provides a detailed view of prediction accuracy across all classes, showing how often the model correctly identifies each component versus misclassifications.
#### YOLO26s:
![Confusion Matrix](./images/confusion_matrix.png)
#### YOLO12s:
![Confusion Matrix](./images/confusion_matrix12.png)
#### Training Curves
The training curves illustrate the model's learning progression over epochs, displaying loss reduction and mAP improvement, which indicate stable convergence and effective training.

#### YOLO26s:
![Training Curves](./images/training_curves.png)

#### YOLO12s:
![Training Curves](./images/training_curves12.png)
### Detailed Results by Dataset

#### Validation Set Performance

| Metric | YOLO26s | YOLO12s |
|--------|-------|-------|
| Overall mAP50 | 0.9132 | 0.9244 |
| Overall mAP50-95 | 0.6983 | 0.7039 |
| Precision | 0.9099 | 0.9112 |
| Recall | 0.8712 | 0.8904 |

**Per-Class mAP50 Performance:**

| Class | mAP50 (YOLO26s) | mAP50-95 (YOLO26s) | mAP50 (YOLO12s) | mAP50-95 (YOLO12s) |
|-------|-------|----------|-------|----------|
| arrow_shaft | 0.9138 | 0.7949 | 0.9482 | 0.8184 |
| arrow_tip | 0.7755 | 0.2771 | 0.7845 | 0.2761 |
| target_center | 0.9746 | 0.7418 | 0.9716 | 0.7276 |
| target_face | 0.9891 | 0.9796 | 0.9934 | 0.9934 |

#### Test Set Performance

| Metric | YOLO26s | YOLO12s |
|--------|-------|-------|
| Overall mAP50 | 0.8754 | 0.8715 |
| Overall mAP50-95 | 0.6534 | 0.6589 |
| Precision | 0.8782 | 0.8786 |
| Recall | 0.8438 | 0.8623 |

**Per-Class mAP50 Performance:**

| Class | mAP50 (YOLO26s) | mAP50-95 (YOLO26s) | mAP50 (YOLO12s) | mAP50-95 (YOLO12s) |
|-------|-------|----------|-------|----------|
| arrow_shaft | 0.9089 | 0.7479 | 0.9009 | 0.7040 |
| arrow_tip | 0.6730 | 0.1951 | 0.6077 | 0.1860 |
| target_center | 0.9506 | 0.7167 | 0.9853 | 0.7688 |
| target_face | 0.9691 | 0.9539 | 0.9920 | 0.9768 |

### Comparative Analysis

#### Validation vs Test Set Comparison
```
YOLO26s:
  Val  mAP50: 0.9132
  Test mAP50: 0.8754
  Gap:        0.0378
```

```
YOLO12s:
  Val  mAP50: 0.9244
  Test mAP50: 0.8715
  Gap:        0.0530
```

#### Critical Class Deep Dive: Arrow Tips

| Metric | YOLO26s | YOLO12s |
|--------|-------|-------|
| Arrow Tip mAP50 | 0.6730 | 0.6077 |
| Arrow Tip mAP50-95 | 0.1951 | 0.1860 |
| Localization Gap | 0.4780 | 0.4217 |

### Failure Case Analysis
#### YOLO26s:
```
Images with missed arrow tips: 9/25
Worst cases (most missed tips):
  135_jpeg_jpg.rf.25c9c1679a182a9213fc5992266da077.j: GT=5 Detected=1 Missed=4
  IMG_3836_result_jpg.rf.e8c270b0f37e03a11e741f91f43: GT=6 Detected=4 Missed=2
  20250619_162850_jpg.rf.014b3c82c92329660db1789981c: GT=6 Detected=4 Missed=2
  112_countarrow_poly_png_jpg.rf.c2effd4d6310e5e6224: GT=7 Detected=5 Missed=2
  14_countarrow_poly_png_jpg.rf.a1e369a012ec91028f78: GT=2 Detected=1 Missed=1
```

**Failure Case Summary:**
- Total images with missed arrow tips: 9 out of 25 (36%)
- Most problematic cases involve multiple missed detections, particularly in complex scenes with overlapping arrows or challenging lighting conditions.

![Failed Cases Samples](./images/failed.png)

#### YOLO12s:
```
Images with missed arrow tips: 7/25
Worst cases (most missed tips):
  135_jpeg_jpg.rf.25c9c1679a182a9213fc5992266da077.j: GT=5 Detected=2 Missed=3
  IMG_3764_result_jpg.rf.cc8a1936cf8db98af93dac61c2d: GT=6 Detected=4 Missed=2
  20250619_162850_jpg.rf.014b3c82c92329660db1789981c: GT=6 Detected=4 Missed=2
  20250927_101828_jpg.rf.a615ae841cc7387ddaec95c5ed9: GT=6 Detected=5 Missed=1
  20250913_104221_jpg.rf.851425b876e0fcfd710a04d0640: GT=6 Detected=5 Missed=1
```

**Failure Case Summary:**
- Total images with missed arrow tips: 7 out of 25 (28%)
- Most problematic cases involve multiple missed detections, particularly in complex scenes with overlapping arrows or challenging lighting conditions.

![Failed Cases Samples](./images/failed12.png)

### Model Comparison: YOLO26s vs YOLOv12s

- **Validation Performance:** YOLOv12s achieved a higher validation mAP50 (0.924) compared to YOLO26s (0.913), though it exhibited a larger gap between validation and test sets (0.053 vs 0.038), indicating a higher degree of overfitting.

- **Test Set Generalization:** Both models performed comparably on the overall test set, with mAP50 scores of 0.875 for YOLOv12s and 0.872 for YOLO26s.

- **Arrow Tip Detection (Critical Class):** YOLO26s significantly outperformed YOLOv12s in arrow tip detection (0.673 vs. 0.608 mAP50). Since missing arrow tips is a more disruptive failure for scoring accuracy than center-point offsets, this was a deciding factor.

- **Target Center Localization:** YOLOv12s demonstrated superior precision in localizing the target center (0.985 vs. 0.951 mAP50).

- **Inference Speed:** YOLO26s proved to be approximately twice as fast as YOLOv12s, with a total inference time of 6.3ms versus 13.4ms.

- **Model Selection:** YOLO26s was selected for production due to its superior performance on the most critical class (arrow tips) and its significantly lower latency.

- **Shared Limitations:** Both architectures struggle with arrow tip localization precision, with mAP50-95 scores below 0.20. This bottleneck is attributed to dataset size and label quality rather than architectural constraints.

### Key Insights
**1. Generalization is strong.** The gap between validation mAP50 (91.3%) and test mAP50 (87.5%) is only 3.8%, indicating the model generalizes well to unseen images rather than memorizing training data.  
**2. Target detection is reliable.** Both target_face and target_center exceed 95% mAP50 on unseen data, meaning the scoring geometry anchor points are consistently detected regardless of shooting distance, lighting, or camera angle.  
**3. Arrow tip localization is the primary limitation.** While arrow tips are detected at 67.3% mAP50, the mAP50-95 drops sharply to 19.5% — a localization gap of 47.8 percentage points. This indicates the model finds approximate tip regions but struggles with pixel-precise localization, which directly affects scoring accuracy for arrows near ring boundaries.  
**4. Clustering degrades performance.** Failure case analysis on the test set showed 9 out of 25 images had missed arrow tips. The worst cases all involved 5+ arrows clustered near the gold zone — the model's primary failure mode. Images with fewer than 4 arrows showed near-perfect detection.  
**5. Inference is fast.** At 5.3ms per image on GPU the model is well within real-time requirements for a mobile scoring application where images are processed once per end rather than continuously.  

### Limitations and Known Issues

- Arrow tip detection degrades significantly when 5 or more arrows cluster within the high-scoring zones
Localization precision (mAP50-95: 19.5%) is insufficient for tournament-grade scoring without user confirmation
Model was trained on a dataset of approximately 500 images — performance is expected to improve substantially with more diverse training data, particularly close-up images of clustered arrows

---

## 6. Scoring Logic & Integration Pipeline
Detection is only half the battle. Once the YOLO26 engine returns coordinates, they are processed by a **Custom Geometric Engine**:
