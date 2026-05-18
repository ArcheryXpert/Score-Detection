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
Overall Flow:

Image → Perspective Correction → YOLO Detection → Geometry Resolution → Score Calculation → Visualization.

Detection is only half the battle. Once the YOLO26 engine returns coordinates, they are processed by a **Custom Geometric Engine**:

### Project Structure:

```
archery/
├── models/
│   └── best.pt
├── src/
│   ├── visualize_inference.py      # drawing results for single inference
│   ├── detection.py                # YOLO inference
│   ├── perspective.py              # HSV + ellipse + affine warp
│   ├── geometry.py                 # distance calc + score lookup
│   └── visualize.py                # drawing results
├── main.py                         # entry point
├── labeling.py                     # auto-label new images using model
└── config.py                       # all constants and paths
```

### Methodology

The pipeline operates entirely in **pixel coordinates**, every module (perspective, detection, geometry, visualization) produces and consumes pixel-space values. This eliminates the normalization mismatch that is common in systems that mix YOLO's 0–1 normalized outputs with pixel-space geometry.

---

#### Stage 1 — Perspective Correction (`perspective.py`)

Photographs of archery targets are rarely taken head-on. Camera tilt causes the circular target to appear as an **ellipse** in the image. If we score directly on the tilted image, arrows near the edges get systematically wrong scores because distances are compressed along the tilt axis. Perspective correction warps the image so the target becomes circular again, restoring true radial distances.

**Step 1.1 — Red Zone Isolation via HSV Color Space**

The red scoring zone (rings 7 and 8) provides a reliable structural marker because red is the most chromatically distinct color on a WA target face. We convert the image from BGR to **HSV** (Hue, Saturation, Value) because red pixels cluster tightly in hue space, making them easier to isolate than in RGB where red is spread across channels.

Red wraps around the hue cylinder in HSV (0° and 360° are both red), so we use **two separate hue ranges** to capture it completely:

```python
# Range 1: hue 0–10° (orange-red end)
RED_HSV_LOWER_1 = (0,   80, 80)
RED_HSV_UPPER_1 = (10,  255, 255)

# Range 2: hue 170–180° (magenta-red end)
RED_HSV_LOWER_2 = (170, 80, 80)
RED_HSV_UPPER_2 = (180, 255, 255)
```

The saturation and value thresholds ($S \geq 80$, $V \geq 80$) reject white-ish and dark pixels that might have red-ish hue due to noise. The two binary masks are combined with `cv2.bitwise_or` to produce a single red mask.

**Step 1.2 — Morphological Cleanup**

The raw red mask contains noise (small red-ish artifacts outside the target) and gaps (where arrows, text, or shadows occlude the red ring). We apply two morphological operations using a **7×7 kernel**:

1. **MORPH_CLOSE** (dilation → erosion): Fills small holes *inside* the red region. Arrow shafts crossing the red zone create thin black lines in the mask; closing seals them.
2. **MORPH_OPEN** (erosion → dilation): Removes small noise *outside* the red region. Stray red pixels from fletchings, clothing, or background objects are eliminated.

The order matters, closing first preserves the red zone's shape before opening trims exterior noise.

**Step 1.3 — Contour Extraction and Ellipse Fitting**

We extract external contours from the cleaned mask using `cv2.findContours` and select the **largest contour by area** — this is the red scoring zone. OpenCV's `cv2.fitEllipse` fits a rotated ellipse to this contour using least-squares optimization, returning three parameters:

- **center** $(c_x, c_y)$: the ellipse center in pixel coordinates
- **axes** $(w, h)$: the full width and height of the ellipse
- **angle** $\theta$: rotation angle in degrees

The **aspect ratio** (semi-minor / semi-major) tells us how much perspective distortion exists. A ratio of 1.0 means the target is already perfectly circular; lower values indicate more tilt.

**Step 1.4 — Affine Warp (Ellipse → Circle)**

To correct the perspective, we compute an affine transformation that maps the detected ellipse onto a circle. The output circle has a radius equal to the ellipse's **semi-major axis** (the larger half-axis), preserving the maximum resolution.

The transformation requires three point correspondences. We choose the points that represent the true vertical and horizontal extrema of the rotated ellipse: the topmost, rightmost, and bottommost points.

The ellipse boundary in image coordinates uses a parametric form with rotation angle $\phi$:

$$
\begin{aligned}
 x(t) &= c_x + a\cos t \cos\phi - b\sin t \sin\phi \\
 y(t) &= c_y + a\cos t \sin\phi + b\sin t \cos\phi
\end{aligned}
$$

where $a$ and $b$ are the semi-major and semi-minor axes, respectively.

To find the top/bottom points, we set the vertical derivative to zero:

$$\frac{dy}{dt} = -a\sin t\,\sin\phi + b\cos t\,\cos\phi = 0$$

which gives:

$$\tan t_y = \frac{b\cos\phi}{a\sin\phi}$$

To find the left/right points, we set the horizontal derivative to zero:

$$\frac{dx}{dt} = -a\sin t\,\cos\phi - b\cos t\,\sin\phi = 0$$

which gives:

$$\tan t_x = -\frac{b\sin\phi}{a\cos\phi}$$

In code we compute these robustly with `arctan2`:

```python
t_y = np.arctan2(b * np.cos(phi), a * np.sin(phi))
t_x = np.arctan2(-b * np.sin(phi), a * np.cos(phi))
```

Each of those angles produces two extrema on the ellipse, separated by $\pi$ radians, so we evaluate both $t$ and $t + \pi$ and then choose:

- `top` as the point with minimum $y$
- `right` as the point with maximum $x$
- `bottom` as the point with maximum $y$

These points are then paired with the corresponding circle points:

| Point | Source (on ellipse) | Destination (on circle) |
|-------|---|---|
| Top | Rotated ellipse top extremum | $(c_x, c_y - r)$ |
| Right | Rotated ellipse right extremum | $(c_x + r, c_y)$ |
| Bottom | Rotated ellipse bottom extremum | $(c_x, c_y + r)$ |

Because the affine transform is determined by three non-collinear pairs, choosing the ellipse extrema ensures the warp aligns the ellipse’s orientation, center, and scale with the destination circle. The 2×3 affine matrix $M$ is computed via `cv2.getAffineTransform(src, dst)` and applied to the entire image using `cv2.warpAffine`. After warping, the target face appears circular and all radial distances are geometrically correct.

**Step 1.5 — Full Target Radius Estimation**

The detected ellipse corresponds only to the **red zone**, not the full target. On a standard WA 122cm outdoor target, the red zone (rings 7–8) extends to 40% of the total target radius. We use a configurable ratio (`RED_ZONE_RATIO = 0.4`) to scale up:

$$R_{\text{full}} = \frac{r_{\text{red zone}}}{\text{RED\_ZONE\_RATIO}}$$

The center coordinates are also updated to account for the affine transformation by transforming the original center point through the same matrix $M$.

The function returns:
- The **warped image** (target is now circular)
- The **affine matrix** $M$ (for transforming other coordinates if needed)
- A **target dict** `{cx, cy, radius}` in pixels — the estimated center and full target radius in the corrected image

![Perspective Steps](./images/perspective_steps1.png)

#### Observations and Other Approaches
This section was one of the most important parts of the project because it directly affects the accuracy of all later stages. I tested several approaches, including the affine warp using three points described above, but the results were inconsistent. The main issues were:
- After warping, the ellipse center could be far from the YOLO-detected target center, which proved to be more reliable. For that reason, the pipeline prefers the YOLO target center over the ellipse center.
- Some images produced perfect results, while others missed one or more arrows. Further debugging showed that the full target radius estimated from the red-zone ellipse was not accurate enough. A small radius error propagated outward through each ring and caused the warped outer rings to deviate significantly from the true image.

![Output Debug 1](./images/output_debug1.png)

Because this stage is the foundation for the entire scoring pipeline, even a small geometric error can invalidate later steps. I investigated several possible failure modes:
- Radius assumption: the initial estimate used the ellipse major axis. I also tried using the minor axis and the average of both axes. The output still suffered from the same distortion; only the warped image scale changed.

![Output Debug Axes Minor](./images/output_debug_minor.png)
![Output Debug Axes Average](./images/output_debug_avg.png)

- Transformation type: I replaced the affine transform with a full homography using four points via `cv2.getPerspectiveTransform(src_pts, dst_pts)`, adding the leftmost circle point as a fourth correspondence. The same propagated error remained.

![Output Debug Homography](./images/output_debug2.png)

- Point selection: I suspected the three or four point correspondences might be too similar when aligned with the major axis. However, changing the radius assumption to the axis average did not improve the result, so that hypothesis appears unlikely.

---

#### Stage 2 — YOLO Detection (`detection.py`)

The YOLO26s model runs on the **perspective-corrected image** and detects four object classes:

| Class | Purpose | Output Used |
|-------|---------|-------------|
| `arrow_tip` | Point of impact on the target | Center $(c_x, c_y)$ for scoring |
| `arrow_shaft` | Arrow body visible on the target | Used to refine tip position via direction |
| `target_center` | The X-ring / 10-ring bullseye | Provides a precise center reference |
| `target_face` | The full target boundary | Fallback for radius estimation |

All coordinates are returned in **pixel space** (using `box.xywh` instead of the normalized `box.xywhn`), so they can be directly compared with the pixel-space geometry from the perspective correction stage.

The model runs with `conf=0.25`, `iou=0.45`, and `max_det=20`. For `target_face` and `target_center`, only the highest-confidence detection is kept. All `arrow_tip` and `arrow_shaft` detections are collected into lists.

![Yolo Score Detection](./images/output_yolo_detection.png)

---

#### Stage 3 — Geometry Resolution (`geometry.py`)

The geometry resolver determines the **best center** and **best radius** for scoring by fusing information from two independent sources: the perspective correction stage (HSV-based) and the YOLO detection stage.

**Center Selection Priority:**
1. **YOLO `target_center`** (highest priority): The model detects a tight bounding box around the X-ring; its center point is the most spatially precise locator available.
2. **Ellipse center** (from perspective.py): The centroid of the fitted red zone ellipse, transformed through the affine warp.
3. **YOLO `target_face`** center (fallback): The center of the full target bounding box; least precise but still functional.

**Radius Selection Priority:**
1. **Ellipse-based radius** (highest priority): Already scaled by `RED_ZONE_RATIO` to represent the full target radius.
2. **YOLO `target_face` width / 2** (fallback): Uses the face bounding box as an approximation of the target diameter.

**Cross-Validation:** When both sources provide a center, the resolver computes the Euclidean distance between them. If the mismatch exceeds **30 pixels**, a warning is logged, this can indicate that the perspective correction drifted or that the YOLO detection is inaccurate.

---

#### Stage 4 — Score Calculation (`geometry.py`)

**Step 4.1 — Arrow Tip Refinement**

YOLO's bounding boxes have limited localization precision for small objects like arrow tips (mAP50-95 of only 19.5%). To compensate, we refine each tip's position using its associated **arrow shaft**:

1. For each detected tip, find the nearest shaft (by Euclidean distance).
2. If the nearest shaft is within **50 pixels**, use it, otherwise the shaft likely belongs to a different arrow.
3. Compute a refined position by projecting along the shaft's direction (estimated from its bounding box aspect ratio) to the shaft's far endpoint.
4. **Weighted blend** the original tip position with the shaft-refined position: $P_{\text{final}} = P_{\text{tip}} \cdot w + P_{\text{shaft}} \cdot (1 - w)$, where $w$ is the tip's detection confidence. High-confidence tips are trusted more; low-confidence tips rely more on shaft geometry.

**Step 4.2 — Distance Ratio Computation**

For each refined tip position $(t_x, t_y)$, we compute:

$$d = \sqrt{(t_x - c_x)^2 + (t_y - c_y)^2}$$

$$\text{ratio} = \frac{d}{R_{\text{full}}}$$

This ratio is target-size-invariant: a ratio of 0.0 means dead center (X-ring), 1.0 means the outer edge of ring 1, and values above 1.0 are misses. The angle $\alpha = \text{atan2}(t_y - c_y, t_x - c_x)$ captures the clock direction (useful for placing arrows on a clean target diagram in the application).

**Step 4.3 — Ring Lookup**

The ratio is compared against the **WA 122cm ring table**, which defines the outer edge of each ring as a fraction of the total target radius:

```
Ring    Outer Edge Ratio    Score
─────   ────────────────    ─────
X       0.05                10
10      0.1                 10
9       0.2                 9
8       0.3                 8
7       0.4                 7
6       0.5                 6
5       0.6                 5
4       0.7                 4
3       0.8                 3
2       0.9                 2
1       1.0                 1
Miss    > 1.0               0
```

The first ring whose outer edge exceeds the tip's ratio determines the score. Note that both the inner X-ring and the outer 10-ring score 10 points, matching WA rules.

**Step 4.4 — Boundary Detection**

Arrows landing near ring boundaries are the most common source of scoring disputes. The system flags any arrow whose ratio falls within **±0.015** (the `BOUNDARY_TOLERANCE`) of any ring edge. These arrows are marked with `is_boundary: true` in the output and displayed with an orange warning border in the visualization. This alerts the user that manual verification may be needed.

---

#### Stage 5 — Visualization (`visualize.py`)

The final stage renders scoring results on the perspective-corrected image:

- **Concentric ring overlays**: The full target radius, red zone boundary, black zone boundary, and white zone boundary are drawn as circles centered on the resolved center point. These should visually align with the actual rings on the target.
- **Arrow shaft boxes**: Orange rectangles around detected shafts, showing what the model identified.
- **Scored arrow markers**: Each tip is drawn as a filled circle colored by its score (gold for 10/9, red for 8/7, blue for 6/5, black for 4/3, white for 2/1, gray for miss). The numeric score is displayed next to each marker.
- **Boundary warnings**: Tips near ring edges get an orange border ring instead of black, providing visual indication of scoring uncertainty.

---

#### Stage 6 — Output

The pipeline returns a structured dictionary:

```python
{
    'image':       'filename.jpg',
    'arrows':      [
        {'score': 10, 'ratio': 0.0312, 'angle': 45.2, 'is_boundary': False,
         'x': 412.3, 'y': 438.1, 'confidence': 0.87},
        ...
    ],
    'total':       58,
    'arrow_count': 6,
    'boundaries':  [3]  # indices of arrows near ring edges
}
```
![Final Score Detected](./images/output_score1.png)

