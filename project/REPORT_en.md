# Hong Kong License Plate Recognition: A Complete LPR Pipeline Built with Classical Computer Vision

| | |
|---|---|
| **Course** | CIS342 Computer Vision |
| **Topic** | Course Project — License Plate Recognition |
| **Group** | Group 6 |
| **Members** | Ho Nok Hei, Li Chi Shing |
| **Date** | December 2026 |



---

## Abstract

This project builds a four-stage recognition pipeline for Hong Kong license plates using **classical computer vision methods that contain no trainable weights**: preprocessing, localisation, extraction and geometric rectification, and character recognition, followed by a hand-written post-processing stage. On 99 evaluable real vehicle images, the localisation stage (`IoU ≥ 0.5`) reaches **recall@1 = 62.6%** and **recall@k = 65.7%** (`k = 5`, mean best `IoU = 0.546`), and the end-to-end exact-plate accuracy is **50.5%**.

We made two improvements to the localisation stage and measured them with an A/B comparison using the same code:

| Metric | Before | After |
|---|---|---|
| Localisation `recall@1` | 51.5% (51/99) | **62.6% (62/99)** |
| Localisation `recall@k` | 61.6% (61/99) | **65.7% (65/99)** |
| End-to-end exact plate | 43.4% (43/99) | **50.5% (50/99)** |
| Output precision (correct / emitted) | 63.2% (43/68) | **70.4% (50/71)** |

After the change we **gain 7 correct plates and lose 0**, while the number of emitted plates rises from 68 to 71 — that is, precision and coverage both increased.

The second focus of this report is **locating the bottleneck experimentally**. We fed the hand-annotated plate boxes directly into the pipeline (bypassing localisation) and obtained an upper bound of **54.5%** for the whole pipeline. Localisation `recall@1` already stands at 62.6%, **above this upper bound** — which shows that localisation is no longer the limiting factor, and that further optimisation must move to the recognition stage.
(The oracle is not a one-directional improvement: swapping the boxes turns 15 images from wrong to right and 11 from right to wrong, a net gain of 4. The arithmetic and the per-image comparison are in §4.3.)

---

## 1. Problem Definition

### 1.1 Objective

Given an RGB image of a vehicle, output that vehicle's Hong Kong license plate string. Under the Road Traffic Ordinance, Hong Kong plates have **black characters on a white background** at the front and **black characters on a yellow background** at the rear; the characters are Latin letters and digits, with a length of 1–8. In our dataset, 81/99 plates are 6 characters long.

### 1.2 Conditions We May Not Assume

Following the course requirements, we **may not** assume: the camera viewpoint, the vehicle body colour, the lighting conditions, or the contrast between the plate and its background. The only permitted assumptions are that the input is RGB and that the plate broadly follows the colour specification above.

In practice this means all of the following must be handled: strong side lighting and shadow, windscreen glare, partially occluded plates, low contrast at night, severe oblique capture, and the hardest category of all — **a vehicle body whose colour is the same white as the plate**.

### 1.3 Hard Constraint: No Trainable Models

The course permits third-party libraries but explicitly requires that we "cannot rely entirely on off-the-shelf solutions". After confirming with the instructor, we learned that the two routes in this project are **mutually exclusive**: having chosen the classical approach, we may not replace any pipeline stage with a model that requires training or pre-trained weights (such as YOLO or CRNN), and vice versa.

This project takes the **classical** route throughout. Localisation and scoring are explicit image processing and statistical inference; the only third-party model is EasyOCR in the character recognition stage (an "integration of an off-the-shelf solution", not trained by us). Every other stage is our own implementation.

> **Voluntary disclosure: does statistical inference count as a model?**
>
> Section 3.3 estimates the shape and contrast feature distributions of candidates by maximum likelihood. We must state plainly that this estimates **5 continuous features × 2 classes × (μ, σ), i.e. 20 scalars** from 68 training images, plus 9 cumulative proportions (18 scalars) for the discrete feature "number of character-like connected components" — **38 numbers in total**. It involves no iterative optimisation, no hidden layers, and every term can be explained and computed by hand individually.
> We choose to disclose this in the report rather than omit it, to avoid appearing to circumvent the "no models" rule.

---

## 2. System Architecture

### 2.1 Four-Stage Pipeline

The course requires that the four core stages must not be omitted. The actual data flow is as follows (bracketed labels are the notebook section tags):

```
Input RGB image
   ↓ [S0]      Scale normalisation (longest side ≤ 1280)
   ↓ [PRE-01]  Preprocessing: grey-world white balance + CLAHE + bilateral filter
   ↓ [LOC-01]  Localisation · candidate generation (colour mask + dark character row, two complementary paths)
   ↓ [LOC-02]  Localisation · candidate scoring and filtering (log-likelihood ratio + NMS)
   ↓ [SEG-01]  Extraction: take the plate region from the quadrilateral
   ↓ [GEO-01]  Geometric rectification: perspective transform to 480×140
   ↓ [OCR-01]  Hand-built character segmentation (connected components → per-character OCR)
   ↓ [OCR-02]  EasyOCR whole-image recognition (second path)
   ↓ [INT-02]  Fusion of the two paths (format-valid first, then by confidence)
   ↓ [POST-01] Post-processing: confusable-character correction + Hong Kong plate format validation
Output plate string
```

### 2.2 Why Localisation Needs Two Complementary Paths

This is the key design trade-off in the project. The colour mask works by "finding white/yellow regions that are brighter than their surroundings", but this condition is **not unique to plates**:

- White vehicle bodies, white parking bay lines, and ceiling reflections are also "brighter than their surroundings";
- Consequently the plate and the body merge into **a single connected component**, and `minAreaRect` boxes the whole car instead of the plate.

This is a physical limitation, not a parameter problem. We tested three routes that attempt to work around it (see §4.4); all failed. The conclusion is that **the problem lies in the generator, not in the scoring**, and that a generator which "ignores brightness and looks only at dark characters" must be added.

The logic of the dark character row is: **the characters on a plate are always darker than the plate face**, even when the plate face and the body are equally white. We therefore look instead for "dark connected components shaped like characters" and stitch them horizontally into a character row.

### 2.3 Implementation Summary per Stage

| Stage | Method | Own / Integrated |
|---|---|---|
| Preprocessing | Grey-world white balance + CLAHE local contrast + bilateral denoising | Own |
| Localisation · generate A | HSV white/yellow dual-polarity mask ladder + morphological closing + `findContours` + `minAreaRect` | Own |
| Localisation · generate B | Dark character row (`v<70, s<200` + opening + large-dark-blob rejection + horizontal closing) | Own |
| Localisation · scoring | Naive Bayes log-likelihood ratio (5 continuous features + 1 discrete feature) | Own |
| Extraction | Quadrilateral mask + uniform scaling with centred padding | Own |
| Geometric rectification | `getPerspectiveTransform` + `warpPerspective` | OpenCV |
| Character recognition A | Connected-component segmentation + per-character EasyOCR | Own segmentation + integrated OCR |
| Character recognition B | EasyOCR whole-image detection (with a Chinese-character model branch for cross-border plates) | Integrated |
| Post-processing | Confusable-character rules (`O↔0`, `I↔1`, `B↔8`, etc.) + format validation | Own |

### 2.4 Dataset

| Item | Count |
|---|---|
| Total annotations | 100 |
| Evaluable (excluding 1 unreadable) | **99** |
| Difficulty: normal | 89 |
| Difficulty: hard | 10 |
| Filename prefix `train_` | 68 |
| Filename prefix `valid_` | 31 |

**An honest note on train/valid**: the dataset's `split` column is set to `main` for every row, so it cannot be used to separate the data. We instead use the filename prefix (`train_IMG_*` / `valid_IMG_*`) as the basis for splitting, and we state this explicitly — it is a defect in the dataset annotations, not an additional split that we created.

If the distinction is ignored, a single split becomes seriously misleading: after the change the end-to-end figure is 45.6% (31/68) on train and 61.3% (19/31) on valid, a gap of 15.7 percentage points; before the change it was 39.7% (27/68) and 51.6% (16/31). For this reason every main conclusion in this report is accompanied by a cross-validation result (§4.5), and none is drawn from a single split.

---

## 3. Method: Improvements to the Localisation Stage

### 3.1 Problem Diagnosis

The baseline before the change (99 images, `IoU ≥ 0.5`):

| Metric | Value |
|---|---|
| `recall@1` | 51.5% (51/99) |
| `recall@k` | 61.6% (61/99) |
| Mean best `IoU` | 0.505 |
| End-to-end exact plate | 43.4% (43/99) |

Classifying all 99 images individually, the failures fall into two categories:

- **Generator loss**: the correct plate is **not** among the top-5 candidates — the candidate generation stage never boxed it.
- **Scoring loss**: the correct plate is among the candidates but is pushed off first place by a wrong candidate. The 10-image gap between `recall@1` and `recall@k` is the size of this loss.

A concrete example: a manufacturer's emblem scores full marks on the "number of character-like connected components" feature, while the real plate's raw `area` value is in fact far larger than the emblem's, yet is compressed into the middle of the range by per-image min-max normalisation.

### 3.2 Improvement One: The Dark Character Row Candidate Generator

Implemented as `dark_char_candidates()`, in six steps:

| Step | Operation | Rationale |
|---|---|---|
| 1. Dark mask | `v < 70 and s < 200` | The saturation ceiling excludes dark but highly saturated body paint |
| 2. Opening 3×3 | Severs thin necks | Prevents the plate from being connected to the body through a thin line |
| 3. Reject large dark blobs | Area > 2% of the image | Otherwise tyres / trim / tail lights stitch the whole car into one blob |
| 4. Horizontal closing `(35,9)` | **Horizontal stitching only** | Prevents vertical adhesion to the body above and below |
| 5. Shape filter | Area ≥ 0.15%, side ≥ 12 px, `ar ∈ [1.2,7.5]`, `fill ≥ 0.30` | Rejects thin elongated noise and hollow turbine-like shells |
| 6. Tag the source | `source='dark'` | Distinguishes it in ablation experiments and debugging |

The parameters were selected by a 16-point grid sweep. **The measured result has two levels** (this distinction matters: the "+4" and "+5" mentioned later refer to different things):

| Measurement level | Colour method | + Dark character row | Gain |
|---|---|---|---|
| Candidate-set ceiling (credit if GT appears among candidates, before NMS / ranking) | 62/99 | **67/99** | **+5 images** |
| `recall@k` after ranking (`k = 5`, current LLR scorer) | 61/99 | **65/99** | **+4 images** |

That is, the dark generator brings the GT of 5 images into the candidate set for the first time, and 4 of them survive into the top 5 (the other is squeezed out by NMS or by ranking). The cost is 3.56 extra candidates per image on average.

**An important intermediate result that must be stated**: if the new generator is added **without changing the scoring method**, `recall@k` improves by 3 images but `recall@1` **gains a net of 0**. The reason is that the additional candidates dilute the per-image min-max, degrading images that were previously correct and exactly offsetting the newly rescued ones. This is precisely the motivation for the next improvement.

### 3.3 Improvement Two: Log-Likelihood Ratio Scoring

#### Motivation

The fundamental problem with per-image min-max is that **the score depends on how plate-like the other candidates in the same image are**. The more candidates there are, the more the score is diluted. This turns "add a new generator", an operation that should be beneficial, into a harmful one.

#### Method

We switch to an **absolute** log-likelihood ratio, entirely independent of the number of candidates:

$$\mathrm{LLR}(c)=\sum_{f}\Big[\log p\big(x_f \mid \text{plate}\big)-\log p\big(x_f \mid \text{noise}\big)\Big]$$

Each of the five continuous features (`ar` aspect ratio, `area` area fraction, `fill` rectangle fill, `edge` internal edge density, `contrast` internal grayscale standard deviation) is assumed log-normal, and the parameters are estimated by maximum likelihood on the log-transformed values with two Gaussians. "Number of character-like connected components" is discrete and described by the cumulative proportion $P(n \ge n_0)$.

The weights need no manual setting — **features with smaller standard deviation (greater certainty) automatically receive greater influence**.

The parameters are estimated from the 68 `train_IMG_*` images (61 positive candidates / 1838 negative candidates); the 31 `valid_IMG_*` images **take no part whatsoever in parameter estimation**.

#### Why It Works: The Discriminative Power of `contrast`

| Feature | Positive $(\mu,\sigma)$ | Negative $(\mu,\sigma)$ |
|---|---|---|
| `contrast` | **(4.3889, 0.1297)** | (3.9219, 0.5589) |
| `ar` | (1.1716, 0.3832) | (0.9953, 0.5299) |
| `area` | (−4.2220, 1.0659) | (−5.9536, 1.7936) |
| `fill` | (−0.3157, 0.2487) | (−0.7257, 0.2683) |
| `edge` | (−2.0020, 0.3986) | (−2.1510, 1.0383) |

For `contrast`, the positive class has a median of 80.3 and a standard deviation of only 0.1297 (log scale), while the negative class has a median of 50.4 and a standard deviation of 0.5589. **The light-dark contrast of a plate is remarkably stable**, whereas the contrast of background clutter is far more scattered. This single point accounts for the largest share of the discriminative power.

#### Score Mapping and Acceptance Threshold

The LLR is unbounded and can be negative, while the downstream program's acceptance threshold is a score in 0–1, so we apply a logistic mapping:

$$\text{score}=\frac{1}{1+e^{-(\mathrm{LLR}-C)/K}},\qquad C=2.0,\ K=2.0$$

Setting $C = 2.0$ makes **an acceptance threshold of 0.50 equivalent to $\mathrm{LLR} \ge 2.0$**, which can be read directly as "the plate likelihood is at least $e^{2}\approx 7.4$ times the noise likelihood", rather than as an unexplained constant.

The choice of threshold has a measured basis:

| LLR threshold | Corresponding score | Images accepted | End-to-end exact plate | Output precision |
|---|---|---|---|---|
| Accept all | 0 | 99 | **51** | 54.8% |
| 1.0 | 0.38 | 82 | 51 | 64.6% |
| **2.0 (adopted)** | **0.50** | **72** | **50** | **70.4%** |
| 2.81 | 0.60 | 66 | 49 | 75.4% |
| 4.0 | 0.73 | 62 | 48 | 77.4% |
| 8.0 | 0.95 | 46 | 39 | 84.8% |

> In the table, "images accepted" = images that pass the threshold and produce a rectified crop; the numerator of "output precision" is the number of exact plates, and the denominator is the number of images **with output** (those that produce a rectified crop but where both OCR paths emit an empty string are not counted).
> The two denominators differ by exactly 1 at the 2.0 row (72 rectified crops, 71 with output) and coincide in every other row.

The reason for choosing 2.0 is an explicit trade: the threshold removes 22 outputs in total, of which **only 1 was previously correct** (`train_IMG_5396`); the other 21 were wrong guesses. Trading 1 correct answer for the removal of 21 false reports raises output precision from 54.8% to 70.4% (+15.6 pt).

This trade is reasonable for our purposes — when demonstrating and submitting, "spitting out garbage plates" damages credibility far more than "not spitting anything out", and losing 1 correct plate is a single percentage point on a sample of 99. Tightening further (LLR ≥ 2.81) starts losing 2 correct answers, so the marginal benefit turns negative.

> It must be stated honestly that the threshold is not "free of cost". If a downstream application values recall above precision, `LOC_ACCEPT_SCORE` should be set near 0 to 0.38 (LLR ≥ 1.0), which emits 82 plates with 51 correct — the highest-recall setting that loses no correct answer at all.

#### A Removed Legacy Design

The older version applied a multiplicative penalty $(1-0.55\times\text{touches\_border})$ to candidates close to the image border. That design was made for min-max scores; applying it to a probabilistic score destroys the interpretation "score = probability of being a plate". Measured over 99 images it triggers only 7 times, and 1 of those is a **correct answer** (its LLR is far above the threshold, yet it is multiplied by 0.45 and pushed below the threshold, killing it wrongly). We therefore disable this term (weight set to 0) and let the LLR decide on its own.

---

## 4. Experiments and Results

### 4.1 Experimental Protocol

- **Evaluation criteria**: localisation is correct at `IoU ≥ 0.5`; end-to-end is correct when the string matches exactly (compared after removing all non-alphanumeric characters). GT plate boxes come from the `note` column of `labels.csv` (`bbox=x,y,w,h`), with coordinates converted according to the preprocessing scale factor.
- **A/B comparison**: the two settings **share the same notebook, the same OCR and the same post-processing code**; only two settings in the localisation stage differ (whether the candidate set includes the dark generator, and whether scoring uses min-max or LLR, with the corresponding acceptance thresholds 0.60 / 0.50). This ensures that the difference comes only from the modified part.
- **Acceleration mechanism**: the results of candidate generation and raw feature extraction can be cached to pickle, so that the "hypothesis → measurement → correction" loop can be iterated repeatedly.
- **Reproducibility**: all experiment scripts are placed in `debug/`, with parameters and outputs saved alongside. We verified that rerunning the same setting twice gives identical results.

### 4.2 Main Results

| Metric | Before | After | Change |
|---|---|---|---|
| Localisation `recall@1` | 51.5% (51/99) | **62.6% (62/99)** | **+11.1 pt** |
| Localisation `recall@k` | 61.6% (61/99) | **65.7% (65/99)** | +4.1 pt |
| Mean best `IoU` | 0.505 | **0.546** | +0.041 |
| End-to-end exact plate | 43.4% (43/99) | **50.5% (50/99)** | **+7.1 pt** |
| Images with output | 68 | 71 | +3 |
| Output precision | 63.2% | **70.4%** | +7.2 pt |

**Per-image comparison**: after the change we gain **7** correct plates and lose **0**.

Broken down by difficulty and split:

| Subset | End-to-end (before) | End-to-end (after) | Oracle upper bound |
|---|---|---|---|
| All (99) | 43.4% | **50.5%** | 54.5% |
| normal (89) | 47.2% | **53.9%** | 58.4% |
| hard (10) | 10.0% | **20.0%** | 20.0% |
| `train_` prefix (68) | 39.7% | **45.6%** | 51.5% |
| `valid_` prefix (31) | 51.6% | **61.3%** | 61.3% |

### 4.3 The Oracle Localisation Experiment: Where the Bottleneck Really Is

We feed the **hand-annotated plate boxes** directly into the pipeline, bypassing the entire localisation stage, with everything else unchanged:

| Setting | End-to-end exact plate |
|---|---|
| Oracle localisation (GT plate box used directly) | **54.5% (54/99)** |
| Actual localisation (this project's method) | 50.5% (50/99) |

**Interpretation**:

| Fact | Value |
|---|---|
| Localisation `recall@1` | 62 images |
| Pipeline recognition upper bound (oracle) | 54 images |
| Actual end-to-end | 50 images |
| Localisation correct but end-to-end failed | 16 images (12 wrong strings + 4 rejected by the threshold) |
| Localisation wrong yet still emitted a correct string | 4 images |

**Why is the oracle upper bound (54) lower than localisation `recall@1` (62)?** This must be explained clearly, otherwise the table above looks self-contradictory. The reason is that the oracle is **not a one-directional improvement**: it replaces the input box of all 99 images with hand-annotated boxes, and therefore produces changes in both directions at once (per-image comparison of `debug/_e2e_oracle_fresh.pkl` against `debug/_e2e_fresh.pkl`):

| Direction of change | Images | Explanation |
|---|---|---|
| Wrong → right (gain) | **15** | 14 are cases where actual localisation failed (`IoU < 0.5`) and the oracle rescued them; 1 is `RDA2388`, whose localisation was already correct but whose characters are now also read correctly after the box swap |
| Right → wrong (loss) | **11** | The actual top-1 box suits OCR better than the GT box (for example it is slightly larger and preserves whitespace on both sides of the characters); replacing it with a GT box flush to the edges makes segmentation fail |

The net effect is $50 + 15 - 11 = 54$. So the oracle figure of 54 should be read as "**the net upper bound of the whole pipeline if the localisation box were replaced by the hand-annotated box**", not as "with perfect localisation there would necessarily be at least 62". The real message is: pushing localisation from 62 images to 99 images would only move end-to-end from 50 to 54 — **the marginal return on localisation has genuinely bottomed out**.

Three conclusions:

1. **Localisation is no longer the limiting factor.** Localisation `recall@1` gives 62 images, but even with perfect localisation the whole pipeline can only reach 54 — **the upper bound of the recognition stage is lower than the capability of localisation**. Further investment in localisation has a marginal return close to zero.
2. **This round of improvement is fully reflected end-to-end.** +11.1 pt in localisation produces +7.1 pt end-to-end; it is not swallowed. This is unrelated to the 16 images that are "localisation correct but end-to-end failed" — those fail after extraction.
3. **The remaining 4 pt gap (50 → 54) is what localisation can still contribute.**

**This is our most important technical judgement about the project**: without the oracle experiment, seeing "localisation 62.6%, end-to-end 50.5%" would intuitively suggest a further 12 percentage points of headroom in localisation, and we would keep investing there. In reality that headroom does not exist.

### 4.4 Ablation Experiments

We tested **18 modification routes** (plus 2 baseline rows, one per group, for 20 rows in total), of which **11 were entirely refuted**. We list all of the results because **failed experiments are equally verifiable knowledge**.

The "colour-method ceiling" and "`recall@1`" in the tables below are **two different metrics** and cannot be compared directly:

- **Colour-method ceiling** = assuming a perfect scorer, a correct plate counts as a success as long as it appears in the candidate set; this measures "can the candidate generator see the plate".
- **`recall@1`** = the top-ranked candidate after actual ranking is correct; this measures the full localisation capability.

Distinguishing the two is necessary: it tells us whether to fix the **generator** or the **scorer**.

#### A. Modifying the "candidate generator" (metric: colour-method ceiling)

| Route | Result | Verdict |
|---|---|---|
| Baseline (colour mask only) | 62.6% (62/99) | The physical ceiling of the colour method |
| Relax every shape filter (aspect / fill / area all off) | Only +1 image | ❌ The filters were not cutting correct answers; the mask itself cannot see them |
| `MAX_SIDE` 1280 → 1920 → 2560 | Resolution does not change the candidate-set ceiling | ❌ Not a resolution problem |
| Adaptive thresholding (blockSize 25/41/61/91 × C 5/10/15/20 × both polarities) | Rescues **0/37** | ❌ Local contrast is not the missing signal |
| MSER character row (batch version) | Rescues only 1/37, 70 ms/image | ❌ Expensive and almost ineffective |
| Sliding window + edge-density pruning (8 scales × 5 ratios, top-30 per set) | Candidate-set ceiling +4 images, rescues only 4/37 | ⚠️ Works but far too little |
| Sliding window **theoretical** coverage (dense sweep over size / offset) | Covers 37/37 | ⚠️ But the true plate ranks a median of **44,014th** by edge density (window pool ≈ 250k) → unusable on its own |
| **Dark character row (16-point parameter sweep)** | Candidate-set ceiling **+5 images** (62 → 67) | ✅ Adopted, at a cost of 3.56 extra candidates per image |

The two sliding-window routes are especially worth recording: **100% coverage with zero selectivity**. The edge density of a real plate is not higher than that of background clutter, so a cascade of "coarse edge pre-filter then fine scoring" does not hold up on this image set.

#### B. Modifying the "scorer" (metric: `recall@1`)

| Route | `recall@1` | Verdict |
|---|---|---|
| Baseline (per-image min-max) | 51.5% | — |
| Score on an absolute scale (abs) instead of min-max | 52.5% | ❌ Only +1 image |
| hybrid (absolute × relative) | 51.5% | ❌ Ineffective |
| `LOC_AR_BASE` 2.0 → 2.4~3.6 | 53.5% | ⚠️ Works but small (+2 images) |
| `char` ceiling 6/8 + weight 0.40 | 54.5% | ⚠️ Works but small (+2 images) |
| Physical hard gates (`ar` / `area` / `fill` hard thresholds) | **47.5%** (−10.1 pt, cuts 13 previously correct images) | ❌ Complete failure |
| Calibrated Gaussian (positive distribution only) | **17.2%** | ❌ Collapse |
| Threshold gating (use the baseline score to decide whether to enable the dark character row) | Precision ceiling 37.5%, and misses 1 image | ❌ 1 of the rescued candidates has a baseline score of 0.904 |
| Dark character row + **old min-max** | 51.5% (`recall@k` +3 images, top-1 **+0**) | ❌ Dilution cancels it out |
| Multiplicative border penalty $(1-0.55\times b)$ | Wrongly kills 1 correct answer | ❌ Set to 0.0 |
| **Log-likelihood ratio, colour candidates only** | **58.6%** | ✅ LLR contributes +7.1 pt |
| **+ Dark character row** | **62.6%** | ✅ The dark generator contributes a further +4.0 pt |

> Note: the percentages in table A are measured at the **candidate-set level** (credit if GT appears among the candidates), while `recall@1` in table B requires the top-ranked candidate after **full ranking** to be correct; the two cannot be compared directly.
> In table A, the denominator 37 of "rescues n/37" is 99 − 62, i.e. the number of images the colour-method candidate set fails to box.

**Three failures especially worth recording**:

1. **Dark character row + old min-max = net gain of 0.** This is the pivot of the whole improvement route: the new generator rescues 5 images (at the candidate-set level), but having more candidates dilutes the min-max and degrades images that were previously correct. Without understanding this, one would misjudge the generator as ineffective and abandon it.

2. **Physical hard gates**: intuitively "a plate must be wide and flat, and its area fraction must lie within some range", but under oblique capture the aspect ratio given by `minAreaRect` is severely compressed, and the hard thresholds end up cutting 13 correct answers. The lesson is that **soft scoring beats hard constraints**, because the former tolerates a few extreme values.

3. **Calibrated Gaussian**: modelling the positive distribution only looks more "pure", but measured it collapses to 17.2%. The reason is that the positive class is too concentrated on `contrast` ($\sigma = 0.1297$), so any slightly deviating candidate is judged impossible — **without a contrast distribution one cannot judge how severe a "deviation" is**. This is the key reason for adopting a likelihood *ratio* rather than a *one-sided density*.

### 4.5 Cross-Validation

The difference between single splits is too large (after the change, train 45.6% vs valid 61.3%) to support a conclusion. We therefore re-ran the experiment at the candidate-set level with 5 folds and 20 repetitions (100 test splits in total), re-estimating the parameters fold by fold (this experiment depends only on candidate features and is independent of the OCR code):

| Candidate set | Mean top-1 | Between-fold SD | 5%–95% interval | `recall@k` |
|---|---|---|---|---|
| Colour mask only + LLR | 55.6% | 9.8% | [39.8%, 70.2%] | 60.7% |
| **+ Dark character row** | **59.0%** | 9.0% | [45.0%, 73.7%] | **64.2%** |

Two conclusions:

1. The **+3.4 pt contribution of the dark character row is confirmed by cross-validation**, not a fluke of a single split.
2. A between-fold standard deviation as high as 9–10 pt shows that **any claim reporting only a single split is untrustworthy**. This report therefore always presents both the whole-dataset and the cross-validation figures.

A side measurement: `NMS_IOU` between 0.3 and 0.8 has **no effect whatsoever** on the results, so the default of 0.60 is kept.

---

### 4.6 Different Denominators: Why One Pipeline Produces Several Percentages

Several different "accuracy" figures appear across the sections of this project, and they are easily mistaken for contradictions. Their denominators are in fact different sets, answering different questions:

| Denominator | Definition | Images | Exact plates | What question it answers |
|---|---|---|---|---|
| **Full evaluable set** | 99 annotated images, excluding 1 `unreadable` | **99** | 50 (**50.5%**) | The end-to-end capability of the whole pipeline (§4.2 and §7 use this) |
| **With output** | Passes the localisation confidence threshold, produces a rectified crop, and at least one of the two OCR paths emits a non-empty string | **71** | 50 (**70.4%**) | Once localisation succeeds and something is actually emitted, how much recognition capability remains |
| **Rectified crops produced after the change** | Passes the localisation confidence threshold and actually produces a 480×140 rectified crop | **72** | 50 (**69.4%**) | The same thing counted as "how many crops were cut", used for comparison with the before case |
| **Rectified crops produced before the change** | As above, but with the pre-change localisation (min-max, threshold 0.60) | **72** | 43 (**59.7%**) | The same denominator before the change |

The denominator shrinks from 99 to 72 because **27 images are stopped by the localisation confidence threshold** (below 0.50, path `none`, producing no rectified crop at all). It then shrinks from 72 to 71 because **1 image passes the threshold and does produce a rectified crop, but both OCR paths emit empty strings** (`PY7567`, path `selfsplit+fallback`). That image was not blocked by the threshold, so it must be counted separately and cannot be merged into the 27.

#### Relationship to the 78-image denominator in notebook §9

The B-line OCR evaluation in §9 of the delivered notebook uses **78 images** with 38 exact plates (48.7%). This figure matches none of the rows above, for two reasons that must be stated clearly:

1. **It is tied to the pre-change localisation threshold.** 78 is "the images that passed under the then-current threshold of 0.60", whereas the localisation change in this report has replaced the threshold with 0.50 (⇔ LLR ≥ 2.0). Once localisation changes, the set that passes changes, so 78 and 71 cannot be compared directly.
2. **It is the cumulative result of exports across versions, not the output of a single rerun.** The export tool only writes files and never deletes old ones, so 95 rows accumulated; excluding 17 rows of old-threshold residue (their top-1 scores of 0.457–0.597 are all below 0.60, and 0/17 are read correctly) gives 78.

The correct reading is therefore: **the 48.7% in §9 is the "before" OCR baseline, while the 50.5% in §4.2 of this report is the "after" end-to-end result**, the two differing by one localisation version. For a strict comparison, one should compare improvements under the same denominator:

| Denominator | Before | After | Change |
|---|---|---|---|
| Full evaluable set (99 → 99) | 43.4% (43) | **50.5% (50)** | +7.1 pt |
| Rectified crops produced (72 → 72) | 59.7% (43) | **69.4% (50)** | +9.7 pt |
| With output (68 → 71) | 63.2% (43) | **70.4% (50)** | +7.2 pt |

All three rows use the same 99 images and the same code, differing only in "which set is used as the denominator", so **the three percentages must not be added or subtracted from one another**. The particularly easy mistake is comparing the "after" 70.4% (denominator 71, with output) against the "before" 59.7% (denominator 72, rectified crops): the +10.7 pt obtained by subtracting them mixes two definitions. Under the rectified-crop denominator the change is 59.7% → 69.4% (+9.7 pt); under the with-output denominator it is 63.2% → 70.4% (+7.2 pt).

What can safely be compared is the left and right cell within a single row. All three rows move in the favourable direction, by +7.1, +9.7 and +7.2 pt respectively; the "rectified crops produced" denominator shows the largest increase (+9.7 pt) because the number of rectified crops is exactly the same before and after the change (72 in both cases), so the denominator is unchanged while the number correct rises from 43 to 50 — **this is the cleanest comparison, free of the interference caused by a threshold change moving the denominator**.

> This is the only place in the report where we deliberately keep a "cross-version" figure. We chose to write it out clearly rather than delete it, because the 78 images in §9 are already public in the delivered notebook and readers will certainly see them.

## 5. Case Studies

Every figure in this section comes from the same single end-to-end run (`debug/_e2e_fresh.pkl`, 99 images), with no re-running after hand-picking. The images were generated automatically by `debug/_make_case_figs.py` into `report_figs/`.

### 5.1 Funnel Decomposition of Failure

| Stage | Images remaining | Loss at this stage |
|---|---|---|
| Evaluable images | 99 | — |
| Localisation top-1 correct (`IoU ≥ 0.5`) | 62 | **37 localisation failures** |
| and passes the localisation confidence threshold (LLR ≥ 2.0) | 58 | **4 localisation-correct but rejected by the threshold** |
| and the string is exactly correct | 46 | **12 pass the threshold but the string is wrong** |
| plus 4 more with localisation `IoU < 0.5` that still emit a correct string | **50** | Final correct count |

Three points:

1. **Of the 62 images with correct localisation, 16 die after extraction** (12 with a wrong string + 4 rejected by the threshold). This is consistent with the oracle conclusion in §4.3.
2. **The actual cost of the threshold is 1 correct answer.** The 4 images rejected by the threshold (`BL1558`, `HH6728`, `TU7800`, `WJ1102`, all with correct top-1 localisation) all fail even if let through; but the threshold additionally stops 1 image whose **top-1 localisation is wrong yet whose string would be correct** (`train_IMG_5396`), so accepting everything gives 51 correct while under the threshold it is 50. The threshold removes 22 outputs, of which 21 are false reports and 1 is a correct answer; that cost is discussed fully in §3.3.
3. There are 4 images with localisation `IoU < 0.5` that nevertheless output correctly: their top-1 box is slightly larger than or slightly offset from the GT but still contains the complete plate, so OCR is unaffected. This shows that `IoU` and "recognisability" are not fully aligned.

### 5.2 Success Cases

| # | Plate | Localisation source | Localisation score | Path | OCR confidence | Why it is worth recording |
|---|---|---|---|---|---|---|
| 1 | `PK3988` | color | 0.849 | selfsplit | 1.00 | Pushed aside by other candidates before the change; after the change read out completely via the hand-built segmentation path |
| 2 | `YE4079` | color | **0.994** | detect | 0.89 | Highest localisation score of all 99 images (LLR = 12.10, threshold 2.0) |
| 3 | `LG7783` | **dark** | 0.959 | selfsplit | 0.73 | **A success case for the dark character row**: top-1 obtained by the dark generator |
| 4 | `UM1492` | color | **0.687** | detect | 1.00 | **No output at all before the change, correct after**: a low-score but correct counterexample |

![Success case 1](report_figs/success_PK3988.png)
*Figure 1: `PK3988`. From left to right: input, top-1 detection box (green), extraction, geometric rectification, binarisation.*

![Success case 2](report_figs/success_YE4079.png)
*Figure 2: `YE4079`. Localisation score 0.994 (LLR = 12.10), the highest in the dataset, 0.002 above the runner-up.*

![Success case 3](report_figs/success_LG7783.png)
*Figure 3: `LG7783`. The contrast between the plate and the white body is extremely low; top-1 comes from the dark character row generator.*

![Success case 4](report_figs/success_UM1492.png)
*Figure 4: `UM1492`. Localisation score only 0.687 (threshold 0.50), yet the output is exactly correct.*

`UM1492` deserves particular attention: it proves that **a low score does not mean an error**. Before the change it fell below the threshold and produced no output; only after the change did it enter the acceptable range. Had we given up on all low-scoring candidates merely because their score was low, we would have thrown away correct answers for nothing. This is also the direct basis for setting the threshold at 0.50 rather than higher.

### 5.3 The Real Contribution and Cost of the Dark Character Row Generator

We must honestly separate the two sides of this improvement:

| Metric | Value |
|---|---|
| Images whose top-1 comes from the `dark` generator | 12 |
| of which the final string is correct | **2 (16.7%)** |
| Images whose top-1 comes from the `color` generator | 87 |
| of which the final string is correct | 48 (55.2%) |

**Interpretation**: the 12 images where the `dark` generator becomes top-1 are almost all difficult images where the colour method would have failed anyway (which is why only the dark generator reaches first place). Its role is **filling gaps**, not being the main force — if it were to replace the colour mask, accuracy would fall from 55.2% to 16.7%.

Its real contribution is at the **candidate level**: it brings 5 images back into the candidate set whose GT no colour threshold could box (62 → 67 images, see §3.2 / §4.4), and 4 of them survive into the top 5 after ranking. At the **output level**, it obtains top-1 and successfully outputs for 2 images (`LG7783`, `SR8930`). The three sets of numbers measure different stages and must not be added together.

This combination of "low generator precision but effective gap-filling" explains exactly why the scorer must tolerate low-precision candidates — and this in turn explains why the "physical hard gates" in §4.4 fail.

### 5.4 Challenging / Failure Cases

#### Case A: Single-character error under high confidence (`RDA2388` → `RDA2386`)

- **Localisation**: correct (score 0.934, obtained by the dark generator)
- **Output**: `RDA2386`, confidence **0.95**
- **GT**: `RDA2388` (the final `8` is read as `6`)

![Failure case A](report_figs/fail_RDA2388.png)
*Figure 5: `RDA2388`. Localisation, extraction and rectification are all correct; the error occurs in character recognition.*

**Diagnosis**: neither localisation nor preprocessing is at fault; the error comes purely from OCR. What is noteworthy is that **the confidence is as high as 0.95**, meaning the system is very "sure" of this wrong answer. This is the most dangerous kind of error: it is not stopped by a confidence threshold, and can only be caught by the post-processing character rules or by human review.

`8` and `6` are indeed highly similar at low resolution with slightly blurred strokes (see the binarised result in Figure 5).

#### Case B: Cross-border plate branch triggered incorrectly (`FV4026` → `粤Z4026港`)

- **Output**: `粤Z4026港`, confidence 0.43, path `detect_cn`
- **GT**: `FV4026`

![Failure case B](report_figs/fail_FV4026.png)
*Figure 6: `FV4026`. The scene contains both mainland-Hong Kong plates, and the pipeline's Chinese branch mistakenly outputs in cross-border plate format.*

**Diagnosis**: this image contains both a vehicle with a mainland–Hong Kong plate (blue-background `粤Z···港`) and a vehicle with a local Hong Kong plate (`FV 4026`). The top-ranked candidate lands on the **cross-border plate**. The `_is_dark_plate` test passes and the conditions for enabling the Chinese-character model are met, so the pipeline outputs `粤Z4026港` — the digits 4026 are in fact **read correctly**, they are just attached to the wrong plate format.

This is a **semantic-level failure**, not a pixel-level one: the system found a plate that genuinely exists, it simply chose the wrong target. Multi-plate scenes like this occur more than once in the dataset and deserve future handling.

#### Case C: Output completely garbled (`960GKF` → `TE4208`)

- **Output**: `TE4208`, confidence 0.60, path `detect`
- **GT**: `960GKF`

![Failure case C](report_figs/fail_960GKF.png)
*Figure 7: `960GKF`. Localisation failed and the extracted region is off the plate, so OCR reads the background texture as characters.*

**Diagnosis**: this is an example of **localisation failing without being stopped by the threshold**. The top-1 box does not cover the plate, but because its shape and contrast features are still acceptable it passes the LLR threshold, and OCR then forces the texture in that region into a string like `TE4208` that "looks legal".

In other words, **the LLR threshold rejects candidates that are "obviously not a plate", but not candidates that "look like a plate but are not"** — for example slogans on the body, stickers, or other vehicles' plates.

#### Case D: Missing leading character (`NZ8208` → `2 8208`)

- **Output**: `2 8208`, confidence 0.78, path `detect+fallback`
- **GT**: `NZ8208`

![Failure case D](report_figs/fail_NZ8208.png)
*Figure 8: `NZ8208`. The leading `N` is lost entirely during segmentation; the remaining characters are relatively correct.*

**Diagnosis**: this is a **missing character**, not format residue. The space in the middle of the string makes it tempting to say "just clean it up", but the measurements show otherwise:

- `postprocess('2 8208')` returns `('28208', False)` — **the space was removed long ago**; `_norm_post()` strips all non-alphanumeric characters.
- But it is simultaneously judged `valid=False` (`28208` has no letter prefix and does not match the Hong Kong plate format), and when both paths are invalid `read_plate()` **keeps the original output** (`text = fixed if ok else raw`). So the space is a by-product of the cleaned string being discarded — not a whitespace character that survived the cleaner.
- Even if the cleaned `28208` were forcibly kept, it would still be wrong; the character that is missing is `N`, not a space.

This class therefore cannot be rescued by post-processing: the character is no longer in the string, and no format rule can bring it back. Fixing it means going back to **upstream segmentation and cropping**: this case relies on `detect+fallback`, meaning neither path managed to take a boundary wide enough at the correct position, and the leading character was treated as plate frame or cropped off at the edge. It belongs to "length mismatch: 1 short" in the statistics table below, not to "same length".

**Statistical error classification** (21 wrong outputs after the change, classified automatically by string length and number of differing characters):

| Type | Images | Examples |
|---|---|---|
| Same length, only 1 character different | 2 | `RDA2388→RDA2386` (`8→6`), `VC3874→VC3074` (`8→0`) |
| Same length, 2–3 characters different | 3 | `VC6296→UG6296`, `XV7243→JX7243`, `BULLB→BU118` |
| Same length, almost entirely garbled | 1 | `960GKF→TE4208` (all 6 characters wrong, see Case C) |
| Length mismatch: 1 short | 7 | `YE2881→YE288`, `NZ8208→28208` (Case D), `LT963→NL63` |
| Length mismatch: 2 or more short | 6 | `ND7301→I` (5 short), `RC6826→32`, `NB7900→CQOO` |
| Length mismatch: 1 extra | 2 | `DM6368→DMA6368`, `FV4026→粤Z4026港` (Case B) |

The total is 2 + 3 + 1 + 7 + 6 + 2 = 21, matching the difference between "71 with output, 50 correct". It is worth noting that **length mismatches account for 15/21**, and among same-length errors only 2 truly differ by a single character (`8` read as `6` or `0`). This shows that the main loss is not "misreading a character" but rather **the segmentation stage cutting too much or too little overall** — consistent with the diagnosis of Case D, and it also explains why §6.4 places the improvement focus on character recognition rather than post-processing.

In addition, after the change 28 images still produce no output at all. Split into two non-exclusive views:

- **By cause**: 27 fail the localisation confidence threshold (path `none`), and 1 (`PY7567`) passes the threshold and produces a rectified crop, but both OCR paths emit empty strings.
- **By candidate set**: **the GT plate of 22 images is not in the top-5 candidates at all** — this is the capability boundary of the candidate generator, and no scorer however good can rescue them (21 of these are stopped by the threshold and 1 is `PY7567`); **the GT of another 6 images actually is in the top-5 candidates** but is ranked too low by the scorer and falls below the threshold (`YU4144`, `BL1558`, `HH6728`, `TU7800`, `WJ1102`, `MJ5541`).

This split has practical meaning: the bottleneck for the former lies in the candidate generator (the ceiling of the colour method is in §4.4 A, and no change of scorer can solve it), whereas only the latter is something the scorer or the threshold setting can address.

---

## 6. Discussion

### 6.1 Main Contributions

1. **We show that the bottleneck has moved from localisation to recognition.** The oracle experiment measures the pipeline's upper bound at 54.5%, while localisation `recall@1` already reaches 62.6% — **localisation capability now exceeds the load-bearing capacity of the recognition stage**. This gives subsequent optimisation a clear direction instead of allocating time by intuition.

2. **We replace heuristic normalisation with statistical inference.** The problem with per-image min-max is that the score depends on the number of candidates, which makes "add a new generator" — an operation that should be beneficial — harmful instead (measured `recall@1` net gain of 0). After switching to an absolute log-likelihood ratio, the same new generator immediately yields a +4.0 pt contribution.

3. **The improvement is fully reflected end-to-end.** +11.1 pt in localisation produces +7.1 pt end-to-end, gaining 7 correct plates and losing 0, with coverage rising at the same time — precision was not raised by under-reporting.

4. **A complete ablation record.** 18 routes, 11 refuted, including 2 cases that are "intuitively right but measurably the opposite" (physical hard gates, calibrated Gaussian). These results are equally valuable to later researchers.

### 6.2 Why the Classical Approach Rather Than Deep Learning

Beyond the course rule, this is also a technical choice worth defending:

- **Interpretability**: the score of each candidate decomposes into six per-feature contributions (`ar` / `area` / `fill` / `edge` / `contrast` / `char`), and the self test prints this decomposition table directly. When an emblem or a bright body patch is ranked first by mistake, we can point to **which feature** caused it, rather than merely knowing that "the model is wrong" — a diagnostic capability that does not exist in an end-to-end model.
- **No large-scale annotation needed**: 99 images cannot train a reliable detector (we evaluated this at the design stage; a CNN is extremely prone to overfitting with so little data).
- **Few parameters**: the entire scorer has 38 scalars (20 Gaussian parameters + 18 cumulative proportions), all estimated by maximum likelihood in a single pass, with no iteration.

But we must also acknowledge the cost: **the ceiling of the classical approach is clearly lower on the hard subset** (20.0% vs normal 53.9%). And the oracle experiment shows that even with perfect localisation the hard subset reaches only 20.0% — meaning the difficulty of that subset comes mainly from recognition (plates too small, overexposed, occluded), not from localisation.

### 6.3 Limitations

| Limitation | Concrete manifestation | Impact |
|---|---|---|
| Small dataset | 99 evaluable, between-fold SD 9–10 pt | The confidence intervals of all figures are wide; small differences should not be over-interpreted |
| Single dataset | All images come from one collection batch, with no cross-dataset validation | Generalisation to other cameras / regions is unknown |
| Poor hard-subset performance | 20.0% vs normal 53.9%, and the oracle is likewise only 20.0% | Small plates, strong glare and occlusion have no effective solution under the classical approach |
| Depends on EasyOCR | The character recognition stage uses an off-the-shelf model | Although segmentation is our own, the final accuracy is bounded by it |
| The status of statistical inference | Maximum likelihood estimation of 38 scalars | Strictly speaking this is still "learning parameters from data", disclosed voluntarily in §1.3 |
| Multi-plate scenes | May choose the wrong target when an image contains several plates (§5.4 Case B) | Target selection is currently unhandled |

### 6.4 Future Work (Ordered by Expected Return)

1. **Improve character recognition**: this is the only real bottleneck. The oracle upper bound is only 54.5%, while localisation already supplies 62.6% of usable input. Concrete directions:
   (a) add a character-width consistency check during segmentation to reduce truncation and extra characters — this is the highest-return item, because 15 of the 21 errors are length mismatches (§5.4);
   (b) build post-processing rules or a second-pass recheck for the same-length confusions actually observed: `8/6`, `8/0`, `L/1`, `B/8`, `V/U`, `C/G` (`8` read as `6` or `0` occurs 2 times, `L→1` occurs 2 times, the rest once each).
2. **Fix the fallback branches**: all fallback paths together cover 8 images, with only 1 correct (12.5%), and `selfsplit+fallback` in particular is wrong on all 5. Fallback still gives an answer when there is no better evidence; it should instead lower the confidence explicitly when it fires, or abandon the output entirely.
3. **Multi-plate target selection**: the current approach takes the highest-scoring candidate and does not consider multiple valid plates in the same scene.
4. **Expand the dataset**: 99 images are insufficient to support conclusions with narrow confidence intervals.

   **One direction evaluated but not adopted**: an earlier design considered "force-strip whitespace in post-processing and check the length". Case D in §5.4 has already ruled this out by measurement: `_norm_post()` strips every non-alphanumeric character anyway (`'2 8208' → '28208'`), so whitespace is never the issue; and a length check on the cleaned string can only tell you that it does not match the format — it cannot bring back a missing character. This item is therefore no longer listed as future work, and the focus returns to upstream segmentation and cropping.

---

## 7. Conclusion

This project completes a full recognition pipeline for Hong Kong license plates using purely classical computer vision, with all four mandatory stages implemented by ourselves (character recognition being hand-built segmentation + integrated OCR). The localisation stage reaches `recall@1 = 62.6%` with a mean best `IoU = 0.546`, and the end-to-end exact-plate accuracy is 50.5%.

At the methodological level, we replace per-image min-max normalisation with a naive Bayes log-likelihood ratio, resolving the internal contradiction in which "adding a new candidate generator lowers accuracy", and raising localisation `recall@1` from 51.5% to 62.6% and end-to-end from 43.4% to 50.5% (gaining 7 correct and losing 0). We confirm with 5-fold × 20 cross-validation that the contribution is not overfitting.

The core contribution of this report is not the numbers themselves but **determining the location of the bottleneck through reproducible experiments**: the oracle localisation experiment proves the pipeline's upper bound is 54.5%, while localisation capability already reaches 62.6%. This allows us to conclude unambiguously that **the task of the localisation stage is complete, and subsequent optimisation must turn to character recognition**. The complete ablation record (18 routes, 11 refuted) is retained as a reference for future improvement.

---

## Appendix A: How to Reproduce

```bash
# Environment
# requirements.txt: numpy, opencv-python-headless, pandas, easyocr, torch
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Full pipeline (development version)
jupyter notebook notebooks/lpr_dev.ipynb

# Localisation: the three settings (old min-max / LLR / LLR + dark)
python debug/_loc_3way.py

# End-to-end: before / after / oracle
python debug/_e2e_before.py    # colour candidates + min-max, threshold 0.60
python debug/_e2e_fresh.py    # current settings
python debug/_e2e_oracle_fresh.py    # feed the GT plate box directly

# Cross-validation (candidate-set level, 5 folds × 20 repetitions)
python debug/loc_cv.py

# Ablation experiments
python debug/loc_dark_sweep.py    # dark character row, 16 parameter sets
python debug/loc_ab_dark.py    # net A/B effect of adding the dark generator
python debug/loc_iter2_gates.py    # physical hard gates (failed case)
python debug/loc_iter3_calib.py    # statistically calibrated scoring

# Case figures
python debug/_make_case_figs.py    # outputs to report_figs/
```

## Appendix B: Key Constants

```python
# Dark character row candidate generator
LOC_DARK_V_MAX, LOC_DARK_S_MAX = 70, 200
LOC_DARK_OPEN_K, LOC_DARK_CLOSE_K = 3, (35, 9)
LOC_DARK_BIG_FRAC = 0.02
LOC_DARK_AR_RANGE, LOC_DARK_FILL_MIN = (1.2, 7.5), 0.30
LOC_DARK_MIN_AREA_FRAC, LOC_DARK_MIN_SIDE = 0.0015, 12

# Naive Bayes LLR (fit on 68 train images; the 31 valid ones excluded)
LOC_LLR = {
    'ar':       ((1.1716, 0.3832), (0.9953, 0.5299)),
    'area':     ((-4.2220, 1.0659), (-5.9536, 1.7936)),
    'fill':     ((-0.3157, 0.2487), (-0.7257, 0.2683)),
    'edge':     ((-2.0020, 0.3986), (-2.1510, 1.0383)),
    'contrast': ((4.3889, 0.1297), (3.9219, 0.5589)),
}
LOC_LLR_CHAR = {0:(1.0000,1.0000), 1:(0.9672,0.3069), 2:(0.9344,0.0947),
                3:(0.8689,0.0392), 4:(0.8361,0.0218), 5:(0.7869,0.0125),
                6:(0.7049,0.0065), 7:(0.2951,0.0044), 8:(0.0492,0.0027)}
LOC_LLR_MAP_C, LOC_LLR_MAP_K = 2.0, 2.0
LOC_LLR_BORDER_PENALTY = 0.0
LOC_ACCEPT_SCORE = 0.50      # equivalent to LLR >= 2.0
```

## Appendix C: AI Tool Usage Statement

The complete AI usage disclosure table for this project is at the beginning of the delivered notebook, divided into two sections by member (`## AI 使用聲明（Ho Nok Hei）` and `## AI 使用聲明（Li Chi Shing）`), with the columns "work component / my input to the AI / the AI's input and output / what I verified / my final decision / deliverable", recording each work component row by row. **This appendix does not reproduce those two tables**; it adds only the four rows directly relevant to this report, to avoid the same disclosure being written in two places and drifting out of sync.

| Work directly related to this report | The AI's input and output | What I verified |
|---|---|---|
| Design and code for the localisation improvements (LLR scorer, dark character row generator) | Proposed several candidate routes under the "no trainable weights" constraint, and produced the scorer and generator code | Tested all 18 routes one by one; the 11 refuted ones remain in §4.4; the final figures come from local reruns |
| Measurement scripts (`debug/_e2e_*.py`, `_loc_3way.py`, `_make_case_figs.py`) | Produced the end-to-end, oracle and A/B measurements plus the case-figure generator | Rerunning the same setting twice gives identical results (determinism test); the three sets of figures reconcile with one another |
| The Chinese draft of this report, its English translation, and the number checking | Wrote the full text from the measured results, translated it into English without changing any figure, and volunteered data unfavourable to us | Every table figure was re-checked against script output; this round additionally corrected 12 inconsistent figures or wordings (see points 2 and 4 below); the English version was compared against the Chinese one row by row (175 table rows, same numbers) |
| References and terminology | Explained the principles and applicability conditions of each method | Kept only statements that this project's measurements can support; deleted anything unverifiable |

Four points must be stated plainly, because they affect how the report's credibility should be read:

1. **Every figure in this report is the result of an actual local execution**, not an estimate and not data quoted from others. The hardware is CPU (no GPU); end-to-end takes about 0.92–1.3 s per image.
2. **At one stage we used stale cached data.** The pickle cited in the first draft was the output of an older version of the code, differing from the current code by 47 images. On discovering this we **re-measured the entire batch** and discarded all the old figures. This is also why §4.3's "oracle upper bound 54.5%" differs from the "62.6%" of an earlier version. We chose to write this into the report rather than keep only the corrected results.
3. **The architectural decisions, method choices and final judgements in the report are the responsibility of our group members.** What the AI assisted with is implementation and measurement, not judgement; every adopted route was decided by a member after seeing the measured figures.
4. **A section-by-section recomputation was carried out before finalising.** All table figures were re-checked against script output, correcting 12 places that did not match the measurements or were inconsistent with one another, for example: §4.6 originally described "the 28 images without output" as "27 stopped by the threshold + 1 on the `detect_cn` path", when in fact it is "27 stopped by the threshold + 1 that passes the threshold but whose OCR emits nothing"; §4.4 originally labelled 67.7% as the ceiling of the colour method, when in fact 67.7% is the candidate-set ceiling after adding the dark generator and the colour method itself is 62.6%; the error classification table in §5.4 was originally 9/6/6, when in fact automatic classification by string length gives 2/3/1/7/6/2. These corrections are all based on script output, and every corrected figure can be reproduced with the commands in Appendix A.