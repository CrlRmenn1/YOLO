---
name: yolo-banana-leaf-classification
description: 'Build YOLO-based banana leaf disease classification workflows using Ultralytics, with an optional object-detection branch for lesion localization. Use when preparing data, training, tuning, validating, and exporting deployment-ready models.'
argument-hint: 'Optional: dataset path, class list, target device, or minimum metric targets'
user-invocable: true
---

# YOLO Banana Leaf Disease Classification

## Outcome
Produce a trained and reproducible YOLO banana leaf disease model with measurable quality gates, saved artifacts, and deployment-ready exports.

## Use When
- You need to train a banana leaf disease classifier from raw images.
- You may later need lesion localization via object detection.
- You want a repeatable process from data curation to deployment.
- You need explicit quality checks before accepting a model.

## Inputs To Confirm
- Dataset location and image ownership/usage rights.
- Starter class taxonomy for simple classification (recommended first pass): healthy, diseased.
- Expanded class taxonomy (optional second pass): healthy, black-sigatoka, fusarium-wilt, bacterial-wilt, nutrient-deficiency.
- Compute constraints (CPU, single GPU, multi-GPU).
- Minimum acceptance thresholds (default): top1 >= 0.90, macro-F1 >= 0.88, diseased-class recall >= 0.92.

## Mode Selection
Choose one mode at the start:
- Classification mode (default): predict leaf health/disease class from whole images.
- Detection mode (optional): localize disease lesions with bounding boxes.

Decision points:
- Start with classification mode if you only need disease labeling.
- Use detection mode only if your use case needs lesion location, count, or area.

## Workflow
1. Define the task and acceptance criteria.
2. Audit and prepare the dataset.
3. Build a reproducible training baseline for the selected mode.
4. Analyze errors and improve data/model settings.
5. Validate robustness and leakage risks.
6. Export, package, and document for deployment.

## Procedure

### 1) Define scope and targets
1. Confirm target classes and the expected inference context:
- Lab photos only or field photos with clutter.
- Controlled lighting or mixed outdoor lighting.
2. Set quantitative targets:
- Primary: top-1 accuracy and macro-F1.
- Secondary: per-class recall for critical diseases.
3. Decide deployment constraints:
- Latency budget.
- Model size limit.
- Runtime target (ONNX, TensorRT, or PyTorch).

Completion checks:
- Targets are written and testable.
- Class definitions are mutually exclusive.

### 2) Data curation and split strategy
1. Collect and clean images:
- Remove duplicates and near-duplicates.
- Remove corrupted, blurred, or label-ambiguous samples.
2. Standardize labels:
- Use one canonical class name per disease.
- Resolve synonyms before training.
3. Perform leakage-safe splits:
- Train/val/test split at plant, farm, or capture-session level when possible.
- Avoid placing near-identical shots across splits.
4. Balance classes:
- If strong imbalance exists, increase minority coverage or apply weighted sampling strategy.

Decision points:
- If class count per label < 100, prioritize data expansion before aggressive hyperparameter tuning.
- If domain shift exists (device/location), create a dedicated holdout test slice for that domain.

Completion checks:
- Split manifests are saved.
- Class distribution report exists for all splits.

### 3) Baseline training with Ultralytics YOLO
1. Create baseline experiment config:
- Fixed seed.
- Fixed image size.
- Versioned training command and package versions.
2. Train baseline model for selected mode.
3. Save artifacts:
- Best checkpoint.
- Metrics summary.
- Confusion matrix.
- Training plots.

Example command patterns:
- Classification: `yolo classify train model=yolo11n-cls.pt data=<dataset_root> imgsz=224 epochs=80 batch=32 lr0=0.01 seed=42 project=runs/banana name=baseline-cls`
- Detection: `yolo detect train model=yolo11n.pt data=<data_yaml> imgsz=640 epochs=120 batch=16 lr0=0.01 seed=42 project=runs/banana name=baseline-det`

Decision points:
- If training and validation both underfit, increase capacity or epochs.
- If training improves but validation plateaus early, reduce overfitting with augmentation/regularization and stronger data variety.
- If using detection mode and small lesions are missed, increase image size and verify annotation quality.

Completion checks:
- Baseline run is reproducible.
- Results are archived with run ID and config.

### 4) Error analysis and targeted iteration
1. Rank top error types:
- Classification mode: confusion pairs from confusion matrix.
- Detection mode: false negatives by object size, confidence, and class.
2. Inspect false positives/false negatives for top error types.
3. Apply targeted improvements:
- Add representative samples for confused classes.
- Adjust augmentation to simulate real deployment conditions (brightness, blur, perspective).
- Tune learning rate, weight decay, and image size.
4. Re-run controlled experiments one change at a time.

Decision points:
- If one class recall is consistently poor, improve class-specific data before architecture changes.
- If errors are background-driven, crop/segment preprocessing or stronger background diversity may be needed.
- If detection mode has duplicate boxes, tune NMS and confidence thresholds.

Completion checks:
- Every new run has a single hypothesis and clear expected effect.
- Performance deltas are tracked against baseline.

### 5) Robustness and reliability validation
1. Evaluate on untouched test set.
2. Test stress slices:
- Low light.
- Motion blur.
- Partial leaf visibility.
- Device/camera variation.
3. Compare metrics to thresholds:
- Classification mode: top1, top5, macro-F1, per-class recall.
- Detection mode: mAP50, mAP50-95, per-class recall/precision.
4. Calibrate confidence threshold if downstream workflow uses confidence gating.

Decision points:
- If macro-F1 passes but critical disease recall fails, reject model and iterate.
- If confidence is miscalibrated, add temperature scaling or threshold tuning.
- If detection mAP passes but lesion recall is low for critical disease, reject and improve annotation/data coverage.

Completion checks:
- Test report includes mode-appropriate metrics and per-class breakdown.
- Failure modes are explicitly listed.

### 6) Export and handoff
1. Export best model to required runtimes.
2. Validate exported model parity against PyTorch baseline.
3. Package deployment bundle:
- Model file(s).
- Class mapping file.
- Preprocessing spec (resize, normalization).
- Inference example.
4. Document retraining trigger rules:
- Data drift thresholds.
- Performance regression thresholds.

Completion checks:
- Exported artifact passes parity check.
- Inference contract is documented and versioned.

## Recommended Project Outputs
- Dataset manifest files for train/val/test.
- Experiment log table (run, change, metrics).
- Final test evaluation report.
- Deployment README with exact inference pipeline.

## Quality Gate (Ship/No-Ship)
Ship only if all are true:
- Primary thresholds met for selected mode.
- Critical disease recall thresholds met.
- No leakage evidence in split design.
- Export parity verified.
- Reproducibility confirmed from saved config and seed.

## Troubleshooting Heuristics
- Validation much worse than training: check leakage assumptions, overfitting, and class imbalance.
- Random high confidence failures: audit labels first, then calibration.
- Good lab results but poor field performance: add field-domain data and validate by domain slice.

## Example Prompts
- Build a simple binary YOLO classifier (healthy vs diseased) for banana leaves using dataset at <path>.
- Analyze confusion matrix and suggest the next three highest-impact data improvements.
- Tune training for higher recall on black-sigatoka while keeping macro-F1 above target.
- Export the best model to ONNX and verify prediction parity on a sample batch.
- Switch this workflow to object detection and list the required dataset and metric changes.
