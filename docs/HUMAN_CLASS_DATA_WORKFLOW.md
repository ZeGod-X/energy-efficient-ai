# Adding a Human output class

## Current model status

The current teacher and student are ten-output CIFAR-10 classifiers. CIFAR-10 contains airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck; it has no Human label. The browser also runs a separate face/person detector. That detector result is not a classifier output. The current checkpoints and ONNX manifests remain ten-class models and have not been trained to classify Human.

The repository CIFAR-10 archive has the official train and test images for those ten classes. There is no labeled human-photo set, no human train/validation/test split, and no labeled camera dataset in the repository or the checked project data folder. The three example images are airplane, automobile, and frog examples.

## Data needed

Supply a labeled Human image collection with permission for model training and evaluation. Include both faces and full or partial people, with varied ages, skin tones, clothing, poses, distances, lighting, backgrounds, and camera quality. Avoid collecting or committing private camera images. Use only images you are authorized to use.

As a useful starting point (not a guarantee of accuracy), aim for at least 500 training, 100 validation, and 200 test images. Hold out different people and capture sessions in each split; near-duplicate frames, bursts, and the same person/scene must not cross split boundaries. A pseudonymous group manifest is needed so the split can be audited without recording names:

```text
data/human_dataset/
  train/  # human images used for model fitting
  val/    # different people/sessions used for checkpoint selection
  test/   # untouched human images used once for final evaluation
  groups.csv
```

`groups.csv` columns: `split,filename,person_group,capture_group`. `filename` is a path relative to `data/human_dataset/`, such as `train/person_0001.jpg`. Use random pseudonymous group IDs, not names or contact details. The validator checks file coverage, image readability, exact duplicate content across splits, and person/capture group leakage. It cannot determine whether visually similar people/scenes were assigned to separate groups, so the split still needs a human review.

Do not put test images in training. Do not use the CIFAR-10 official test images for training or head selection. Keep the official CIFAR test split for measuring the ten existing object classes; make a separate held-out Human test set.

## Training and verification workflow

1. Provide `data/human_dataset/` in the structure above. Keep private/unlicensed images out of Git and deployment assets.
2. Run `python scripts/validate_human_dataset.py`. Resolve every error and review the split groups before training.
3. Implement a custom **CIFAR-10 + Human (11-class)** training path. Expand each existing model head while copying its ten existing output rows by class name; initialize a separate Human row and fine-tune using CIFAR-10 training images plus the Human training split. Select checkpoints using validation data only.
4. Evaluate each chosen checkpoint once on all ten official CIFAR-10 test classes and the untouched Human test set. Report overall and per-class accuracy, confusion matrix, model file size, CPU/device latency, and the conditions used. Camera performance must be reported separately from CIFAR test performance.
5. Export both models with the same explicit 11-label order in their checkpoint metadata, ONNX outputs, and browser manifests. Confirm the browser reads labels from those manifests and that the separate face/person detector never supplies a classifier label or confidence.
6. Test portrait, landscape, and square uploads; camera preview/capture where available; all eleven labels; repeated uploads; both model outputs; failure/retry behavior; and mobile layout before deployment.

The existing `src/train_camera_model.py` only fine-tunes the ten existing labels and has no separate test split. It must not be used as-is for this 11-class task. The existing exporters and browser manifests also describe ten classes. No 11-class training or deployment is claimed until the data exists and the expanded models pass the evaluation above.
