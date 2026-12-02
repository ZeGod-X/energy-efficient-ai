# Improving predictions from your laptop camera

The ResNet-18 teacher and MobileNetV2 student classify the ten CIFAR-10 categories. The browser app also uses a separate on-device face detector and general object detector: faces or people are reported as `Human`, supported COCO objects are named, and objects outside CIFAR-10 are marked as unsupported instead of being presented as a confirmed CIFAR class. Face detection does not identify a person.

The classifiers were evaluated on CIFAR-10, not on laptop-camera photos. The app keeps the full image visible during classification, then compares both CIFAR-10 models on that same image. To measure or improve classifier accuracy for your camera setup, fine-tune on labeled photos and keep separate validation captures.

## Collect camera examples

Create this folder layout using the exact class names shown. Take varied photos with the laptop camera: different distances, lighting, backgrounds, and object positions. Use different captures for `train` and `val` so validation is not just another near-duplicate of a training photo.

```text
data/camera_dataset/
  train/
    airplane/       automobile/     bird/          cat/       deer/
    dog/            frog/           horse/         ship/      truck/
  val/
    airplane/       automobile/     bird/          cat/       deer/
    dog/            frog/           horse/         ship/      truck/
```

Aim for at least 50–100 training photos per class and 20 or more separate validation photos per class. The trainer has a lower minimum for a smoke run, but that is not enough for a reliable camera accuracy claim. Only include the ten CIFAR-10 classes; this model cannot identify arbitrary objects.

## Fine-tune and compare

From the project folder, run either model or both:

```bat
.\venv\Scripts\python.exe .\src\train_camera_model.py --model student --epochs 5
.\venv\Scripts\python.exe .\src\train_camera_model.py --model teacher --epochs 5
```

Training starts from the existing checkpoint, applies crop/flip/color augmentation, selects the best epoch using the held-out camera validation set, and saves separate files under `models\camera_adapted`. It does not overwrite the original CIFAR-10 checkpoints. On CPU, training can take a long time.

Export the adapted model(s) for the browser app:

```bat
.\venv\Scripts\python.exe .\scripts\export_student_onnx.py --checkpoint camera
.\venv\Scripts\python.exe .\scripts\export_teacher_onnx.py --camera-adapted
```

Then redeploy the updated `model` files with the Vercel static deployment. Compare the saved camera validation accuracies in `models\camera_adapted\student_camera_metrics.json` and `teacher_camera_metrics.json` before relying on a model. Do not tune on the validation photos; reserve them for the final comparison.

## What the live comparison reports

- Per-image teacher and student prediction, top three classes, confidence, and browser inference latency.
- A separate local person/face scan and COCO object scan, including an object label and visible detection box when found.
- Existing CIFAR-10 test accuracy, parameter count, model size, CPU latency, CPU process memory, and each model's input size.
- Camera validation accuracy remains “Not measured yet” until you collect and use a separate labeled camera validation set. Energy is not measured by this project yet.

Confidence is not a guarantee that a prediction is correct. The object detector covers its own COCO labels; the CIFAR classifiers cover only their ten classes. If detectors do not find a supported object or the classifiers disagree, treat the result as uncertain and use held-out camera validation results before relying on a model.
