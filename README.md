# Energy-Efficient Deep Learning for Edge Devices

**Explore edge-friendly deep learning by comparing a ResNet-18 teacher with a smaller MobileNetV2 student on CIFAR-10.** The browser app runs ONNX models locally and uses a separate detector to report people and common objects.

**Live app:** [energy-efficient-ai.vercel.app](https://energy-efficient-ai.vercel.app) · **GitHub:** [ZeGod-X/energy-efficient-ai](https://github.com/ZeGod-X/energy-efficient-ai)

The browser preprocessing resizes each image to the model's square input, matching the `Resize((size, size))` transform used in training and CIFAR-10 evaluation. The source image preview keeps its original aspect ratio; only the classifier input is resized.

## What you can do

- Upload an image or capture a camera frame, then compare the teacher and student predictions side by side.
- See each model’s top classes, confidence, and live browser inference time.
- See the separate detector’s result and bounding box. This detector does not change the teacher’s or student’s prediction.
- Review the recorded CIFAR-10 baseline in `results/model_comparison.json` and the December 5 repeat run in `results/reproduction_2026-12-05.json`. Both reports include per-class scores and confusion matrices.
- Fine-tune either classifier for camera photos using the guide in [`docs/CAMERA_FINE_TUNING.md`](docs/CAMERA_FINE_TUNING.md).

## Edge-device efficiency comparison

| Factor | Teacher · ResNet-18 | Student · MobileNetV2 |
| --- | ---: | ---: |
| Peak RAM (isolated process, includes runtime) | 388.79 MiB | 316.46 MiB |
| Model storage (checkpoint) | 42.71 MiB | 8.76 MiB |
| Energy per inference | Not measured | Not measured |
| CIFAR-10 test accuracy | 93.09% | 79.19% |
| CPU PyTorch latency per image | 26.58 ms | 14.64 ms |

Test accuracy, checkpoint storage, and CPU latency are from the recorded PyTorch CPU run with 14 threads; latency uses batch size 1 and each model's deployed input size. RAM is measured separately in fresh model processes on this Windows workstation; peak working set includes Python/PyTorch runtime memory, not only model allocations. The student used less process RAM and checkpoint storage and had lower CPU latency in these runs, while the teacher had higher CIFAR-10 test accuracy. Energy was not measured because no readable energy counter or plug-in meter reading was available. See [`docs/RESOURCE_MEASUREMENT.md`](docs/RESOURCE_MEASUREMENT.md) for the repeatable RAM benchmark and whole-device power-meter procedure. Browser performance also depends on the device and ONNX/WASM runtime.

To repeat the isolated RAM and supported energy-counter measurement, run `.\\.venv\\Scripts\\python.exe .\\src\\measure_resources.py --inference-runs 1000`. It writes `vercel-site/results/resource_measurement.json`. For whole-device energy, use a plug-in meter and follow [`docs/RESOURCE_MEASUREMENT.md`](docs/RESOURCE_MEASUREMENT.md).

## Project layout

| Folder or file | Purpose |
| --- | --- |
| `vercel-site/` | Canonical browser app, ONNX models, manifests, and Vercel configuration |
| `src/` | Dataset, training, evaluation, and benchmark code |
| `scripts/` | Export trained checkpoints to browser-ready ONNX files in `vercel-site/model/` |
| `models/` | PyTorch teacher/student checkpoints and their metadata |
| `results/` | Reproducible CIFAR-10 comparison report |
| `examples/images/` | Small sample images for trying the web app |
| `datasets/CIFAR-10-all-images.zip` | All 60,000 CIFAR-10 images as individual PNGs, stored with Git LFS |
| `docs/` | Camera fine-tuning instructions |
| `requirements.txt` | Python package versions used by the project |

## Try the web app locally

You need Python 3 installed. From the repository root, run:

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory vercel-site
```

Open <http://127.0.0.1:8000>. Camera access is available on localhost after you allow it in your browser. The app downloads ONNX Runtime and detector assets from their configured external hosts; an internet connection is needed for those assets.

On Windows, `run_model_checker.bat` starts the same local app.

## Set up Python and the dataset

Create an environment and install the pinned packages:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The repository includes [`datasets/CIFAR-10-all-images.zip`](datasets/CIFAR-10-all-images.zip), containing all 60,000 images as individual 32×32 PNGs in train/test and class folders. This large ZIP is stored with [Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage); install Git LFS and run `git lfs pull` after cloning to download it.

The original CIFAR-10 Python batches needed by the training and benchmark scripts are separate from that image ZIP and are not tracked in Git. They are ignored locally. Download/check those batches with:

```powershell
.\.venv\Scripts\python.exe .\src\check_dataset.py
```

This command downloads the dataset if it is missing. The official dataset page describes its classes and sample images: [CIFAR-10 by Alex Krizhevsky](https://cave.cs.toronto.edu/kriz/cifar.html).

## Reproduce the model comparison

After the local CIFAR-10 test split is present, run:

```powershell
.\.venv\Scripts\python.exe -B .\src\benchmark_models.py
```

The benchmark uses the local official test split with `download=False`, evaluates both checkpoints on the same 10,000 images, and writes `results/model_comparison.json`. It reports accuracy, per-class accuracy, a confusion matrix, parameter count, model size, and CPU timing. Energy use is marked **not measured** because no compatible power sensor was available.

The latest recorded baseline is 93.09% for the teacher and 79.19% for the student on CIFAR-10. These are dataset scores, not a promise that every camera image will be classified correctly.

## Export updated ONNX models

After changing or fine-tuning a PyTorch checkpoint, export it for the browser app:

```powershell
.\.venv\Scripts\python.exe .\scripts\export_student_onnx.py --checkpoint ce
.\.venv\Scripts\python.exe .\scripts\export_teacher_onnx.py
```

The scripts write the ONNX files and manifests into `vercel-site/model/`, the single browser-serving location. Use the camera fine-tuning guide before exporting camera-adapted checkpoints.

## Deploy to Vercel

Set the Vercel project’s Root Directory to `vercel-site/`, then deploy the production branch or run the Vercel CLI from that folder after linking the project. The `.vercel` directory and its local environment files are deliberately excluded from Git.

## Notes and limitations

- The current classifiers know only CIFAR-10’s ten labels. A separate detector can report `Human`; that result is not a teacher/student classification. A custom 11-class CIFAR-10 + Human model is **not trained yet** because no labeled human image set is present. See [`docs/HUMAN_CLASS_DATA_WORKFLOW.md`](docs/HUMAN_CLASS_DATA_WORKFLOW.md) for the required splits and training/evaluation process.
- CIFAR-10 uses small 32×32 source images. Real-world camera photos can look different, so use separate, labeled camera photos to measure camera performance.
- Camera validation accuracy is not reported until a camera dataset is collected and evaluated.
- Confidence is the model’s score for its own prediction; it is not a guarantee of correctness.
- Images are processed in the browser. The configured MediaPipe package may send usage metrics; see its provider documentation for details.
