const CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"];
const $ = (id) => document.getElementById(id);
let selectedImage = null;
let studentSession = null;
let teacherSession = null;
let classificationBusy = false;
let imageRevision = 0;
let faceDetector = null;
let objectDetector = null;
let stream = null;
const VISION_VERSION = "1.2.3";
const VISION_ROOT = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VISION_VERSION}`;
const FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
const OBJECT_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite";
const COCO_TO_CIFAR = { airplane: "airplane", car: "automobile", bird: "bird", cat: "cat", dog: "dog", horse: "horse", boat: "ship", truck: "truck" };

function setStatus(kind, title, detail, badge) {
  const root = $("modelStatus");
  if (!root) return;
  root.className = `status-strip ${kind || ""}`;
  const icon = root.querySelector(".status-icon");
  const heading = root.querySelector(".status-copy b");
  const copy = root.querySelector(".status-copy span");
  const state = root.querySelector(".status-badge");
  if (icon) icon.textContent = kind === "ready" ? "✓" : kind === "error" ? "!" : "…";
  if (heading) heading.textContent = title;
  if (copy) copy.textContent = detail;
  if (state) state.textContent = badge;
}

async function loadOne(manifestPath) {
  const response = await fetch(manifestPath, { cache: "no-store" });
  if (!response.ok) throw new Error(`Missing model manifest: ${manifestPath}`);
  const manifest = await response.json();
  const inference = await window.ort.InferenceSession.create(`/model/${manifest.model}`, {
    executionProviders: ["wasm"],
  });
  return { inference, manifest };
}

async function loadModels() {
  try {
    if (!window.ort) throw new Error("The in-browser model runtime did not load.");
    window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
    const [studentResult, teacherResult] = await Promise.allSettled([
      loadOne("/model/manifest.json"), loadOne("/model/teacher_manifest.json"),
    ]);
    studentSession = studentResult.status === "fulfilled" ? studentResult.value : null;
    teacherSession = teacherResult.status === "fulfilled" ? teacherResult.value : null;
    if (!studentSession && !teacherSession) throw new Error("Neither classifier could be prepared. Refresh the page and try again.");
    let detectorReady = false;
    let detectorIssue = "";
    try {
      const { FilesetResolver, FaceDetector, ObjectDetector } = await import(`${VISION_ROOT}/vision_bundle.mjs`);
      const vision = await FilesetResolver.forVisionTasks(`${VISION_ROOT}/wasm`);
      faceDetector = await FaceDetector.createFromOptions(vision, {
        baseOptions: { modelAssetPath: FACE_MODEL_URL },
        runningMode: "IMAGE",
        minDetectionConfidence: 0.5,
      });
      objectDetector = await ObjectDetector.createFromOptions(vision, {
        baseOptions: { modelAssetPath: OBJECT_MODEL_URL },
        runningMode: "IMAGE",
        scoreThreshold: 0.4,
        maxResults: 5,
      });
      detectorReady = true;
    } catch (error) {
      detectorIssue = error.message || "People/object scan could not start.";
      console.error("People/object detector unavailable:", error);
    }
    const formatAccuracy = (value) => Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "Not measured yet";
    $("studentCameraAccuracy").textContent = formatAccuracy(studentSession?.manifest.cameraValidationAccuracy);
    $("teacherCameraAccuracy").textContent = formatAccuracy(teacherSession?.manifest.cameraValidationAccuracy);
    const readyNames = [teacherSession && "teacher", studentSession && "student"].filter(Boolean).join(" and ");
    setStatus("ready", `${readyNames} model${readyNames.includes("and") ? "s are" : " is"} ready`, detectorReady
      ? "Images are scanned locally. Available model results appear below."
      : "Classifier results are available; the separate people/object scan could not start.",
    detectorReady ? "READY TO COMPARE" : "CLASSIFIERS READY");
    $("classifyButton").disabled = !selectedImage;
  } catch (error) {
    setStatus("error", "Models could not start", "Refresh the page and try again. If the issue continues, check your connection and reload.", "RELOAD TO RETRY");
    $("classifyButton").disabled = true;
    console.error("Model load failed:", error);
  }
}

function activateTab(name) {
  document.querySelectorAll(".tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.tab === name));
  $("uploadView").classList.toggle("hidden", name !== "upload");
  $("cameraView").classList.toggle("hidden", name !== "camera");
}

function showImage(file, sourceImage) {
  imageRevision += 1;
  const previousUrl = $("previewImage").dataset.objectUrl;
  if (previousUrl) URL.revokeObjectURL(previousUrl);
  selectedImage = sourceImage;
  clearDetectionOverlay();
  const objectUrl = URL.createObjectURL(file);
  $("previewImage").dataset.objectUrl = objectUrl;
  $("previewImage").src = objectUrl;
  $("fileName").textContent = file.name || "camera-frame.jpg";
  $("imageDimensions").textContent = `${sourceImage.naturalWidth || sourceImage.videoWidth}×${sourceImage.naturalHeight || sourceImage.videoHeight}`;
  $("previewWrap").classList.remove("hidden");
  $("dropzone").classList.add("hidden");
  $("resultState").textContent = "READY TO COMPARE";
  $("emptyResult").classList.remove("hidden");
  $("predictionResult").classList.add("hidden");
  $("classifyButton").disabled = classificationBusy || !(studentSession || teacherSession);
  setStatus("ready", "New image ready", "Press Compare both models to update the results for this image.", "READY TO COMPARE");
}

function useFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  if (file.size > 12 * 1024 * 1024) {
    setStatus("error", "That image is too large", "Choose an image smaller than 12 MB.", "IMAGE TOO LARGE");
    return;
  }
  const image = new Image();
  const loadUrl = URL.createObjectURL(file);
  image.onload = () => { showImage(file, image); URL.revokeObjectURL(loadUrl); };
  image.onerror = () => { URL.revokeObjectURL(loadUrl); setStatus("error", "Image could not be opened", "Try a JPG, PNG, or WEBP image.", "INVALID IMAGE"); };
  image.src = loadUrl;
}

function prepareImageTensor(image, size, manifest) {
  const width = image.naturalWidth || image.videoWidth;
  const height = image.naturalHeight || image.videoHeight;
  const scale = Math.min(size / width, size / height);
  const drawWidth = width * scale;
  const drawHeight = height * scale;
  const mean = manifest.normalization?.mean ?? [0.485, 0.456, 0.406];
  const std = manifest.normalization?.std ?? [0.229, 0.224, 0.225];
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.fillStyle = `rgb(${mean.map((channel) => Math.round(channel * 255)).join(",")})`;
  context.fillRect(0, 0, size, size);
  context.drawImage(image, (size - drawWidth) / 2, (size - drawHeight) / 2, drawWidth, drawHeight);
  const rgba = context.getImageData(0, 0, size, size).data;
  const channelSize = size * size;
  const data = new Float32Array(3 * channelSize);
  for (let i = 0; i < channelSize; i++) {
    data[i] = ((rgba[i * 4] / 255) - mean[0]) / std[0];
    data[channelSize + i] = ((rgba[i * 4 + 1] / 255) - mean[1]) / std[1];
    data[2 * channelSize + i] = ((rgba[i * 4 + 2] / 255) - mean[2]) / std[2];
  }
  return new window.ort.Tensor("float32", data, [1, 3, size, size]);
}

async function predict(model, image, size) {
  const input = prepareImageTensor(image, size, model.manifest);
  const inputName = model.manifest.inputName || model.inference.inputNames[0];
  const outputName = model.manifest.outputName || model.inference.outputNames[0];
  const start = performance.now();
  let outputs;
  try {
    outputs = await model.inference.run({ [inputName]: input });
    const elapsed = performance.now() - start;
    const output = outputs[outputName] ?? outputs[Object.keys(outputs)[0]];
    return { probabilities: softmax(output.data), elapsed };
  } finally {
    input.dispose();
    Object.values(outputs ?? {}).forEach((item) => item.dispose?.());
  }
}

function softmax(values) {
  const max = Math.max(...values);
  const exps = Array.from(values, (v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

function topThreeHtml(probabilities) {
  return Array.from(probabilities, (value, index) => ({ value, index }))
    .sort((a, b) => b.value - a.value)
    .slice(0, 3)
    .map(({ value, index }) => `<div class="live-top-row"><span>${CLASSES[index]}</span><b>${(value * 100).toFixed(1)}%</b></div>`)
    .join("");
}

function renderOne(prefix, result) {
  resetModelCard(prefix);
  const bestIndex = result.probabilities.indexOf(Math.max(...result.probabilities));
  const confidence = result.probabilities[bestIndex];
  $(`${prefix}Class`).textContent = CLASSES[bestIndex];
  $(`${prefix}Confidence`).textContent = `${(confidence * 100).toFixed(1)}%`;
  $(`${prefix}Top`).innerHTML = topThreeHtml(result.probabilities);
  $(`${prefix}Latency`).textContent = `${result.elapsed.toFixed(1)} ms`;
  return { label: CLASSES[bestIndex], confidence };
}

function resetModelCard(prefix) {
  $(`${prefix}ConfidenceLabel`).textContent = "confidence";
  $(`${prefix}RunLabel`).textContent = "LIVE INFERENCE";
}

function renderHumanInModelCard(prefix, report) {
  $(`${prefix}Class`).textContent = "Human";
  $(`${prefix}Confidence`).textContent = `${(report.score * 100).toFixed(1)}%`;
  $(`${prefix}ConfidenceLabel`).textContent = "detector confidence";
  $(`${prefix}Top`).innerHTML = '<div class="live-top-row"><span>Result source</span><b>Face/person detector</b></div><div class="live-top-row"><span>CIFAR classifier</span><b>Skipped</b></div>';
  $(`${prefix}RunLabel`).textContent = "CLASSIFIER NOT RUN";
  $(`${prefix}Latency`).textContent = "—";
}

function setHumanComparison(report, detectorMs) {
  $("factorTitle").textContent = "Human detection factors";
  $("factorSubtitle").textContent = "SHARED FACE / PERSON DETECTOR";
  $("factorColTeacher").textContent = "Observed result";
  $("factorColStudent").textContent = "How to interpret it";
  $("factorRows").innerHTML = [
    ["Detected label", "Human", "Shared face/person detector result"],
    ["Confidence", `${(report.score * 100).toFixed(1)}%`, "Detector confidence; not classifier confidence"],
    ["Detection source", "MediaPipe face/person detector", "One shared detector pass for this image"],
    ["Detector time", `${detectorMs.toFixed(1)} ms`, "Time for the shared face/object scan"],
    ["Teacher classifier", "Skipped", "People are outside its ten CIFAR-10 classes"],
    ["Student classifier", "Skipped", "People are outside its ten CIFAR-10 classes"],
  ].map(([factor, value, meaning]) => `<tr><td>${factor}</td><td>${value}</td><td>${meaning}</td></tr>`).join("");
  $("comparisonNote").textContent = "Detector time is one shared MediaPipe face/object scan. The confidence shown belongs to that detector; teacher/student CIFAR-10 accuracy does not measure human recognition.";
}

function setCifarComparison() {
  $("factorTitle").textContent = "Measured model comparison";
  $("factorSubtitle").textContent = "SAME CPU RUN · 14 THREADS";
  $("factorColTeacher").textContent = "Teacher · ResNet-18";
  $("factorColStudent").textContent = "Student · MobileNetV2";
  $("factorRows").innerHTML = [
    ["Test accuracy", "93.09%", "79.19%"],
    ["Parameters", "11.18M", '2.24M <span class="factor-win">−80%</span>'],
    ["Checkpoint size", "42.71 MiB", '8.76 MiB <span class="factor-win">−79%</span>'],
    ["CPU PyTorch latency¹", "26.58 ms", '14.64 ms <span class="factor-win">−45%</span>'],
    ["Model input", "224 × 224", "96 × 96"],
    ["Camera validation", $("teacherCameraAccuracy")?.textContent || "Not measured yet", $("studentCameraAccuracy")?.textContent || "Not measured yet"],
  ].map(([factor, teacher, student]) => `<tr><td>${factor}</td><td>${teacher}</td><td>${student}</td></tr>`).join("");
  $("comparisonNote").textContent = "¹ Same PyTorch CPU run and 14 threads, with each model at its deployed input size. Browser ONNX/WASM latency is measured separately. CIFAR-10 accuracy does not predict camera accuracy, and energy use has not been measured.";
  setConclusion("Teacher", "Higher CIFAR-10 test accuracy", "Student", "Faster and smaller in the measured CPU run");
}

function setConclusion(primary, primaryReason, alternative, alternativeReason) {
  const title = $("conclusionTitle");
  const detail = $("conclusionDetail");
  if (!title || !detail) return;
  title.textContent = `${primary} for accuracy · ${alternative} for efficiency`;
  detail.textContent = `${primaryReason}. ${alternativeReason}. Choose based on your priority; the camera task has not been validated against a labeled camera dataset.`;
}

function clearDetectionOverlay() {
  const canvas = $("detectionOverlay");
  if (!canvas) return;
  const context = canvas.getContext("2d");
  context?.clearRect(0, 0, canvas.width, canvas.height);
}

function detectionInfo(detection) {
  const category = detection?.categories?.[0];
  return category ? {
    label: String(category.categoryName || "object").toLowerCase(),
    score: Number(category.score) || 0,
    box: detection.boundingBox,
  } : null;
}

function drawDetectionOverlay(image, detections) {
  const canvas = $("detectionOverlay");
  if (!canvas) return;
  const frame = canvas.parentElement.getBoundingClientRect();
  const imageRect = $("previewImage").getBoundingClientRect();
  const width = frame.width;
  const height = frame.height;
  const pixelRatio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  const context = canvas.getContext("2d");
  context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  const imageWidth = image.naturalWidth || image.videoWidth;
  const imageHeight = image.naturalHeight || image.videoHeight;
  const offsetX = imageRect.left - frame.left;
  const offsetY = imageRect.top - frame.top;
  const scaleX = imageRect.width / imageWidth;
  const scaleY = imageRect.height / imageHeight;

  detections.forEach(({ label, box }) => {
    if (!box || !imageWidth || !imageHeight) return;
    const x = offsetX + box.originX * scaleX;
    const y = offsetY + box.originY * scaleY;
    const boxWidth = box.width * scaleX;
    const boxHeight = box.height * scaleY;
    context.strokeStyle = "#80db9d";
    context.lineWidth = 2;
    context.strokeRect(x, y, boxWidth, boxHeight);
    context.font = "600 11px Manrope, sans-serif";
    const labelWidth = context.measureText(label).width + 14;
    context.fillStyle = "#145b3fe8";
    context.fillRect(x, Math.max(0, y - 22), labelWidth, 20);
    context.fillStyle = "#ffffff";
    context.fillText(label, x + 7, Math.max(14, y - 8));
  });
}

function scanDetectors(image) {
  const started = performance.now();
  const faces = (faceDetector?.detect(image)?.detections ?? [])
    .map(detectionInfo).filter(Boolean).sort((a, b) => b.score - a.score);
  const objects = (objectDetector?.detect(image)?.detections ?? [])
    .map(detectionInfo).filter(Boolean).sort((a, b) => b.score - a.score);
  return { faces, objects, elapsed: performance.now() - started };
}

function resolveHuman(scan) {
  const face = scan.faces.find((item) => item.score >= 0.5);
  const person = scan.objects.find((item) => item.label === "person" && item.score >= 0.4);
  if (!face && !person) return null;
  const evidence = person && (!face || person.score > face.score) ? person : face;
  return {
    label: "Human",
    style: "human",
    detail: face ? "Human face detected. Both model cards show this shared detector result." : "Person detected. Both model cards show this shared detector result.",
    score: evidence.score,
    confidenceSource: "detector",
    boxes: [{ label: "Human", box: evidence.box }],
  };
}

function resolveScene(image, student, teacher, scan) {
  const { faces, objects } = scan;
  const face = faces.find((item) => item.score >= 0.5);
  const person = objects.find((item) => item.label === "person" && item.score >= 0.4);
  if (face || person) {
    const evidence = person && (!face || person.score > face.score) ? person : face;
    return {
      label: "Human",
      style: "human",
      detail: face ? "Face detected. The classifier cards still show their CIFAR-10 guesses." : "Person detected. The classifier cards still show their CIFAR-10 guesses.",
      score: evidence.score,
      confidenceSource: "detector",
      boxes: [{ label: "Human", box: evidence.box }],
    };
  }

  const topObject = objects[0];
  if (topObject) {
    const cifarClass = COCO_TO_CIFAR[topObject.label];
    if (cifarClass) {
      const className = cifarClass[0].toUpperCase() + cifarClass.slice(1);
      return {
        label: className,
        style: "known",
        detail: `Visual detector found ${topObject.label}; CIFAR-10 class name: ${cifarClass}.`,
        score: topObject.score,
        confidenceSource: "detector",
        boxes: [{ label: className, box: topObject.box }],
      };
    }
    return {
      label: `Outside CIFAR-10: ${topObject.label}`,
      style: "out-of-scope",
      detail: "Detected object is not one of the classifier’s ten supported categories.",
      score: topObject.score,
      confidenceSource: "detector",
      boxes: [{ label: topObject.label, box: topObject.box }],
    };
  }

  if (!faceDetector && !objectDetector) {
    return {
      label: "Object scan unavailable",
      style: "detector-unavailable",
      detail: "The teacher and student predictions are guesses because the people/object detector did not load.",
      score: null,
      confidenceSource: "",
      boxes: [],
    };
  }

  if (student && teacher && student.label === teacher.label) {
    return {
      label: `${student.label[0].toUpperCase() + student.label.slice(1)} · CIFAR models agree`,
      style: "uncertain",
      detail: "Both CIFAR classifiers predict this class, but the visual detector did not confirm it.",
      score: Math.min(student.confidence, teacher.confidence),
      confidenceSource: "classifier",
      boxes: [],
    };
  }
  if (!student || !teacher) {
    const available = student || teacher;
    return {
      label: available ? `Unconfirmed · ${available.label}` : "No classifier result",
      style: "uncertain",
      detail: available ? "Only one classifier finished. The result is shown as an unconfirmed CIFAR-10 guess." : "Neither CIFAR classifier produced a result for this image.",
      score: available?.confidence ?? null,
      confidenceSource: available ? "classifier" : "",
      boxes: [],
    };
  }
  return {
    label: "Uncertain — classifiers disagree",
    style: "uncertain",
    detail: `Teacher guesses ${teacher.label}; student guesses ${student.label}. No supported object was confirmed.`,
    score: null,
    confidenceSource: "",
    boxes: [],
  };
}

function renderSceneReport(report, image) {
  const verdict = $("objectVerdict");
  verdict.className = `object-verdict ${report.style}`;
  $("detectedObject").textContent = report.label;
  $("detectionDetail").textContent = report.detail;
  $("detectionConfidence").textContent = Number.isFinite(report.score)
    ? `${(report.score * 100).toFixed(1)}% ${report.confidenceSource === "classifier" ? "classifier" : "detector"}` : "";
  drawDetectionOverlay(image, report.boxes);
}

async function classify() {
  if (classificationBusy || (!studentSession && !teacherSession) || !selectedImage) return;
  const button = $("classifyButton");
  const imageForRun = selectedImage;
  const runRevision = imageRevision;
  classificationBusy = true;
  button.disabled = true;
  button.textContent = "Scanning this image…";
  $("emptyResult").classList.add("hidden");
  $("predictionResult").classList.remove("hidden");
  setStatus("", "Comparing this image", "Running each available model in sequence to keep repeated scans stable.", "COMPARING");
  try {
    let detectorScan = { faces: [], objects: [], elapsed: 0 };
    try { detectorScan = scanDetectors(imageForRun); }
    catch (error) { console.warn("Optional visual scan unavailable for this image:", error); }
    const humanReport = resolveHuman(detectorScan);
    if (humanReport) {
      renderHumanInModelCard("teacher", humanReport);
      renderHumanInModelCard("student", humanReport);
      renderSceneReport(humanReport, imageForRun);
      setHumanComparison(humanReport, detectorScan.elapsed);
      setConclusion("Human detector", "Confirmed a face/person separately", "CIFAR models", "Skipped because Human is not one of their ten classes");
      $("agreementBanner").classList.remove("differs");
      $("agreementBanner").classList.add("agrees");
      $("agreementIcon").textContent = "✓";
      $("agreementText").textContent = "Human detected by the shared face/person detector";
      $("agreementBanner").querySelector("small").textContent = "CIFAR classifiers skipped";
      $("classifierNote").textContent = "Both cards show the confirmed human detection. Teacher and student classification was skipped because people are not among their ten CIFAR-10 classes.";
      $("emptyResult").classList.add("hidden");
      $("predictionResult").classList.remove("hidden");
      $("resultState").textContent = "HUMAN DETECTED";
      setStatus("ready", "Human detected", "Both cards show the same face/person scan. CIFAR guesses were skipped.", "HUMAN DETECTED");
      return;
    }

    setCifarComparison();
    $("classifierNote").textContent = "The teacher and student show their own CIFAR-10 guesses below. Human detection is handled separately because people are not one of their ten classes.";
    let studentTop = null;
    let teacherTop = null;
    const failures = [];
    if (studentSession) {
      try {
        const result = await predict(studentSession, imageForRun, 96);
        if (runRevision !== imageRevision) return;
        studentTop = renderOne("student", result);
      } catch (error) { if (runRevision !== imageRevision) return; failures.push("Student"); console.error("Student model run failed:", error); }
    } else failures.push("Student");
    if (teacherSession) {
      try {
        const result = await predict(teacherSession, imageForRun, 224);
        if (runRevision !== imageRevision) return;
        teacherTop = renderOne("teacher", result);
      } catch (error) { if (runRevision !== imageRevision) return; failures.push("Teacher"); console.error("Teacher model run failed:", error); }
    } else failures.push("Teacher");
    renderSceneReport(resolveScene(imageForRun, studentTop, teacherTop, detectorScan), imageForRun);
    if (failures.length === 2) throw new Error("Both classifiers were temporarily unavailable for this image.");
    if (failures.length) {
      const failedPrefix = failures[0].toLowerCase();
      $(`${failedPrefix}Class`).textContent = "Retry available";
      $(`${failedPrefix}Confidence`).textContent = "—";
      $(`${failedPrefix}Top`).innerHTML = '<div class="live-top-row"><span>Run status</span><b>Tap compare to retry</b></div>';
      $(`${failedPrefix}RunLabel`).textContent = "READY TO RETRY";
      $(`${failedPrefix}Latency`).textContent = "—";
    }
    const agrees = studentTop && teacherTop && studentTop.label === teacherTop.label;
    $("agreementBanner").classList.toggle("agrees", agrees);
    $("agreementBanner").classList.toggle("differs", !agrees);
    $("agreementIcon").textContent = agrees ? "✓" : "↔";
    $("agreementText").textContent = failures.length
      ? `${studentTop ? "Student" : "Teacher"} result shown; one model can be retried`
      : agrees ? `CIFAR classifiers agree: ${teacherTop.label}` : `CIFAR classifiers differ: ${teacherTop.label} vs ${studentTop.label}`;
    $("emptyResult").classList.add("hidden");
    $("predictionResult").classList.remove("hidden");
    $("resultState").textContent = failures.length ? "PARTIAL RESULTS" : "BOTH MODELS COMPARED";
    $("agreementBanner").querySelector("small").textContent = "Same image";
    setStatus(failures.length ? "" : "ready", failures.length ? "One result is ready" : "Comparison complete", failures.length
      ? "One model did not finish. The other result is shown; tap compare again to retry."
      : "Image processed locally. Choose another image whenever you are ready.", failures.length ? "RETRY AVAILABLE" : "RESULTS READY");
  } catch (error) {
    console.error("Comparison failed:", error);
    $("predictionResult").classList.add("hidden");
    $("emptyResult").classList.remove("hidden");
    $("resultState").textContent = "READY TO RETRY";
    setStatus("error", "This image could not be compared", "Your image is still selected. Tap Compare again, or choose a different clear image.", "READY TO RETRY");
  } finally {
    classificationBusy = false;
    button.disabled = !(studentSession || teacherSession) || !selectedImage;
    button.innerHTML = 'Compare both models <span>↗</span>';
  }
}

async function toggleCamera() {
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
    $("cameraVideo").srcObject = null;
    $("cameraPlaceholder").classList.remove("hidden");
    $("cameraToggle").textContent = "Enable camera";
    $("captureButton").disabled = true;
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    $("cameraVideo").srcObject = stream;
    $("cameraVideo").onloadedmetadata = () => {
      $("cameraPlaceholder").classList.add("hidden");
      $("cameraToggle").textContent = "Turn camera off";
      $("captureButton").disabled = false;
    };
  } catch (error) {
    setStatus("error", "Camera access unavailable", "Allow camera permission in your browser, or use image upload instead.", "CAMERA BLOCKED");
  }
}

document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => activateTab(tab.dataset.tab)));
$("fileInput").addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  event.target.value = ""; // Allows choosing the same image again to retry.
  useFile(file);
});
$("classifyButton").addEventListener("click", classify);
$("clearImage").addEventListener("click", () => {
  imageRevision += 1;
  selectedImage = null;
  clearDetectionOverlay();
  const previousUrl = $("previewImage").dataset.objectUrl;
  if (previousUrl) URL.revokeObjectURL(previousUrl);
  delete $("previewImage").dataset.objectUrl;
  $("previewWrap").classList.add("hidden");
  $("dropzone").classList.remove("hidden");
  $("fileInput").value = "";
  $("predictionResult").classList.add("hidden");
  $("emptyResult").classList.remove("hidden");
  $("resultState").textContent = "WAITING FOR INPUT";
});
$("cameraToggle").addEventListener("click", toggleCamera);
$("captureButton").addEventListener("click", () => {
  const video = $("cameraVideo");
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    if (!blob) { setStatus("error", "Frame could not be captured", "Keep the camera preview open and try capture again.", "CAPTURE RETRY"); return; }
    const image = new Image();
    image.onload = () => {
      showImage(new File([blob], "camera-frame.jpg", { type: "image/jpeg" }), image);
      URL.revokeObjectURL(image.src);
      activateTab("upload");
    };
    image.onerror = () => { URL.revokeObjectURL(image.src); setStatus("error", "Frame could not be opened", "Try capturing another frame.", "CAPTURE RETRY"); };
    image.src = URL.createObjectURL(blob);
  }, "image/jpeg", 0.92);
});
const dropzone = $("dropzone");
dropzone.addEventListener("dragover", (event) => { event.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (event) => { event.preventDefault(); dropzone.classList.remove("dragover"); useFile(event.dataTransfer.files[0]); });
window.addEventListener("beforeunload", () => stream?.getTracks().forEach((track) => track.stop()));
loadModels();
