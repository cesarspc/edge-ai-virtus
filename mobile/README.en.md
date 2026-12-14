[Español](README.md) | **English**

# Mobile Deployment & Android Proof of Concept (PoC)

This directory contains the deliverables of the Android Proof of Concept (PoC) and a practical step-by-step guide to **export a trained checkpoint from this repository and package it into an installable Android APK**.

> **Important note about the Android source code:** The Android Studio (Kotlin / Jetpack Compose) project for the PoC was developed outside this research repository. This repository produces the PyTorch checkpoints and specifications, while [`poc/app-debug.apk`](poc/app-debug.apk) and [`poc/model_metadata.json`](poc/model_metadata.json) preserve the compiled PoC deliverable and exact model contract for seamless continuation next semester.

---

## 1. What Is in the Current PoC

<p align="center">
  <img src="poc/poc_android_morchella.jpg" alt="Android PoC screenshot classifying Morchella locally in 130 ms" width="280" />
</p>

| Component | Verified details inside [`poc/app-debug.apk`](poc/app-debug.apk) |
|---|---|
| **Installable APK** | [`poc/app-debug.apk`](poc/app-debug.apk) (~62.4 MB, tracked with **Git LFS**) |
| **Package / AGP** | `co.virtus.poc` (`MainActivity`, `VirtusClassifier`), Android Gradle Plugin `8.7.3` |
| **Bundled model** | `assets/virtus_classifier.onnx` (~16.1 MB, ONNX opset 17) |
| **Source checkpoint** | `runs/20261024T031650621510Z_s5_mobilenet_v3_large_v002_c/best.pt` (MobileNetV3-Large S5-C, `v002`) |
| **Model contract** | [`poc/model_metadata.json`](poc/model_metadata.json) (`assets/model_metadata.json` inside the APK) |
| **Inference runtime** | **ONNX Runtime Mobile** (`libonnxruntime.so` + `libonnxruntime4j_jni.so` for `arm64-v8a` and `x86_64`) |
| **Execution mode** | 100% **on-device / offline** (tested in emulator in airplane mode; screenshot example: *Morchella* at 96%, `130 ms` local inference) |
| **App flow** | Capture photo (`FileProvider`) or pick from gallery → local inference → suggested genus + top alternatives + edibility disclaimer |

> **Installing the PoC:** allow installation from unknown sources on an Android phone (`arm64-v8a`), drag-and-drop onto an Android emulator (`x86_64` / `arm64-v8a`), or run:
> ```powershell
> adb install -r mobile/poc/app-debug.apk
> ```

### Known PoC Limitations (Tasks for Next Semester)

1. **Closed-set visual-only classification (10 genera):** any mushroom outside the 10 trained genera will still be assigned one of the 10 labels.
2. **Calibration & abstention:** the visual model has an expected calibration error (ECE) of ~`0.142` (`InformeFinal_VIRTUS.pdf`, §7.2 & §8); probabilities should be calibrated and an abstention threshold validated before open-field use.
3. **Physical device benchmarks:** the `130 ms` shown in the screenshot was measured on a single emulator query and excludes camera opening, decoding, and initial session loading. End-to-end latency percentiles (`P50`/`P90`), peak RAM, and size benchmarks on physical reference phones remain open.
4. **Multimodal inputs:** the acquisition, provenance, and offline fallback contract for GPS, climate, and substrate is defined in [`docs/android_metadatos.md`](../docs/android_metadatos.md).

---

## 2. How to Package a Trained Model (`.pt`) into an Installable APK

This workflow takes any checkpoint trained with `scripts/train/train_ma.py` (or `scripts/train/pipeline/`) and packages it for Android following the exact PoC architecture.

### Python Prerequisites

In addition to `requirements-train.txt`, install ONNX export and runtime verification packages:

```powershell
pip install onnx onnxscript onnxruntime
```

> Make sure you ran `git lfs pull` first so that `runs/**/*.pt` files contain actual PyTorch weights rather than Git LFS text pointers.

---

### Step 1. Inspect the Source Checkpoint

Checkpoints saved by `scripts/train/pipeline/training.py` store a dictionary with keys:
`model`, `epoch`, `val_obs_macro_f1`, `classes`, `config`, `dataset_fingerprint`.

Verify the checkpoint loads cleanly and check its class list and input configuration:

```powershell
python -c "import torch; ck=torch.load('runs/20261024T031650621510Z_s5_mobilenet_v3_large_v002_c/best.pt', map_location='cpu', weights_only=True); print('Classes:', ck['classes']); print('Input:', ck['config']['input']); print('Fingerprint:', ck['dataset_fingerprint'])"
```

---

### Step 2. Export PyTorch Model to ONNX (Opset 17)

Rebuild the exact architecture using `build_model(cfg, pretrained=False)` from [`scripts/train/pipeline/models.py`](../scripts/train/pipeline/models.py). Input (`image`) and output (`logits`) names must match what the Android classifier reads:

```python
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, "scripts/train")
from pipeline.models import build_model  # noqa: E402

CKPT_PATH = Path("runs/20261024T031650621510Z_s5_mobilenet_v3_large_v002_c/best.pt")
OUT_DIR = Path("mobile/export_build")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ONNX_PATH = OUT_DIR / "virtus_classifier.onnx"

ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
cfg = ckpt["config"]
classes = ckpt["classes"]
inp = cfg["input"]  # size=224, eval_resize=224, mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]

model = build_model(cfg, pretrained=False)
model.load_state_dict(ckpt["model"], strict=True)
model.eval()

dummy = torch.randn(1, 3, inp["size"], inp["size"], dtype=torch.float32)

torch.onnx.export(
    model,
    dummy,
    str(ONNX_PATH),
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["image"],
    output_names=["logits"],
    dynamo=False,  # stable TorchScript ONNX exporter for mobile opset 17
)
```

> **When expanding to $N$ genera:** `classes` will hold all $N$ sorted genus names from `data/versions/<version>/classes.csv`, and the output shape becomes `[1, N]`.

---

### Step 3. Verify PyTorch vs. ONNX Runtime Numerical Parity (Required)

Before deploying to Android, verify that `virtus_classifier.onnx` outputs (`logits`) match PyTorch within strict tolerance (`abs_tolerance = 1e-4` in the PoC, with observed differences around `1e-6` — see `desktop_parity` in [`poc/model_metadata.json`](poc/model_metadata.json)):

```python
sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
rng = np.random.default_rng(42)
test_input = rng.standard_normal((1, 3, inp["size"], inp["size"]), dtype=np.float32)

with torch.no_grad():
    pt_logits = model(torch.from_numpy(test_input)).numpy()
ort_logits = sess.run(["logits"], {"image": test_input})[0]

max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
assert max_diff < 1e-4, f"Parity check failed: max_abs_diff={max_diff}"
print(f"OK PyTorch vs ONNX Runtime parity: max_abs_diff = {max_diff:.3e}")
```

Also export golden validation-image test cases inside `desktop_parity` so you can verify Kotlin's image preprocessing produces identical logits.

---

### Step 4. Package `model_metadata.json` Alongside `.onnx`

Never hardcode genus names or normalization constants inside Kotlin code. Ship `model_metadata.json` in `assets/` right beside `virtus_classifier.onnx` so the app dynamically loads:

* Ordered `classes` array matching `logits[0..N-1]`.
* Exact preprocessing parameters matching [`scripts/train/pipeline/transforms.py`](../scripts/train/pipeline/transforms.py):
  * `color_order`: `"RGB"`, `layout`: `"NCHW"`, `dtype`: `"float32"`
  * `resize_shorter`: `224` (`transforms.Resize(224)` with `"bilinear"` interpolation)
  * `crop_size`: `224` (`transforms.CenterCrop(224)`)
  * `pixel_divisor`: `255.0`
  * `mean`: `[0.485, 0.456, 0.406]`, `std`: `[0.229, 0.224, 0.225]`
* Provenance hashes (`sha256` of `.onnx`, `checkpoint`, `checkpoint_sha256`, `dataset_fingerprint`).

Use [`poc/model_metadata.json`](poc/model_metadata.json) as the exact schema template (`schema_version: 1`).

---

### Step 5. Integrate into an Android Studio Project (Kotlin + ONNX Runtime Mobile)

1. **Add the dependency in `app/build.gradle.kts`:**
   ```kotlin
   dependencies {
       implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2") // or current compatible release
   }
   ```
   *(The PoC `app-debug.apk` records ONNX Runtime `1.23.2` and bundles `libonnxruntime.so` + `libonnxruntime4j_jni.so` for `arm64-v8a` and `x86_64`).*

2. **Place assets in `app/src/main/assets/`:**
   * `app/src/main/assets/virtus_classifier.onnx`
   * `app/src/main/assets/model_metadata.json`

3. **Exact Kotlin preprocessing (matching Python):**
   When decoding a camera or gallery `Bitmap`:
   * Apply EXIF orientation rotation so pixel orientation matches Pillow (`Image.open`).
   * Scale preserving aspect ratio so the **shorter side equals `resize_shorter` (`224` px)** with bilinear filtering (`Bitmap.createScaledBitmap(..., filter = true)`).
   * Take a **center crop** of `224 × 224`.
   * Pack ARGB pixels into three **`NCHW` channels in `RGB` order**:
     ```kotlin
     // For each channel c in {R, G, B}:
     val normalized = ((channelValue / 255.0f) - mean[c]) / std[c]
     ```
   * Fill a `FloatBuffer` of shape `[1, 3, 224, 224]` and create `OnnxTensor.createTensor(env, buffer, longArrayOf(1, 3, 224, 224))` bound to `"image"`.

4. **Inference and post-processing:**
   * Run `session.run(mapOf("image" to inputTensor))` on a background dispatcher (`Dispatchers.Default`).
   * Read the `"logits"` output (`FloatArray` of length `classes.size`).
   * Compute numerically stable **softmax** in Kotlin (`p_i = exp(logit_i - maxLogit) / sum_j exp(logit_j - maxLogit)`).
   * Rank genera by descending probability, apply any calibrated abstention threshold, and keep the safety disclaimer visible (the model is an identification aid, never an edibility guarantee).

---

### Step 6. Build, Install, and Benchmark on Physical Devices

From the Android project root:

```powershell
# Build debug APK
.\gradlew assembleDebug

# Install via ADB to connected phone or emulator
adb install -r app\build\outputs\apk\debug\app-debug.apk
```

For field distribution, build a signed release APK (`.\gradlew assembleRelease`) and log the physical-device metrics listed in the roadmap:
* Exact device model and Android OS version.
* `OrtSession` load time, preprocessing time, inference latency, and end-to-end latency (median & P90 across repeated runs).
* Peak RAM, APK footprint, and offline/denied-permission checks from [`docs/android_metadatos.md`](../docs/android_metadatos.md).

---

### Extending to Multimodal Models (`M_B`, `M_C`, `M_D`)

Once multimodal fusion is validated (`docs/s8_multimodalidad.md`):
* Export the `.onnx` graph with **two inputs**: `"image"` `[1, 3, 224, 224]` and `"metadata"` `[1, F]`, preserving the exact encoding and missingness masks of [`scripts/train/pipeline/context.py`](../scripts/train/pipeline/context.py).
* Extend `model_metadata.json` with `climate_mean`, `climate_std`, `coordinate_decimals`, and `substrate_categories` (from `ContextEncoder.state_dict()`), ensuring missing GPS/climate/substrate emit explicit missing masks rather than imputed guesses.
