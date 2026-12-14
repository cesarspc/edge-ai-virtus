[Español](README.md) | **English**

# Virtus for Android (`android-poc`)

Functional **Kotlin** Android prototype performing **100% offline, on-device visual classification** via **ONNX Runtime Mobile** (`onnxruntime-android:1.23.2`). The app captures photos via the system camera or imports images from the gallery, verifies the bundled ONNX model's SHA-256 integrity at startup, preprocesses image tensors in memory, and outputs the suggested fungal genus alongside top alternatives and local inference latency.

<p align="center">
  <img src="docs/poc_android_morchella.jpg" alt="Virtus Android PoC classifying Morchella locally in 130 ms" width="280" />
</p>

## Architecture & Implementation

* **Export & Parity Verification ([`scripts/mobile/export_android_model.py`](../scripts/mobile/export_android_model.py)):** exports the selected visual checkpoint (`mobilenet_v3_large` S5-C) from PyTorch to FP32 ONNX (`opset 17`, input `image` `[1, 3, 224, 224]`, output `logits` `[1, 10]`), runs `onnx.checker.check_model`, validates numerical parity against `onnxruntime` CPU (`atol = 1e-4`; max observed difference `~6.5e-6`), and emits [`app/src/main/assets/model_metadata.json`](app/src/main/assets/model_metadata.json).
* **Exact Tensor Preprocessing ([`PhotoInput.kt`](app/src/main/java/co/virtus/poc/PhotoInput.kt)):** decodes photos using `ImageDecoder` in sRGB while honoring EXIF orientation (capping the longest side at `2048` px), scales proportionally so the shorter side equals `224` px, applies a `224 × 224` center crop, and packs normalized `NCHW` RGB floats (`pixel / 255.0`, ImageNet mean/std).
* **Inference Engine ([`VirtusClassifier.kt`](app/src/main/java/co/virtus/poc/VirtusClassifier.kt)):** verifies the SHA-256 digest and tensor shapes of `virtus_classifier.onnx` against `model_metadata.json` when initializing `OrtSession` (2 CPU intra-op threads), then computes numerically stable `softmax` probabilities from logits.
* **UI & Camera Flow ([`MainActivity.kt`](app/src/main/java/co/virtus/poc/MainActivity.kt)):** camera capture via private `FileProvider`, gallery picker (`GetContent`), background single-thread inference executor, and state retention across configuration changes. Requests zero network, location, or broad storage permissions.
* **Biological Scope:** compares the **10 genera** of FungiTastic `v002` per single image and enforces a visible safety disclaimer (see [`VALIDACION_BIOLOGICA.md`](VALIDACION_BIOLOGICA.md) and [`../docs/android_metadatos.md`](../docs/android_metadatos.md)).

---

## Trying the Prebuilt APK

A prebuilt debug APK is included at [`apk/app-debug.apk`](apk/app-debug.apk) (~62.4 MB, tracked via **Git LFS**, bundling native libraries for `arm64-v8a` and `x86_64`).

1. Pull the binary via Git LFS (`git lfs pull`).
2. Install on an Android 9+ device (`minSdk 28`, ARM64) or an `x86_64` / `arm64-v8a` emulator:
   ```powershell
   adb install -r android-poc/apk/app-debug.apk
   ```
3. Open **Virtus**, tap **Tomar foto** or **Elegir foto**, then **Analizar foto** (also testable in airplane mode).

---

## Building from Source & Packaging a New Model

**Build requirements:** JDK 17, Android SDK Platform 35 (`compileSdk 35`, `targetSdk 35`), and Build Tools `34.0.0`. Open `android-poc/` in Android Studio or set `JAVA_HOME` and `ANDROID_HOME` for PowerShell Gradle builds.

`virtus_classifier.onnx` is excluded from Git (`*.onnx` in `.gitignore`); `:app:preBuild` in [`app/build.gradle.kts`](app/build.gradle.kts) verifies its presence before compiling:

```powershell
# 1. Fetch checkpoint weights via Git LFS (from repo root)
git lfs pull --include="runs/20261024T031650621510Z_s5_mobilenet_v3_large_v002_c/best.pt"

# 2. Install ONNX export dependencies
pip install -r requirements-train.txt onnx==1.19.1 onnxruntime==1.23.2

# 3. Export virtus_classifier.onnx and model_metadata.json to android-poc/app/src/main/assets/
python scripts/mobile/export_android_model.py

# 4. Build the APK
Set-Location android-poc
.\gradlew.bat :app:assembleDebug
```

The generated APK is written to `android-poc/app/build/outputs/apk/debug/app-debug.apk` (install with `adb install -r app/build/outputs/apk/debug/app-debug.apk`, or build a signed release APK with `.\gradlew.bat :app:assembleRelease`).

> **Packaging a new model:** when training a new checkpoint with `scripts/train/train_ma.py` or expanding the class catalog, update the target checkpoint / class count validation in `scripts/mobile/export_android_model.py` and `VirtusClassifier.kt`, re-export the ONNX + metadata contract, and rebuild the APK.

---

## Verification & Instrumented Tests

[`MobileInferenceTest.kt`](app/src/androidTest/java/co/virtus/poc/MobileInferenceTest.kt) validates two instrumented tests on-device/emulator:
1. Exact score parity (`1e-4` tolerance) and `top-3` ranking between Android ONNX inference and PyTorch `reference_logits` (`synthetic_square`).
2. EXIF rotation handling (`ImageDecoder`) and rejection of corrupted image files.

```powershell
# With an Android device or emulator connected:
.\gradlew.bat :app:connectedDebugAndroidTest

# On desktop, extend ONNX parity validation to 10 local validation photos:
python scripts/mobile/export_android_model.py --local-val-samples 10
```

### Verified PoC Results

* APK compilation, signing verification, and Android static checks completed without errors.
* Full camera capture, preview, cancellation/retake handling, and offline classification verified on an Android 15 (API 35, `x86_64`) emulator in airplane mode (`130 ms` for the single-query screenshot).
* Importing a local validation photo predicted `Auricularia`, matching the reference visual model.
* Both instrumented Android tests passed; on desktop, PyTorch and ONNX Runtime matched `top-3` across all 13 evaluated inputs (3 synthetic + 10 validation photos), with max absolute logit difference `~0.0000065`.

> Displayed inference time excludes camera startup, initial image decoding, and one-time `OrtSession` initialization. End-to-end latency percentiles (`P50`/`P90`) and RAM profiling on physical phones remain open benchmarks.
