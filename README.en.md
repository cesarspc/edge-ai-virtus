[Español](README.md) | **English**

# edge-ai-virtus

**Multimodal AI and On-Device Mobile Classification of Macrofungi (Edge AI).**

`edge-ai-virtus` is a reproducible computer vision, multimodal learning, and mobile edge-inference project developed under the **VIRTUS Research Group**. It spans the full ML lifecycle: metadata-first auditing and deterministic dataset curation across fungal biodiversity repositories, PyTorch model training and compression, neotropical domain-shift benchmarking in Colombia, multimodal context ablation, and **100% offline Android inference** powered by **ONNX Runtime Mobile** ([`android-poc/`](android-poc/)).

> **Key Entry Points:**
> * **Consolidated Technical Report** *(Spanish)*: [`reports/InformeFinal_VIRTUS.pdf`](reports/InformeFinal_VIRTUS.pdf) · **Project Scope:** [`reports/scope.pdf`](reports/scope.pdf)
> * **Android App & Prebuilt APK:** [`android-poc/README.en.md`](android-poc/README.en.md) · [`android-poc/apk/app-debug.apk`](android-poc/apk/app-debug.apk)
> * **Reports Directory:** [`reports/README.en.md`](reports/README.en.md) · **Technical Protocols:** [`docs/README.en.md`](docs/README.en.md)

---

## Engineering & Research Highlights

* **Reproducible Data Engineering with SHA-256 Provenance:** metadata-first audit across 7 sources (~0.7 GB), deterministic cleaning rules logged in `cleaning_log.csv`, immutable dataset versions (`v001`, `v002`, `ext_co_001`, `ext_full_001`), and observation-grouped splits preventing duplicate leakage (`test > val > train`).
* **Mobile Architecture Optimization:** transition from `ResNet-18` (11.18M params · 44.80 MB · `0.955` obs. macro-F1) to **`MobileNetV3-Large`** (4.21M params · **17.06 MB** PyTorch / **16.85 MB** ONNX FP32 · **`0.972` obs. macro-F1** on `val`, `97.7%` accuracy), reducing serialized weights by **61.9%** and desktop CPU median latency by **44.2%**.
* **Domain-Shift & Taxonomic Benchmarking:** zero-finetuning external evaluation on **4,895 neotropical observations** (9,649 photos from iNaturalist Colombia, Mushroom Observer Colombia, Orinoquía, and MIND.Funga v2), hierarchical genus-to-phylum metrics, multi-seed stability runs, and **Grad-CAM** visual diagnostics.
* **Multimodal Context & Uncertainty Analysis:** controlled incremental ablation (`A`–`F`) combining vision with geolocation, **CHELSA climate normals (`Bio1`–`Bio19`)**, and substrate, perturbation sensitivity tests (missing/shuffled/coarsened context), and probability calibration diagnostics (`ECE ≈ 0.142`).
* **On-Device Android Deployment with Parity Contract:** [`scripts/mobile/export_android_model.py`](scripts/mobile/export_android_model.py) exports PyTorch weights to ONNX opset 17, verifies numerical parity (`atol = 1e-4`; max observed logit diff `~6.5e-6`) against CPU ONNX Runtime, and writes `model_metadata.json`; the Kotlin app ([`android-poc/`](android-poc/)) validates model SHA-256 hashes at startup and runs inference completely offline.

---

## Results & Android Prototype

<table>
  <tr>
    <td width="64%" valign="top">
      <p align="center">
        <img src="reports/figures/s5_s6_size_speed.png" alt="Parameter count, weight size, and desktop CPU latency: ResNet-18 vs MobileNetV3-Large" width="100%" />
      </p>
      <p align="center">
        <img src="reports/s5/comparison/validation_curves.png" alt="Validation observation-level macro-F1 curves for ResNet-18 and MobileNetV3-Large trials A-D" width="100%" />
      </p>
    </td>
    <td width="36%" align="center" valign="top">
      <img src="android-poc/docs/poc_android_morchella.jpg" alt="Virtus Android app classifying Morchella offline in 130 ms" width="240" />
      <br />
      <sub><strong>Virtus Android PoC (<code>co.virtus.poc</code>)</strong>: 100% offline inference via ONNX Runtime Mobile (<code>130 ms</code> in emulator for the shown query; 10 genera; edibility safety notice). Source in <a href="android-poc/"><code>android-poc/</code></a> and prebuilt APK at <a href="android-poc/apk/app-debug.apk"><code>app-debug.apk</code></a>.</sub>
    </td>
  </tr>
</table>

### Quantitative Summary

| Evaluation | Cohort | Unit / Scope | Macro-F1 | Accuracy | Reference |
|---|---|---|---:|---:|---|
| **ResNet-18** (baseline) | FungiTastic `v002` `val` / `test` | Observation (`mean_prob`, 10 genera) | `0.955` / `0.946` | `95.9%` / `95.8%` | [`reports/baseline_v002/README.md`](reports/baseline_v002/README.md) |
| **MobileNetV3-Large S5-C** | FungiTastic `v002` `val` (3,452 obs.) | Observation (`test` held out) | **`0.972`** `[0.964; 0.979]` | **`97.7%`** | [`docs/s5_mobilenet_v002.md`](docs/s5_mobilenet_v002.md) |
| **3-Seed Stability** (42–44) | FungiTastic `v002` `val` | Control finetuning from S5-C | `0.9732 ± 0.0037` | `98.07%` mean | [`docs/control_stability_v002.md`](docs/control_stability_v002.md) |
| **Full External Benchmark** | `ext_full_001` (4,895 obs. / 9,649 photos) | iNaturalist CO + MO CO + MIND.Funga v2 | `0.766` `[0.747; 0.786]` | `85.8%` | [`docs/prueba_externa.md`](docs/prueba_externa.md) |
| **Colombia** / **Orinoquía** | `ext_co_001` (3,348 / 309 obs.) | 10 CO genera / 8 in Orinoquía | `0.772` / `0.721` | `88.3%` / `77.0%` | [`reports/external/ext_co_001/README.md`](reports/external/ext_co_001/README.md) |
| **Frozen Multimodal (S11)** | `v002` `val` (variants `A`–`F`) | Frozen S5-C + logistic regression (10%) | `0.9717` (`A`) vs. `0.9720` (`C`) | `97.68%` vs. `97.71%` | [`reports/week_11/main.pdf`](reports/week_11/main.pdf) |

> **Key Scientific Takeaway:** On FungiTastic (Denmark), MobileNetV3-Large achieves `0.972` observation macro-F1; under zero-shot transfer to neotropical imagery (`ext_full_001`), macro-F1 drops to `0.766` (driven largely by *Auricularia* → *Trametes* confusions across 106 observations). Frozen-backbone multimodal fusion (`A`–`F`) yielded confidence intervals overlapping zero vs. vision alone, so **`A` (image-only)** remains the operational mobile configuration.

---

## Pipeline Architecture & Methodological Standards

1. **Statistical unit = Observation:** all photos belonging to the same fungal specimen stay in the same split; observation-level predictions average per-photo softmax probabilities (`mean_prob`) prior to `argmax`.
2. **Primary metric = observation-level `macro_f1`:** prevents dominant genera (*Amanita*, *Trametes*) from masking errors on low-support taxa (*Morchella*, *Hericium*, *Geastrum*).
3. **Strict `ClosedSet-Test` isolation:** hyperparameter tuning and model selection rely exclusively on `val`; the mobile candidate's final `test` evaluation is guarded behind a one-shot lock in [`scripts/train/evaluate_s5_final.py`](scripts/train/evaluate_s5_final.py).
4. **Local raw data vs. versioned manifests:** `data/raw/` and `data/processed/` stay local due to size and heterogeneous photo licenses (CC-BY-NC, CC-BY-SA, etc.), and rebuild deterministically against SHA-256 manifests in `data/versions/`.
5. **Evidence tagging:** reported statistics distinguish `SOURCE_REPORTED`, `LOCAL_VERIFIED`, `DERIVED`, and `NOT_VERIFIED`.

---

## Quickstart & Reproduction

> **Windows Note:** Avoid cloning inside a OneDrive-synced folder, as `data/raw/` and `runs/` can trigger file-locking and sync bandwidth overhead.

### 1. Clone & Fetch Checkpoints / APK (Git LFS)

PyTorch checkpoints (`.pt` in `runs/`) and the prebuilt `.apk` in `android-poc/apk/` are stored via **Git LFS**:

```powershell
git clone https://github.com/cesarspc/edge-ai-virtus.git
cd edge-ai-virtus
git lfs install
git lfs pull
```

### 2. Install Python Environments (Python 3.12, `curl` on `PATH`)

```powershell
# Data acquisition and auditing
pip install -r requirements.txt

# Training and evaluation (install hardware-appropriate PyTorch from pytorch.org first)
# Example NVIDIA CUDA 12.4:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-train.txt

# Optional: figure generation and LaTeX PDF compilation (requires MiKTeX / TeX Live)
pip install -r requirements-report.txt
```

### 3. Rebuild `v002` Tables & Verify Environment

```powershell
# Download metadata (~0.7 GB) and run audit
python scripts/data/acquire_datasets.py
python scripts/data/audit_datasets.py

# Build v002 tables and download FungiTastic images (~1.1 GB, resumable, SHA-256 verified)
powershell -ExecutionPolicy Bypass -File scripts/run_baseline.ps1 -DatasetOnly
python scripts/data/build_dataset.py --config configs/dataset_v002.yaml --check

# Validate libraries, GPU/CPU, and local dataset integrity
python scripts/train/check_env.py --config configs/train/s5_mobilenet_v3_large_v002_c.yaml
```

### 4. Export ONNX Model & Build the Android APK

```powershell
pip install onnx==1.19.1 onnxruntime==1.23.2
python scripts/mobile/export_android_model.py
Set-Location android-poc
.\gradlew.bat :app:assembleDebug
```

Full build instructions, instrumented Android tests (`connectedDebugAndroidTest`), prebuilt APK installation, and biological validation protocol are documented in [`android-poc/README.en.md`](android-poc/README.en.md).

### 5. Unit Tests & Report Regeneration

```powershell
# Run pipeline, metrics, multimodal context, and regression tests
python -m pytest tests -q

# Rebuild S11 report (requires local v002 and ext_full_001 datasets)
python scripts/train/evaluate_s11.py
python scripts/reports/build_s11_report.py
```

---

## Open Research & Engineering Directions

* **Taxonomic Scaling & Long-Tail Learning:** expand beyond the initial 10 genera toward broader neotropical macrofungi coverage using long-tail loss/sampling methods and hierarchical genus-to-family fallbacks.
* **Neotropical Domain Adaptation:** curate licensed Colombian & Orinoquía imagery to close the domain gap and reduce dominant confusions (*Auricularia* vs. *Trametes* / *Pleurotus*).
* **Non-Linear Multimodal Fusion:** audit substrate quality discrepancies across splits (1,811 low-precision cases in `train` vs. 1 in `val`) and benchmark joint two-stage GPU fusion architectures (`scripts/train/run_s8_s9.py`).
* **Calibration & Out-of-Distribution Abstention:** reduce calibration error (`ECE ≈ 0.142`) and establish validated abstention thresholds for unseen genera or degraded field photographs.
* **Final Test & Physical Device Profiling:** run the locked one-shot evaluation on `v002` `ClosedSet-Test` (`evaluate_s5_final.py`) and benchmark end-to-end latency percentiles (`P50`/`P90`), peak RAM, and thermal behavior on physical Android phones.

---

## Repository Structure

```text
edge-ai-virtus/
├── README.md                     # Primary Spanish documentation
├── README.en.md                  # English documentation (this file)
├── requirements*.txt             # Data, training, and reporting dependencies
├── android-poc/                  # Kotlin Android app + ONNX Runtime Mobile, tests & APK
│   ├── apk/app-debug.apk         # Prebuilt debug APK (Git LFS)
│   ├── app/                      # Kotlin sources (MainActivity, PhotoInput, VirtusClassifier) & tests
│   └── docs/                     # PoC screenshots
├── configs/                      # YAML definitions for datasets (v001, v002) and experiments
├── data/
│   ├── manifests/                # Source inventory, raw SHA-256s, and API query logs
│   ├── schemas/                  # Metadata provenance and quality schema
│   ├── taxonomy/v002/            # Genus → family → order → class → phylum mapping
│   ├── versions/                 # Immutable dataset versions (v001, v002, ext_co_001, ext_full_001)
│   ├── raw/                      # Original datasets & images (local only, gitignored)
│   └── processed/                # Deterministic processed tables (local only, gitignored)
├── docs/                         # Experimental protocols, audits, and Android contract (see docs/README.en.md)
├── notebooks/                    # Reproducible initial audit notebook
├── output/pdf/                   # Compiled deliverable PDFs for S9–S10 and S11
├── reports/                      # Final report, scope, weekly PDFs, CSVs & figures (see reports/README.en.md)
├── runs/                         # Checkpoints (.pt via Git LFS), logs, and metrics
├── scripts/
│   ├── data/                     # Metadata-first acquisition, audit, curation & image download
│   ├── mobile/                   # PyTorch-to-ONNX export and parity verification
│   ├── reports/                  # Table, figure, and LaTeX report generators
│   └── train/                    # Training, modular pipeline (pipeline/), evaluation & stability
└── tests/                        # Unit and regression test suite
```
