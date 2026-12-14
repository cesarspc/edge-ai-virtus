[Español](README.md) | **English**

# edge-ai-virtus

University research project by the **VIRTUS Research Group** on **multimodal AI identification of macromycetes on mobile devices** (photographs, geolocation, climate variables, and substrate).

> **Start here (handoff for next semester's researchers):**
> 1. Read the master closing report *(Spanish)*: [`reports/InformeFinal_VIRTUS.pdf`](reports/InformeFinal_VIRTUS.pdf) (16 pages).
> 2. Browse the organized reports directory: [`reports/README.en.md`](reports/README.en.md).
> 3. Navigate all technical protocols & contracts: [`docs/README.en.md`](docs/README.en.md).
> 4. Inspect the Android Proof of Concept (PoC) and learn how to export & package models into an `.apk`: [`mobile/README.en.md`](mobile/README.en.md).

---

## Project Status (End of 2026-III Semester)

| Phase | Status | Summary of Achievements & Open Items | Main Reference |
|---|---|---|---|
| **Phase 1** — Scoping | Completed | 10 target genera, use cases ($M_A$–$M_D$), mobile device constraints, and success criteria. | [`reports/scope.pdf`](reports/scope.pdf) |
| **Phase 2** — Audit & Curation | Completed | Metadata-first audit of 7 sources (~0.7 GB) and immutable versions `v001` & `v002` (FungiTastic: 43,621 images / 25,290 obs.). | [`reports/week_02_dataset_audit.md`](reports/week_02_dataset_audit.md) · [`docs/baseline_v002.md`](docs/baseline_v002.md) |
| **Phase 3** — Visual Baselines & Taxonomy | Completed | ResNet-18 (reference) vs. MobileNetV3-Large (trials A–D), selection of **MobileNet C** (0.972 `val` obs. macro-F1), genus-to-phylum metrics, and modular `scripts/train/pipeline/`. | [`reports/week_05_06_results.pdf`](reports/week_05_06_results.pdf) · [`docs/s6_taxonomia_pipeline.md`](docs/s6_taxonomia_pipeline.md) |
| **Phase 4** — Crops, Stability & External Eval | Completed | 75% center crop study, 3-seed control stability (`0.9732 ± 0.0037`), and external evaluation on **4,895 obs.** (Colombia, Orinoquía, and MIND.Funga v2). | [`reports/week_07_08.pdf`](reports/week_07_08.pdf) · [`docs/prueba_externa.md`](docs/prueba_externa.md) |
| **Phase 5** — Incremental Multimodality | Partial | Variants A–F evaluated with frozen S5-C visual branch (CPU) showing no conclusive gain over visual A; joint GPU training (`run_s8_s9.py`) and substrate quality audit for Model D remain open. | [`reports/week_11/main.pdf`](reports/week_11/main.pdf) · [`docs/s8_multimodalidad.md`](docs/s8_multimodalidad.md) · [`docs/s9_s10_ejecucion.md`](docs/s9_s10_ejecucion.md) |
| **Phase 6** — Calibration & Error Analysis | Partial | Confusion matrices, preliminary visual triage, Grad-CAM examples, and calibration diagnostics (`ECE ≈ 0.142`); probability recalibration and abstention threshold remain open. | [`reports/InformeFinal_VIRTUS.pdf`](reports/InformeFinal_VIRTUS.pdf) · [`reports/s9/visual_review/REVIEW.md`](reports/s9/visual_review/REVIEW.md) |
| **Phases 7–8** — Android PoC & Wrap-up | Functional PoC | Installable offline APK powered by ONNX Runtime Mobile (`virtus_classifier.onnx`, `130 ms` in emulator); final MobileNet `ClosedSet-Test` run, genus expansion, and physical-phone benchmarks remain open. | [`mobile/README.en.md`](mobile/README.en.md) · [`docs/android_metadatos.md`](docs/android_metadatos.md) |

---

## Key Results & Android Proof of Concept (PoC)

<table>
  <tr>
    <td width="64%" valign="top">
      <p align="center">
        <img src="reports/figures/s5_s6_size_speed.png" alt="Parameters, serialized size, and PC CPU latency: ResNet-18 vs MobileNetV3-Large" width="100%" />
      </p>
      <p align="center">
        <img src="reports/s5/comparison/validation_curves.png" alt="Validation observation-level macro-F1 curves for ResNet-18 and MobileNet trials A-D" width="100%" />
      </p>
    </td>
    <td width="36%" align="center" valign="top">
      <img src="mobile/poc/poc_android_morchella.jpg" alt="Working Android PoC classifying Morchella offline" width="240" />
      <br />
      <sub><strong>Android PoC (<code>co.virtus.poc</code>)</strong>: 100% offline on-device inference via ONNX Runtime Mobile (<code>130 ms</code> in emulator; 10 genera; edibility safety disclaimer). APK available at <a href="mobile/poc/app-debug.apk"><code>mobile/poc/app-debug.apk</code></a>.</sub>
    </td>
  </tr>
</table>

### Quantitative Snapshot

* **In-domain visual classifiers (`FungiTastic v002`, `val`, 3,452 obs.):**
  * **ResNet-18 (baseline):** `0.955` obs. macro-F1 (`95.9%` obs. accuracy; `test`: `0.9463` / `95.79%`), `44.80 MB` weights, `37.10 ms` PC CPU median.
  * **MobileNetV3-Large S5-C (selected):** `0.972` [95% CI `0.964; 0.979`] obs. macro-F1 (`97.7%` obs. accuracy), `17.06 MB` PyTorch weights (`~16.1 MB` ONNX), `20.70 ms` PC CPU median.
* **Zero-finetuning external validation (`ext_full_001`, 4,895 obs. / 9,649 images):**
  * **Full external set:** `0.766` macro-F1 · `85.8%` accuracy.
  * **Colombia (iNaturalist + Mushroom Observer, 3,348 obs.):** `0.772` macro-F1 · `88.3%` accuracy.
  * **Orinoquía (Meta, Casanare, Arauca, Vichada; 309 obs., 8 genera):** `0.721` macro-F1 · `77.0%` accuracy.
  * **MIND.Funga v2 (1,547 obs., 8 genera):** `0.763` macro-F1 · `80.3%` accuracy.
  * Dominant domain-shift error: *Auricularia* predicted as *Trametes* (106 obs.) or *Pleurotus* (76 obs.).
* **Frozen-backbone multimodality (S9–S11):**
  * Variants `A` (image `0.971674`), `B` (+GPS `0.971674`), `C` (+GPS+climate `0.971950`), and `D` (+substrate `0.971880`) showed confidence intervals overlapping zero; **A (image-only)** was retained as the operational configuration while non-linear joint fusion is explored next semester.

---

## Day-1 Quickstart for Next Semester's Team

> **OneDrive Warning:** Do **not** clone this repository inside a OneDrive-synced folder. `data/raw/` and `runs/` will cause sync conflicts and heavy bandwidth usage. Work outside OneDrive (e.g., `D:\Dev\edge-ai-virtus`) or exclude those folders.

### 1. Clone with Git LFS (Required for Checkpoints & APK)

Model checkpoints (`runs/**/*.pt`) and the PoC APK (`mobile/**/*.apk`) are stored via **Git LFS**. Without `git lfs pull`, you will only get tiny LFS text pointers:

```powershell
git clone https://github.com/cesarspc/edge-ai-virtus.git
cd edge-ai-virtus
git lfs install
git lfs pull
```

### 2. Install Environments (Python 3.12 on Windows 11, `curl` in `PATH`)

```powershell
# Base environment (dataset acquisition and auditing)
pip install -r requirements.txt

# Training environment (install PyTorch for your GPU/CPU from pytorch.org first)
# Example NVIDIA CUDA 12.4:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-train.txt

# Optional: report figure/PDF regeneration (MiKTeX / TeX Live required for .tex)
pip install -r requirements-report.txt
```

### 3. Rebuild Tables & Download Local Images (`v002`)

Raw datasets (`data/raw/`) and processed tables (`data/processed/`) stay local due to size and mixed image licenses, and are deterministically rebuilt with SHA-256 verification:

```powershell
# 1. Acquire metadata and run audit (~0.7 GB)
python scripts/data/acquire_datasets.py
python scripts/data/audit_datasets.py

# 2. Build v002 tables and download FungiTastic images (~1.1 GB, resumable)
powershell -ExecutionPolicy Bypass -File scripts/run_baseline.ps1 -DatasetOnly
python scripts/data/build_dataset.py --config configs/dataset_v002.yaml --check

# 3. Verify training environment (must end with "LISTO")
python scripts/train/check_env.py --config configs/train/s5_mobilenet_v3_large_v002_c.yaml
```

*(For external evaluation data, see [`docs/prueba_externa.md`](docs/prueba_externa.md); for CHELSA climate data and `s8_s9_context_v002`, see [`docs/s9_clima_auditoria.md`](docs/s9_clima_auditoria.md) and [`docs/s8_multimodalidad.md`](docs/s8_multimodalidad.md)).*

### 4. Run Tests, Reproduce Reports, or Package for Android

```powershell
# Run repository unit tests
python -m pytest tests -q

# Rebuild S11 report (requires local v002 and ext_full_001 data)
python scripts/train/evaluate_s11.py
python scripts/reports/build_s11_report.py

# Export a trained checkpoint (.pt) to ONNX & package into an Android APK
# -> Follow the full step-by-step guide in mobile/README.en.md
```

---

## Prioritized Roadmap for Next Semester

From Section 10 of [`reports/InformeFinal_VIRTUS.pdf`](reports/InformeFinal_VIRTUS.pdf):

1. **Expand taxonomic coverage (high priority):** scale beyond the initial 10 genera to cover macromycete genera relevant to Colombia, using long-tail training strategies and hierarchical fallbacks when genus-level confidence is low.
2. **Close the Colombia & Orinoquía domain gap:** curate and incorporate local photographs respecting per-image licenses, review community labels, and inspect dominant confusions (*Auricularia* ↔ *Trametes* / *Pleurotus*) plus the 40 persistent multi-seed error cases.
3. **Redesign multimodal fusion & complete Model D:** audit why substrate had low precision in 1,811 `train` observations vs. 1 in `val`, align fields with what field users can realistically supply on Android ([`docs/android_metadatos.md`](docs/android_metadatos.md)), and test non-linear two-stage fusion across multiple seeds (`scripts/train/run_s8_s9.py`).
4. **Calibration, abstention & interpretability:** calibrate model probabilities to reduce the current ECE (`~0.142`), define an abstention threshold for out-of-distribution specimens or blurry images, and extend Grad-CAM error inspection.
5. **Final `ClosedSet-Test` evaluation & mobile consolidation:** freeze protocol before running `scripts/train/evaluate_s5_final.py` on `v002` `ClosedSet-Test`, and benchmark end-to-end latency (median/P90), peak RAM, APK footprint, and climate sync on physical Android phones.

---

## Non-Negotiable Methodological Rules

1. **Evaluate by observation, not per photo:** all photographs of a single specimen stay in the same split; observation predictions average image probabilities (`mean_prob`).
2. **Primary metric = observation-level `macro_f1`:** prevents abundant genera (*Amanita*, *Trametes*) from masking errors on low-support genera (*Morchella*, *Hericium*, *Geastrum*).
3. **Protect `ClosedSet-Test`:** use `val` only for tuning and checkpoint selection; MobileNet's `ClosedSet-Test` remains reserved for a single final evaluation (`evaluate_s5_final.py`).
4. **Keep raw data local:** `data/raw/` and `data/processed/` are never committed to Git because of mixed licenses (CC-BY-NC, CC-BY-SA, etc.).
5. **Traceability of numbers & cleaning:** every transformation lives in `scripts/data/build_dataset.py` (logged in `cleaning_log.csv`), and reported figures carry `SOURCE_REPORTED`, `LOCAL_VERIFIED`, `DERIVED`, or `NOT_VERIFIED` provenance tags.

---

## Repository Layout

```text
edge-ai-virtus/
├── README.md                     # Primary Spanish guide (default)
├── README.en.md                  # English overview & onboarding guide (this file)
├── requirements*.txt             # Base, training, and reporting dependencies
├── configs/                      # Dataset definitions (v001, v002) and training YAMLs
├── data/
│   ├── manifests/                # Source inventory, raw file SHA-256s, and API query logs
│   ├── schemas/                  # Metadata provenance schema
│   ├── taxonomy/v002/            # Genus → family → order → class → phylum mapping
│   ├── versions/                 # Immutable dataset versions (v001, v002, ext_co_001, ext_full_001)
│   ├── raw/                      # Original metadata & images (LOCAL ONLY, gitignored)
│   └── processed/                # Deterministic processed tables (LOCAL ONLY, gitignored)
├── docs/                         # Technical protocols and contracts (see docs/README.en.md)
├── mobile/                       # Android PoC (app-debug.apk, model_metadata.json, ONNX→APK guide)
├── notebooks/                    # Reproducible initial audit notebook
├── output/pdf/                   # Compiled deliverable PDF copies for S9–S10 and S11
├── reports/                      # 2026-III Final Report, scope.pdf, weekly PDFs & tables (see reports/README.en.md)
├── runs/                         # Checkpoints (.pt via Git LFS), logs, and metrics
├── scripts/
│   ├── data/                     # Metadata-first acquisition, audit, curation, and image download
│   ├── train/                    # Training, modular pipeline (pipeline/), evaluation, and stability
│   └── reports/                  # Table, figure, and LaTeX report builders
└── tests/                        # Unit and regression tests for the pipeline
```
