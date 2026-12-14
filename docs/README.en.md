[Español](README.md) | **English**

# Technical Documentation Index (`docs/`)

This directory contains the experimental protocols, data contracts, audits, and design specifications for `edge-ai-virtus` (authored in Spanish as the project's primary technical language).

---

## 1. Core Protocol, Reproducibility & Mobile Deployment

| Document | Topic | Status |
|---|---|---|
| [`reproducibilidad_git.md`](reproducibilidad_git.md) | Git LFS setup for `.pt` checkpoints (and `.apk`), tracked vs. local-only artifacts, and evaluation reproduction. | Current |
| [`baseline_v002.md`](baseline_v002.md) | Official `v002` protocol (FungiTastic 10 genera), `ClosedSet-Test` isolation, `run_baseline.ps1` / `train_visible.ps1`, pause/resume, and ResNet-18 results. | Current |
| [`../android-poc/README.en.md`](../android-poc/README.en.md) | **Android Prototype (Kotlin + ONNX Runtime Mobile)**: PyTorch-to-ONNX export via [`scripts/mobile/export_android_model.py`](../scripts/mobile/export_android_model.py), parity checks, Gradle build, and APK installation. | Current |
| [`../android-poc/VALIDACION_BIOLOGICA.md`](../android-poc/VALIDACION_BIOLOGICA.md) | Field capture and biological validation protocol for the Android PoC *(Spanish)*. | Current |

---

## 2. Visual Models, Taxonomy & Stability

| Document | Topic | Status |
|---|---|---|
| [`s5_mobilenet_v002.md`](s5_mobilenet_v002.md) | Mobile architecture comparison (MobileNetV3-Large trials A–D), synthetic PC CPU profile, and `evaluate_s5_final.py` protocol (`ClosedSet-Test` still pending). | Current (`test` pending) |
| [`s6_taxonomia_pipeline.md`](s6_taxonomia_pipeline.md) | `data/taxonomy/v002/` generation, hierarchical metrics (genus to phylum), and modular `scripts/train/pipeline/` architecture. | Current |
| [`recortes_v002.md`](recortes_v002.md) | Controlled sensitivity and paired 2 × 2 finetuning study with 75% center crops (seed 42). | Completed |
| [`control_stability_v002.md`](control_stability_v002.md) | Control finetuning repeats across seeds 42, 43, and 44 (`0.9732 ± 0.0037`), 40 persistent errors, and 67 seed-sensitive observations. | Completed |

---

## 3. External Validation (Domain Shift)

| Document | Topic | Status |
|---|---|---|
| [`prueba_externa.md`](prueba_externa.md) | Evaluation of MobileNet S5-C on `ext_full_001` (4,895 obs.) and `ext_co_001` (Colombia + 309 Orinoquía obs.) and domain-shift analysis. | Completed |

---

## 4. Multimodality, Metadata Audits & Android Contract

| Document | Topic | Status |
|---|---|---|
| [`s8_multimodalidad.md`](s8_multimodalidad.md) | Incremental protocol (`A` image, `B` image+GPS, `C` image+GPS+climate), distinction vs. exploratory `runs/s8_multimodal_v002/`, and joint GPU training (`run_s8_s9.py`). | Current (joint GPU pending) |
| [`s9_clima_auditoria.md`](s9_clima_auditoria.md) | CHELSA normals (`climaticData.zip`), metadata audit (including the 1,811 low-precision substrate records in `train` vs. 1 in `val`), and preliminary visual review. | Current |
| [`s9_s10_ejecucion.md`](s9_s10_ejecucion.md) | CPU experiment with frozen S5-C visual branch + logistic regression (`A/B/C/D`), plus commands for joint GPU training. | Current |
| [`android_metadatos.md`](android_metadatos.md) | Android metadata acquisition contract for GPS, timestamp, elevation, habitat, substrate, CHELSA vs. ERA5-Land, and environmental sensors with offline fallbacks. | Current |
| [`s9_geolocation_climate.md`](s9_geolocation_climate.md) | Climate package download and GPS-only / geo+climate diagnostic from commit `be1036b` (GPS-only B is a diagnostic, not incremental `B = image + GPS`). | Reference / Diagnostic |

---

## 5. Historical Design & Milestone Logs

Preserved for experimental traceability:

* [`handoff_fase4_entrenamiento.md`](handoff_fase4_entrenamiento.md) — Early `v001` setup note prior to the first baseline training run (2026-09-26).
* [`seguimiento_s5_s6.md`](seguimiento_s5_s6.md) — Mid-campaign progress log during S5 and S6 development (2026-10-17).
* [`propuesta_recortes_v002.md`](propuesta_recortes_v002.md) — Experimental design proposal preceding the completed crop study in `recortes_v002.md`.
