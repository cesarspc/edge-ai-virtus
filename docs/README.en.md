[Español](README.md) | **English**

# Technical Documentation Index (`docs/`)

This directory contains the technical protocols, data contracts, audits, and guidelines for `edge-ai-virtus` (written in Spanish as the repository's primary documentation language). Use this index to find the right file quickly.

---

## 1. Getting Started, Reproducibility & Core Protocol (Read First)

| Document | Topic | Status |
|---|---|---|
| [`reproducibilidad_git.md`](reproducibilidad_git.md) | Git LFS setup for `.pt` checkpoints (and `.apk`), what is tracked vs local-only, and how to re-run evaluations. | Current |
| [`baseline_v002.md`](baseline_v002.md) | Official `v002` protocol (FungiTastic 10 genera), `ClosedSet-Test` protection, `run_baseline.ps1` / `train_visible.ps1`, pause/resume, and ResNet-18 results. | Current |
| [`../mobile/README.en.md`](../mobile/README.en.md) | **Android PoC & APK Deployment Guide** (English): exporting `.pt` to ONNX (`virtus_classifier.onnx`), `model_metadata.json` contract, desktop parity checks, and ONNX Runtime Mobile APK packaging. | Current |

---

## 2. Visual Models, Taxonomy & Stability (Weeks 5–7)

| Document | Topic | Status |
|---|---|---|
| [`s5_mobilenet_v002.md`](s5_mobilenet_v002.md) | MobileNetV3-Large trials A–D, synthetic PC CPU profile, selection of trial C, and `evaluate_s5_final.py` protocol (`ClosedSet-Test` still pending). | Current (`test` pending) |
| [`s6_taxonomia_pipeline.md`](s6_taxonomia_pipeline.md) | Taxonomic mapping (`data/taxonomy/v002/`), hierarchical metrics (genus to phylum), and modular `scripts/train/pipeline/` design. | Current |
| [`recortes_v002.md`](recortes_v002.md) | Frozen-C crop sensitivity and paired 2 × 2 finetuning with 75% center crop (seed 42). | Completed |
| [`control_stability_v002.md`](control_stability_v002.md) | Control finetuning repeats across seeds 42, 43, and 44 (`0.9732 ± 0.0037`), 40 persistent errors, and 67 seed-sensitive observations. | Completed |

---

## 3. External Validation (Colombia, Orinoquía & MIND.Funga)

| Document | Topic | Status |
|---|---|---|
| [`prueba_externa.md`](prueba_externa.md) | Evaluation of MobileNet S5-C on `ext_full_001` (4,895 obs.) and `ext_co_001` (Colombia + 309 Orinoquía obs.) and domain-shift analysis. | Completed |

---

## 4. Multimodality, Metadata Audits & Android Contract (Weeks 8–10)

| Document | Topic | Status |
|---|---|---|
| [`s8_multimodalidad.md`](s8_multimodalidad.md) | Corrected incremental protocol (`A` image, `B` image+GPS, `C` image+GPS+climate), why `runs/s8_multimodal_v002/` is exploratory, and commands for joint GPU training (`run_s8_s9.py`). | Current (joint GPU pending) |
| [`s9_clima_auditoria.md`](s9_clima_auditoria.md) | CHELSA normals (`climaticData.zip`), metadata audit (including the 1,811 low-precision substrate records in `train` vs 1 in `val`), and preliminary visual review. | Current |
| [`s9_s10_ejecucion.md`](s9_s10_ejecucion.md) | CPU experiment with frozen S5-C visual branch + logistic regression (`A/B/C/D`), plus commands to run full joint GPU training. | Current |
| [`android_metadatos.md`](android_metadatos.md) | Android metadata acquisition contract for GPS, date, elevation, habitat, substrate, CHELSA vs ERA5-Land, and environmental sensors with offline fallbacks. | Current |
| [`s9_geolocation_climate.md`](s9_geolocation_climate.md) | Climate package download and GPS-only / geo+climate diagnostic from commit `be1036b` (note: GPS-only B is a diagnostic, not incremental `B = image + GPS`). | Reference / Diagnostic |

---

## 5. Historical Milestone Documents

Kept for decision traceability, **not** as current operational instructions:

* [`handoff_fase4_entrenamiento.md`](handoff_fase4_entrenamiento.md) — Early handoff note for `v001` prior to the first training run (2026-09-26).
* [`seguimiento_s5_s6.md`](seguimiento_s5_s6.md) — Mid-campaign status log when S5 trials B–D were still pending (2026-10-17).
* [`propuesta_recortes_v002.md`](propuesta_recortes_v002.md) — Original design proposal before executing the experiments in `recortes_v002.md`.
