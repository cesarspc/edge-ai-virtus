[Español](README.md) | **English**

# Reports Index — `edge-ai-virtus`

This directory stores all formal deliverables, weekly reports, quantitative tables, figures, and audits produced during the **2026-III** semester. To preserve SHA-256 provenance verification across manifests and scripts, experiment folders keep their original paths and are indexed here in reading order.

---

## 1. Main Documents (Start Here)

| Document | Description | Link |
|---|---|---|
| **Final Report 2026-III** *(Spanish)* | Master semester handoff report (16 pages): end-to-end results, visual model selection, external validation, multimodality, Android PoC, Day-1 setup guide, and prioritized roadmap. | [`InformeFinal_VIRTUS.pdf`](InformeFinal_VIRTUS.pdf) |
| **Project Scope** *(Spanish)* | Problem framing: initial 10 genera, use cases ($M_A$–$M_D$), success criteria, candidate architectures, and mobile functional profile. | [`scope.pdf`](scope.pdf) |

---

## 2. Chronological Weekly / Phase Reports

| Stage | Focus | PDF / Markdown | LaTeX Source | Notes |
|---|---|---|---|---|
| **Week 2** | Metadata-first audit of 7 fungal data sources | [`week_02_results.pdf`](week_02_results.pdf) · [`week_02_dataset_audit.md`](week_02_dataset_audit.md) | [`week_02_results.tex`](week_02_results.tex) | Audit without downloading or modifying images. Tables in [`audit/`](audit/). |
| **Weeks 3–4** | `v002` curation and ResNet-18 baseline | [`baseline_v002/README.md`](baseline_v002/README.md) | [`dataset_v002_training_report.tex`](dataset_v002_training_report.tex) | ResNet-18 on FungiTastic `v002` (`val` obs. macro-F1 0.9545; `test` 0.9463). |
| **Weeks 5–6** | MobileNetV3-Large (A–D) and taxonomy metrics | [`week_05_06_results.pdf`](week_05_06_results.pdf) | [`week_05_06_results.tex`](week_05_06_results.tex) | Selection of MobileNet C (0.972 `val` obs. macro-F1), taxonomic hierarchy, and hard species. |
| **Weeks 7–8 (full)** | 75% crops, seed stability, **external validation**, and S8 fusion | [`week_07_08.pdf`](week_07_08.pdf) | [`week_07_08.tex`](week_07_08.tex) | **Recommended S7–S8 version**: includes Colombia & MIND.Funga external evaluation. |
| **Weeks 7–8 (base)** | 75% crops, 3-seed stability, and exploratory S8 fusion | [`week_07_08/main.pdf`](week_07_08/main.pdf) | [`week_07_08/main.tex`](week_07_08/main.tex) | Earlier draft without external figures; used as typography template for S9–S10. |
| **Weeks 9–10** | CHELSA climate & substrate with frozen visual branch | [`week_09_10/main.pdf`](week_09_10/main.pdf) · [`s9_s10/REPORTE.md`](s9_s10/REPORTE.md) | [`week_09_10/main.tex`](week_09_10/main.tex) | Identical deliverable copy at [`../output/pdf/reporte_s9_s10_virtus.pdf`](../output/pdf/reporte_s9_s10_virtus.pdf). |
| **Week 11** | Variants A–F, perturbation sensitivity, confusion matrices, Grad-CAM | [`week_11/main.pdf`](week_11/main.pdf) | [`week_11/main.tex`](week_11/main.tex) | Identical deliverable copy at [`../output/pdf/reporte_s11_virtus.pdf`](../output/pdf/reporte_s11_virtus.pdf). |

---

## 3. Evidence, Tables, and Figures by Topic

| Folder | Contents | Summary File |
|---|---|---|
| [`audit/`](audit/) | Week 2 inventory, duplicates, overlaps, long-tail CSV/JSONs + Orinoquía candidate audit. | [`orinoquia_external_candidate.md`](audit/orinoquia_external_candidate.md) |
| [`baseline_v002/`](baseline_v002/) | ResNet-18 `v002` metrics, confusion pairs, and error lists. | [`baseline_v002/README.md`](baseline_v002/README.md) |
| [`s5/`](s5/) | Frozen selection (`selected_model.json`), architecture profile, audit, and A–D paired comparisons. | [`s5/development_results.md`](s5/development_results.md) · [`AUDITORIA_Y_REPRODUCCION.md`](s5/comparison/AUDITORIA_Y_REPRODUCCION.md) |
| [`s6/`](s6/) | Taxonomic metrics (genus through phylum) and species breakdown. | [`s6/README.md`](s6/README.md) |
| [`crops_v002/`](crops_v002/) | Frozen-C crop sensitivity, 75% center crop finetuning, and seed 42–44 stability study. | [`completed_seed42/RESULTS.md`](crops_v002/completed_seed42/RESULTS.md) · [`control_stability/results/RESULTS.md`](crops_v002/control_stability/results/RESULTS.md) |
| [`external/`](external/) | MobileNet S5-C evaluation on `ext_full_001` (4,895 obs.) and `ext_co_001` (Colombia + 309 Orinoquía obs.). | [`ext_full_001/README.md`](external/ext_full_001/README.md) · [`ext_co_001/README.md`](external/ext_co_001/README.md) |
| [`s9/`](s9/) | Environmental metadata audits, 6-case preliminary visual triage, and `preflight.json`. | [`validation/REPORT.md`](s9/validation/REPORT.md) · [`visual_review/REVIEW.md`](s9/visual_review/REVIEW.md) |
| [`s9_s10/`](s9_s10/) | Frozen-backbone A–D results, perturbations, bootstrap, and SHA-256 verification. | [`s9_s10/REPORTE.md`](s9_s10/REPORTE.md) |
| [`week_11/`](week_11/) | Quantitative evidence for variants A–F (`evidencia.json`, CSVs) and LaTeX report sources. | [`week_11/main.pdf`](week_11/main.pdf) |
| [`figures/`](figures/) | Versioned PNG charts ready for slides and reports (training curves, confusion matrices, genus F1, long-tail, size/speed). | Browse PNGs in [`figures/`](figures/) |

---

## 4. Local Artifacts Excluded from Git (and How to Rebuild Them)

Because of file sizes or third-party image licensing (`.gitignore`), the following artifacts are **not committed to Git** and can be rebuilt locally once datasets/images are present:

* **`reports/week_11/{confusion,confusion_externo,entrenamiento,gradcam}.png`**:
  ```powershell
  python scripts/train/evaluate_s11.py
  python scripts/reports/build_s11_report.py
  ```
* **`reports/external/ext_full_001/galeria/`** (16-page PDF/PNG gallery of Colombia and MIND.Funga examples) and **`reports/images/`**:
  ```powershell
  python scripts/reports/make_external_gallery.py
  python scripts/reports/make_s7_external_figures.py
  ```
* **Rebuilding S5/S6 and S9–S10 tables/PDFs without retraining**:
  ```powershell
  python scripts/reports/analyze_s5_s6.py --resamples 10000 --seed 42
  python scripts/reports/build_s5_s6_tables.py
  python scripts/reports/build_s9_s10_report.py
  ```
