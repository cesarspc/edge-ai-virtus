**Español** | [English](README.en.md)

# Índice de Reportes — `edge-ai-virtus`

Este directorio conserva todos los entregables formales, informes semanales, tablas cuantitativas, figuras y auditorías generadas durante el semestre **2026-III**. Para no romper las verificaciones SHA-256 de los manifiestos de reproducibilidad, las carpetas de resultados conservan sus rutas originales y se indexan aquí por orden de lectura.

---

## 1. Documentos principales (empezar aquí)

| Documento | Descripción | Enlace |
|---|---|---|
| **Informe Final 2026-III** | Documento maestro de cierre del semestre (16 págs.): resultados de todas las fases, selección visual, validación externa, multimodalidad, PoC Android, guía día 1 y hoja de ruta. | [`InformeFinal_VIRTUS.pdf`](InformeFinal_VIRTUS.pdf) |
| **Alcance del proyecto** | Delimitación inicial: 10 géneros objetivo, casos de uso ($M_A$–$M_D$), criterios de éxito y perfil funcional móvil. | [`scope.pdf`](scope.pdf) |

---

## 2. Informes cronológicos por semana / fase

| Etapa | Tema principal | PDF / Markdown | Fuente LaTeX | Notas aclaratorias |
|---|---|---|---|---|
| **Semana 2** | Auditoría *metadata-first* de 7 fuentes | [`week_02_results.pdf`](week_02_results.pdf) · [`week_02_dataset_audit.md`](week_02_dataset_audit.md) | [`week_02_results.tex`](week_02_results.tex) | Diagnóstico sin descargar ni transformar imágenes. Tablas en [`audit/`](audit/). |
| **Semanas 3–4** | Curaduría `v002` y línea base ResNet-18 | [`baseline_v002/README.md`](baseline_v002/README.md) | [`dataset_v002_training_report.tex`](dataset_v002_training_report.tex) | ResNet-18 en FungiTastic `v002` (`val` macro-F1 obs. 0,9545; `test` 0,9463). |
| **Semanas 5–6** | MobileNetV3-Large (A–D) y taxonomía | [`week_05_06_results.pdf`](week_05_06_results.pdf) | [`week_05_06_results.tex`](week_05_06_results.tex) | Selección de MobileNet C (`0,972` en `val`), jerarquía taxonómica y especies difíciles. |
| **Semanas 7–8 (completo)** | Recortes 75 %, estabilidad, **validación externa** y fusión S8 | [`week_07_08.pdf`](week_07_08.pdf) | [`week_07_08.tex`](week_07_08.tex) | **Versión recomendada para S7–S8**: incluye la sección de validación externa en Colombia y MIND.Funga. |
| **Semanas 7–8 (base)** | Recortes 75 %, estabilidad (3 semillas) y fusión S8 | [`week_07_08/main.pdf`](week_07_08/main.pdf) | [`week_07_08/main.tex`](week_07_08/main.tex) | Versión previa sin las figuras externas; sirve como referencia tipográfica de S9–S10. |
| **Semanas 9–10** | Clima CHELSA y sustrato con rama visual congelada | [`week_09_10/main.pdf`](week_09_10/main.pdf) · [`s9_s10/REPORTE.md`](s9_s10/REPORTE.md) | [`week_09_10/main.tex`](week_09_10/main.tex) | Copia entregable idéntica en [`../output/pdf/reporte_s9_s10_virtus.pdf`](../output/pdf/reporte_s9_s10_virtus.pdf). |
| **Semana 11** | Variantes A–F, sensibilidad, matrices y Grad-CAM | [`week_11/main.pdf`](week_11/main.pdf) | [`week_11/main.tex`](week_11/main.tex) | Copia entregable idéntica en [`../output/pdf/reporte_s11_virtus.pdf`](../output/pdf/reporte_s11_virtus.pdf). |

---

## 3. Carpetas de evidencia, tablas y figuras por tema

| Carpeta | Contenido | Archivo resumen |
|---|---|---|
| [`audit/`](audit/) | Tablas CSV/JSON de inventario, duplicados, solapamientos y cola larga (Semana 2) + candidato Orinoquía. | [`orinoquia_external_candidate.md`](audit/orinoquia_external_candidate.md) |
| [`baseline_v002/`](baseline_v002/) | Métricas, pares de confusión y listas de errores de ResNet-18 `v002`. | [`baseline_v002/README.md`](baseline_v002/README.md) |
| [`s5/`](s5/) | Selección congelada (`selected_model.json`), perfil de arquitectura, auditoría y comparaciones pareadas A–D. | [`s5/development_results.md`](s5/development_results.md) · [`AUDITORIA_Y_REPRODUCCION.md`](s5/comparison/AUDITORIA_Y_REPRODUCCION.md) |
| [`s6/`](s6/) | Métricas por género, familia, orden, clase y filo, y desglose por especie. | [`s6/README.md`](s6/README.md) |
| [`crops_v002/`](crops_v002/) | Sensibilidad con C congelado, piloto y ajuste completo con recorte central 75 %, y estabilidad con semillas 42–44. | [`completed_seed42/RESULTS.md`](crops_v002/completed_seed42/RESULTS.md) · [`control_stability/results/RESULTS.md`](crops_v002/control_stability/results/RESULTS.md) |
| [`external/`](external/) | Evaluación de MobileNet S5-C en `ext_full_001` (4.895 obs.) y `ext_co_001` (Colombia + 309 obs. de Orinoquía). | [`ext_full_001/README.md`](external/ext_full_001/README.md) · [`ext_co_001/README.md`](external/ext_co_001/README.md) |
| [`s9/`](s9/) | Auditorías de metadatos ambientales, revisión visual preliminar de 6 casos y `preflight.json`. | [`validation/REPORT.md`](s9/validation/REPORT.md) · [`visual_review/REVIEW.md`](s9/visual_review/REVIEW.md) |
| [`s9_s10/`](s9_s10/) | Resultados congelados de A–D, perturbaciones, bootstrap y verificación SHA-256. | [`s9_s10/REPORTE.md`](s9_s10/REPORTE.md) |
| [`week_11/`](week_11/) | Evidencia cuantitativa A–F (`evidencia.json`, CSVs) y fuentes LaTeX del reporte S11. | [`week_11/main.pdf`](week_11/main.pdf) |
| [`figures/`](figures/) | Gráficas PNG listas para informes y presentaciones (curvas, matrices, F1 por género, cola larga, tamaño/velocidad). | Ver PNGs en [`figures/`](figures/) |

---

## 4. Artefactos locales excluidos de Git (y cómo regenerarlos)

Por tamaño o restricciones de licencia de fotografías de terceros (`.gitignore`), los siguientes artefactos **no se versionan en Git** y se regeneran localmente cuando ya se tienen los datos descargados:

* **`reports/week_11/{confusion,confusion_externo,entrenamiento,gradcam}.png`**:
  ```powershell
  python scripts/train/evaluate_s11.py
  python scripts/reports/build_s11_report.py
  ```
* **`reports/external/ext_full_001/galeria/`** (16 láminas PDF/PNG con ejemplos de Colombia y MIND.Funga) y **`reports/images/`**:
  ```powershell
  python scripts/reports/make_external_gallery.py
  python scripts/reports/make_s7_external_figures.py
  ```
* **Reproducción de tablas S5/S6 y S9–S10 sin reentrenar**:
  ```powershell
  python scripts/reports/analyze_s5_s6.py --resamples 10000 --seed 42
  python scripts/reports/build_s5_s6_tables.py
  python scripts/reports/build_s9_s10_report.py
  ```
