**Español** | [English](README.en.md)

# Índice de Documentación Técnica (`docs/`)

Esta carpeta reúne los protocolos, contratos de datos, auditorías y guías técnicas de `edge-ai-virtus`. Para orientarse rápido al iniciar el siguiente semestre, sigue el orden sugerido abajo.

---

## 1. Arranque, reproducibilidad y protocolo base (leer primero)

| Documento | Qué explica | Estado |
|---|---|---|
| [`reproducibilidad_git.md`](reproducibilidad_git.md) | Uso obligatorio de Git LFS para checkpoints `.pt` (y `.apk`), qué vive en Git vs local y cómo regenerar evaluaciones. | Vigente |
| [`baseline_v002.md`](baseline_v002.md) | Protocolo oficial `v002` (FungiTastic 10 géneros), protección de `ClosedSet-Test`, scripts `run_baseline.ps1` / `train_visible.ps1`, pausa/reanudación y resultados ResNet-18. | Vigente |
| [`../mobile/README.md`](../mobile/README.md) | **Guía de despliegue Android / PoC**: cómo exportar `.pt` a ONNX (`virtus_classifier.onnx`), contrato `model_metadata.json`, paridad numérica y empaquetado en APK con ONNX Runtime Mobile. | Vigente |

---

## 2. Modelos visuales, taxonomía y estabilidad (Semanas 5–7)

| Documento | Qué explica | Estado |
|---|---|---|
| [`s5_mobilenet_v002.md`](s5_mobilenet_v002.md) | Comparación de arquitectura móvil (MobileNetV3-Large ensayos A–D), perfil de tamaño/latencia en PC y protocolo de evaluación final en `test` (`evaluate_s5_final.py`, **pendiente de ejecutar**). | Vigente (`test` pendiente) |
| [`s6_taxonomia_pipeline.md`](s6_taxonomia_pipeline.md) | Mapeo taxonómico (`data/taxonomy/v002/`), métricas jerárquicas (género → filo) y modularización de `scripts/train/pipeline/`. | Vigente |
| [`recortes_v002.md`](recortes_v002.md) | Sensibilidad con C congelado y comparación pareada 2 × 2 con recorte central del 75 % (semilla 42). | Completado |
| [`control_stability_v002.md`](control_stability_v002.md) | Repetición del ajuste control con semillas 42, 43 y 44, variabilidad (`0,9732 ± 0,0037`) y 40 errores persistentes. | Completado |

---

## 3. Validación externa (Colombia, Orinoquía y MIND.Funga)

| Documento | Qué explica | Estado |
|---|---|---|
| [`prueba_externa.md`](prueba_externa.md) | Construcción y evaluación de MobileNet S5-C en `ext_full_001` (4.895 obs.) y `ext_co_001` (Colombia + 309 obs. de Orinoquía por departamento) y brecha de dominio. | Completado |

---

## 4. Multimodalidad, metadatos y contrato Android (Semanas 8–10)

| Documento | Qué explica | Estado |
|---|---|---|
| [`s8_multimodalidad.md`](s8_multimodalidad.md) | Protocolo incremental corregido (`A` imagen, `B` imagen+GPS, `C` imagen+GPS+clima), diferencia frente al ensayo exploratorio `runs/s8_multimodal_v002/` y comandos para entrenamiento conjunto en GPU (`run_s8_s9.py`). | Vigente (GPU conjunto pendiente) |
| [`s9_clima_auditoria.md`](s9_clima_auditoria.md) | Descarga de normales climáticas CHELSA (`climaticData.zip`), auditoría de metadatos (incluidos los 1.811 casos de baja precisión de sustrato en `train` vs 1 en `val`) y revisión visual preliminar. | Vigente |
| [`s9_s10_ejecucion.md`](s9_s10_ejecucion.md) | Resumen del experimento ejecutado en CPU con rama visual S5-C congelada y regresión logística (`A/B/C/D`), más comandos para lanzar el ajuste conjunto completo. | Vigente |
| [`android_metadatos.md`](android_metadatos.md) | Contrato de captura en Android para GPS, fecha, elevación, hábitat, sustrato, CHELSA vs ERA5-Land y sensores ambientales, con reglas de *fallback* offline. | Vigente |
| [`s9_geolocation_climate.md`](s9_geolocation_climate.md) | Descarga climática y diagnóstico `geolocation` / `geo_climate` del commit `be1036b` (su modo B solo-GPS es un diagnóstico y no sustituye `B = imagen + GPS`). | Referencia / Diagnóstico |

---

## 5. Documentos históricos de fases anteriores

Se conservan para trazabilidad de decisiones tomadas durante el semestre, pero **no deben usarse como guía operativa vigente**:

* [`handoff_fase4_entrenamiento.md`](handoff_fase4_entrenamiento.md) — Guía de traspaso previa al primer entrenamiento en `v001` (2026-09-26).
* [`seguimiento_s5_s6.md`](seguimiento_s5_s6.md) — Bitácora intermedia cuando los ensayos B–D de S5 estaban pendientes (2026-10-17).
* [`propuesta_recortes_v002.md`](propuesta_recortes_v002.md) — Propuesta de diseño previa a ejecutar los experimentos documentados en `recortes_v002.md`.
