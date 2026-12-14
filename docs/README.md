**Español** | [English](README.en.md)

# Índice de Documentación Técnica (`docs/`)

Esta carpeta reúne los protocolos experimentales, contratos de datos, auditorías y especificaciones de diseño de `edge-ai-virtus`.

---

## 1. Protocolo base, reproducibilidad y despliegue móvil

| Documento | Qué describe | Estado |
|---|---|---|
| [`reproducibilidad_git.md`](reproducibilidad_git.md) | Uso de Git LFS para checkpoints `.pt` (y `.apk`), alcance de archivos publicados vs. locales y regeneración de evaluaciones. | Vigente |
| [`baseline_v002.md`](baseline_v002.md) | Protocolo oficial `v002` (FungiTastic 10 géneros), aislamiento de `ClosedSet-Test`, ejecución con `run_baseline.ps1` / `train_visible.ps1`, pausa/reanudación y resultados de ResNet-18. | Vigente |
| [`../android-poc/README.md`](../android-poc/README.md) | **Prototipo Android (Kotlin + ONNX Runtime Mobile)**: exportación desde PyTorch con [`scripts/mobile/export_android_model.py`](../scripts/mobile/export_android_model.py), pruebas de paridad, compilación Gradle e instalación del APK. | Vigente |
| [`../android-poc/VALIDACION_BIOLOGICA.md`](../android-poc/VALIDACION_BIOLOGICA.md) | Protocolo de captura y validación biológica en campo para la aplicación Android. | Vigente |

---

## 2. Modelos visuales, taxonomía y estabilidad

| Documento | Qué describe | Estado |
|---|---|---|
| [`s5_mobilenet_v002.md`](s5_mobilenet_v002.md) | Comparación de arquitectura móvil (MobileNetV3-Large ensayos A–D), perfil sintético en CPU y protocolo de evaluación final en `test` (`evaluate_s5_final.py`, aún sin ejecutar). | Vigente (`test` pendiente) |
| [`s6_taxonomia_pipeline.md`](s6_taxonomia_pipeline.md) | Construcción de `data/taxonomy/v002/`, métricas jerárquicas (género → filo) y arquitectura modular de `scripts/train/pipeline/`. | Vigente |
| [`recortes_v002.md`](recortes_v002.md) | Estudio controlado de sensibilidad y ajuste pareado 2 × 2 con recorte central del 75 % (semilla 42). | Completado |
| [`control_stability_v002.md`](control_stability_v002.md) | Repeticiones del ajuste control con semillas 42, 43 y 44 (`0,9732 ± 0,0037`), 40 errores persistentes y 67 observaciones variables. | Completado |

---

## 3. Validación externa (cambio de dominio)

| Documento | Qué describe | Estado |
|---|---|---|
| [`prueba_externa.md`](prueba_externa.md) | Evaluación de MobileNet S5-C en `ext_full_001` (4.895 obs.) y `ext_co_001` (Colombia + 309 obs. de Orinoquía por departamento) y análisis de brecha de dominio. | Completado |

---

## 4. Multimodalidad, auditoría de metadatos y contrato Android

| Documento | Qué describe | Estado |
|---|---|---|
| [`s8_multimodalidad.md`](s8_multimodalidad.md) | Protocolo incremental (`A` imagen, `B` imagen+GPS, `C` imagen+GPS+clima), diferencia frente a `runs/s8_multimodal_v002/` y ejecución conjunta en GPU (`run_s8_s9.py`). | Vigente (GPU conjunto pendiente) |
| [`s9_clima_auditoria.md`](s9_clima_auditoria.md) | Descarga de normales climáticas CHELSA (`climaticData.zip`), auditoría de metadatos (incluidos los 1.811 casos de baja precisión de sustrato en `train` frente a 1 en `val`) y revisión visual preliminar. | Vigente |
| [`s9_s10_ejecucion.md`](s9_s10_ejecucion.md) | Ejecución en CPU con rama visual S5-C congelada y regresión logística (`A/B/C/D`), y comandos para entrenamiento conjunto. | Vigente |
| [`android_metadatos.md`](android_metadatos.md) | Contrato de captura en Android para GPS, fecha, elevación, hábitat, sustrato, CHELSA vs. ERA5-Land y sensores ambientales con rutas *offline*. | Vigente |
| [`s9_geolocation_climate.md`](s9_geolocation_climate.md) | Descarga climática y diagnóstico `geolocation` / `geo_climate` del commit `be1036b` (su modo B solo-GPS es un diagnóstico, distinto de `B = imagen + GPS`). | Referencia / Diagnóstico |

---

## 5. Registro histórico de diseño y seguimiento

Documentos de etapas tempranas conservados para trazabilidad experimental:

* [`handoff_fase4_entrenamiento.md`](handoff_fase4_entrenamiento.md) — Nota inicial previa al primer entrenamiento sobre `v001` (2026-09-26).
* [`seguimiento_s5_s6.md`](seguimiento_s5_s6.md) — Registro intermedio durante el desarrollo de S5 y S6 (2026-10-17).
* [`propuesta_recortes_v002.md`](propuesta_recortes_v002.md) — Diseño previo a ejecutar los experimentos documentados en `recortes_v002.md`.
