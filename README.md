**Español** | [English](README.en.md)

# edge-ai-virtus

Investigación universitaria del **Grupo de Investigación VIRTUS** sobre la **identificación multimodal de macromicetos mediante inteligencia artificial en dispositivos móviles** (fotografías, geolocalización, variables climáticas y sustrato).

> **Empieza aquí (traspaso para el próximo semestre):**
> 1. Lee el informe maestro de cierre: [`reports/InformeFinal_VIRTUS.pdf`](reports/InformeFinal_VIRTUS.pdf) (16 págs.).
> 2. Explora el índice ordenado de reportes: [`reports/README.md`](reports/README.md).
> 3. Consulta la guía de documentación técnica: [`docs/README.md`](docs/README.md).
> 4. Revisa la PoC funcional en Android y cómo empaquetar un modelo en `.apk`: [`mobile/README.md`](mobile/README.md).

---

## Estado del proyecto (cierre 2026-III)

| Fase | Estado | Qué se logró y qué queda abierto | Referencia principal |
|---|---|---|---|
| **Fase 1** — Delimitación | Completada | 10 géneros objetivo, casos de uso ($M_A$–$M_D$), restricciones móviles y alcance. | [`reports/scope.pdf`](reports/scope.pdf) |
| **Fase 2** — Auditoría y curaduría | Completada | Auditoría *metadata-first* de 7 fuentes (~0,7 GB) y versiones inmutables `v001` y `v002` (FungiTastic: 43.621 fotos / 25.290 obs.). | [`reports/week_02_dataset_audit.md`](reports/week_02_dataset_audit.md) · [`docs/baseline_v002.md`](docs/baseline_v002.md) |
| **Fase 3** — Línea base visual y taxonomía | Completada | ResNet-18 (referencia) vs. MobileNetV3-Large (ensayos A–D), selección de **MobileNet C** (`0,972` F1 macro obs. en `val`), métricas por familia–filo y pipeline modular en `scripts/train/pipeline/`. | [`reports/week_05_06_results.pdf`](reports/week_05_06_results.pdf) · [`docs/s6_taxonomia_pipeline.md`](docs/s6_taxonomia_pipeline.md) |
| **Fase 4** — Recortes, estabilidad y validación externa | Completada | Estudio de recortes centrales (75 %), estabilidad con 3 semillas (`0,9732 ± 0,0037`) y validación externa sobre **4.895 obs.** (Colombia, Orinoquía y MIND.Funga v2). | [`reports/week_07_08.pdf`](reports/week_07_08.pdf) · [`docs/prueba_externa.md`](docs/prueba_externa.md) |
| **Fase 5** — Multimodalidad incremental | Parcial | Evaluados A–F con rama visual S5-C congelada (CPU) sin mejora concluyente sobre A visual; **pendiente** ajuste conjunto en GPU (`run_s8_s9.py`) y auditoría previa de sustrato para Modelo D. | [`reports/week_11/main.pdf`](reports/week_11/main.pdf) · [`docs/s8_multimodalidad.md`](docs/s8_multimodalidad.md) · [`docs/s9_s10_ejecucion.md`](docs/s9_s10_ejecucion.md) |
| **Fase 6** — Calibración y errores | Parcial | Matrices de confusión, revisión visual preliminar, Grad-CAM y diagnóstico de calibración (`ECE ≈ 0,142`); **pendiente** recalibrar y definir umbral de abstención. | [`reports/InformeFinal_VIRTUS.pdf`](reports/InformeFinal_VIRTUS.pdf) · [`reports/s9/visual_review/REVIEW.md`](reports/s9/visual_review/REVIEW.md) |
| **Fases 7–8** — PoC Android y cierre | PoC funcional | APK instalable offline con ONNX Runtime Mobile (`virtus_classifier.onnx`, `130 ms` en emulador); **pendiente** evaluación final en `ClosedSet-Test` de MobileNet, ampliación de géneros y benchmarks en teléfonos físicos. | [`mobile/README.md`](mobile/README.md) · [`docs/android_metadatos.md`](docs/android_metadatos.md) |

---

## Resultados clave y Prueba de Concepto (PoC)

<table>
  <tr>
    <td width="64%" valign="top">
      <p align="center">
        <img src="reports/figures/s5_s6_size_speed.png" alt="Comparación de parámetros, tamaño y latencia en CPU entre ResNet-18 y MobileNetV3-Large" width="100%" />
      </p>
      <p align="center">
        <img src="reports/s5/comparison/validation_curves.png" alt="Curvas de validación F1 macro por observación para ResNet-18 y MobileNet A-D" width="100%" />
      </p>
    </td>
    <td width="36%" align="center" valign="top">
      <img src="mobile/poc/poc_android_morchella.jpg" alt="PoC funcional en Android clasificando Morchella localmente" width="240" />
      <br />
      <sub><strong>PoC Android (<code>co.virtus.poc</code>)</strong>: inferencia 100 % local sin conexión con ONNX Runtime Mobile (<code>130 ms</code> en emulador; 10 géneros; advertencia de comestibilidad). Instalable en <a href="mobile/poc/app-debug.apk"><code>mobile/poc/app-debug.apk</code></a>.</sub>
    </td>
  </tr>
</table>

### Resumen cuantitativo rápido

* **Clasificador visual en dominio (`FungiTastic v002`, `val`, 3.452 obs.):**
  * **ResNet-18 (referencia):** F1 macro obs. `0,955` (exactitud `95,9 %`; en `test`: `0,9463` / `95,79 %`), `44,80 MB`, `37,10 ms` en CPU de PC.
  * **MobileNetV3-Large S5-C (seleccionado):** F1 macro obs. `0,972` [IC 95 % `0,964; 0,979`] (exactitud `97,7 %`), `17,06 MB` (`~16,1 MB` en ONNX), `20,70 ms` en CPU de PC.
* **Validación externa sin reajuste (`ext_full_001`, 4.895 obs. / 9.649 fotos):**
  * **Conjunto externo completo:** F1 macro `0,766` · exactitud `85,8 %`.
  * **Colombia (iNaturalist + Mushroom Observer, 3.348 obs.):** F1 macro `0,772` · exactitud `88,3 %`.
  * **Orinoquía (Meta, Casanare, Arauca, Vichada; 309 obs., 8 clases):** F1 macro `0,721` · exactitud `77,0 %`.
  * **MIND.Funga v2 (1.547 obs., 8 clases):** F1 macro `0,763` · exactitud `80,3 %`.
  * Confusión dominante en cambio de dominio: *Auricularia* predicha como *Trametes* (106 obs.) o *Pleurotus* (76 obs.).
* **Multimodalidad con rama visual congelada (S9–S11):**
  * Variantes `A` (imagen `0,971674`), `B` (+GPS `0,971674`), `C` (+GPS+clima `0,971950`) y `D` (+sustrato `0,971880`) obtuvieron intervalos de diferencia que incluyen cero; se mantuvo **A (solo imagen)** como configuración operativa mientras se investiga una fusión no lineal conjunta.

---

## Inicio rápido para el próximo equipo (Día 1)

> **Advertencia sobre OneDrive:** si clonas el repositorio dentro de una carpeta sincronizada con OneDrive, `data/raw/` y `runs/` generarán conflictos de sincronización y alto tráfico. Clona el proyecto **fuera de OneDrive** (por ejemplo, `D:\Dev\edge-ai-virtus`) o excluye esas carpetas.

### 1. Clonar con Git LFS (obligatorio para checkpoints y APK)

Los archivos `runs/**/*.pt` y `mobile/**/*.apk` están almacenados en **Git LFS**. Sin `git lfs pull`, solo descargarás punteros de texto de unos pocos bytes:

```powershell
git clone https://github.com/cesarspc/edge-ai-virtus.git
cd edge-ai-virtus
git lfs install
git lfs pull
```

### 2. Instalar entornos (Python 3.12 en Windows 11, con `curl` en `PATH`)

```powershell
# Entorno base (adquisición y auditoría de datos)
pip install -r requirements.txt

# Entorno de entrenamiento (instala primero PyTorch según tu GPU/CPU en pytorch.org)
# Ejemplo GPU NVIDIA CUDA 12.4:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-train.txt

# Opcional: regenerar figuras y PDFs (requiere además MiKTeX / TeX Live para .tex)
pip install -r requirements-report.txt
```

### 3. Reconstruir tablas y descargar imágenes localmente (`v002`)

Los datos originales (`data/raw/`) y tablas procesadas (`data/processed/`) se excluyen de Git por tamaño y licencias heterogéneas, y se regeneran de forma determinista verificando sus SHA-256:

```powershell
# 1. Metadatos y auditoría (~0,7 GB)
python scripts/data/acquire_datasets.py
python scripts/data/audit_datasets.py

# 2. Construir tablas v002 y descargar imágenes FungiTastic (~1,1 GB, reanudable)
powershell -ExecutionPolicy Bypass -File scripts/run_baseline.ps1 -DatasetOnly
python scripts/data/build_dataset.py --config configs/dataset_v002.yaml --check

# 3. Verificar entorno de entrenamiento (debe terminar en "LISTO")
python scripts/train/check_env.py --config configs/train/s5_mobilenet_v3_large_v002_c.yaml
```

*(Para la validación externa, ver [`docs/prueba_externa.md`](docs/prueba_externa.md); para el paquete climático CHELSA y el anexo `s8_s9_context_v002`, ver [`docs/s9_clima_auditoria.md`](docs/s9_clima_auditoria.md) y [`docs/s8_multimodalidad.md`](docs/s8_multimodalidad.md)).*

### 4. Reproducir análisis sin reentrenar o continuar experimentos

```powershell
# Ejecutar pruebas unitarias del repositorio
python -m pytest tests -q

# Regenerar reporte S11 (requiere datos locales de v002 y ext_full_001)
python scripts/train/evaluate_s11.py
python scripts/reports/build_s11_report.py

# Empaquetar un checkpoint entrenado (.pt) en ONNX y APK Android
# -> Ver guía completa paso a paso en mobile/README.md
```

---

## Hoja de ruta priorizada para el siguiente semestre

Tomada de la Sección 10 de [`reports/InformeFinal_VIRTUS.pdf`](reports/InformeFinal_VIRTUS.pdf):

1. **Ampliar cobertura taxonómica (prioridad alta):** escalar de los 10 géneros actuales hacia los géneros de macromicetos relevantes en Colombia, incorporando estrategias para cola larga y salidas jerárquicas cuando falte confianza a nivel de género.
2. **Cerrar la brecha de dominio en Colombia y la Orinoquía:** curar e incorporar fotografías locales respetando licencias por imagen, auditar etiquetas comunitarias y revisar las confusiones dominantes (*Auricularia* ↔ *Trametes* / *Pleurotus*) y los 40 casos con error persistente entre semillas.
3. **Replantear la fusión multimodal y completar Modelo D:** auditar por qué el sustrato tuvo baja precisión en 1.811 obs. de `train` frente a 1 en `val`, verificar qué campos captura realmente una persona en campo ([`docs/android_metadatos.md`](docs/android_metadatos.md)), y probar fusiones no lineales en dos etapas con múltiples semillas (`scripts/train/run_s8_s9.py`).
4. **Calibración, abstención e interpretabilidad:** reducir el ECE actual (`~0,142`), calibrar temperaturas/probabilidades, validar un umbral de abstención frente a géneros fuera de catálogo y extender Grad-CAM a errores de validación.
5. **Evaluación final en `ClosedSet-Test` y consolidación móvil:** congelar protocolo antes de ejecutar `scripts/train/evaluate_s5_final.py` sobre `ClosedSet-Test` de `v002`, y medir en teléfonos Android físicos la latencia extremo a extremo (mediana/P90), memoria RAM, tamaño del APK y sincronización climática.

---

## Reglas metodológicas que deben conservarse

1. **Evaluar por observación, no por fotografía:** todas las fotos de un mismo hallazgo van a la misma partición; al predecir se promedian probabilidades (`mean_prob`) por observación.
2. **Métrica principal = `macro_f1` por observación:** evita que géneros dominantes (*Amanita*, *Trametes*) oculten fallos en géneros de menor soporte (*Morchella*, *Hericium*, *Geastrum*).
3. **Protección de `ClosedSet-Test`:** usar únicamente `val` para comparar y seleccionar hiperparámetros/checkpoints; `test` de MobileNet sigue reservado para evaluación final única (`evaluate_s5_final.py`).
4. **Datos crudos siempre en local:** `data/raw/` y `data/processed/` nunca se suben a Git debido a licencias mixtas (CC-BY-NC, CC-BY-SA, etc.).
5. **Trazabilidad de cifras y limpieza:** toda transformación vive en `scripts/data/build_dataset.py` (registrada en `cleaning_log.csv`) y las cifras se clasifican como `SOURCE_REPORTED`, `LOCAL_VERIFIED`, `DERIVED` o `NOT_VERIFIED`.

---

## Estructura del repositorio

```text
edge-ai-virtus/
├── README.md                     # Guía principal en español (este archivo)
├── README.en.md                  # English overview & onboarding guide
├── requirements*.txt             # Dependencias base, entrenamiento y reportes
├── configs/                      # Definiciones de datasets (v001, v002) y entrenamientos YAML
├── data/
│   ├── manifests/                # Inventario de fuentes, SHA-256 de crudos y consultas API
│   ├── schemas/                  # Esquema de procedencia de metadatos
│   ├── taxonomy/v002/            # Mapeo género → familia → orden → clase → filo
│   ├── versions/                 # Versiones inmutables (v001, v002, ext_co_001, ext_full_001)
│   ├── raw/                      # Datos e imágenes originales (SOLO local, ignorado por Git)
│   └── processed/                # Tablas procesadas deterministas (SOLO local, ignorado por Git)
├── docs/                         # Protocolos y contratos técnicos (ver docs/README.md)
├── mobile/                       # PoC Android (app-debug.apk, model_metadata.json, guía ONNX→APK)
├── notebooks/                    # Notebook reproducible de auditoría inicial
├── output/pdf/                   # Copias PDF compiladas de S9–S10 y S11
├── reports/                      # Informe Final 2026-III, scope.pdf, semanales y tablas (ver reports/README.md)
├── runs/                         # Checkpoints (.pt en Git LFS), historiales y métricas
├── scripts/
│   ├── data/                     # Adquisición metadata-first, auditoría, curaduría y descarga
│   ├── train/                    # Entrenamiento, pipeline modular (pipeline/), evaluación y estabilidad
│   └── reports/                  # Generadores de tablas, figuras y reportes LaTeX
└── tests/                        # Pruebas unitarias y de regresión del pipeline
```
