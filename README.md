**Español** | [English](README.en.md)

# edge-ai-virtus

**Clasificación multimodal y despliegue en el borde (*Edge AI*) de macromicetos en Android.**

`edge-ai-virtus` es una plataforma reproducible de visión por computador, aprendizaje multimodal y despliegue móvil desarrollada en el marco del **Grupo de Investigación VIRTUS**. El repositorio abarca el ciclo completo desde la auditoría y curaduría determinista de datos de biodiversidad fúngica hasta el entrenamiento en PyTorch, pruebas de cambio de dominio en Colombia y la inferencia **100 % offline en Android** con **ONNX Runtime Mobile** ([`android-poc/`](android-poc/)).

> **Documentación clave:**
> * **Informe técnico consolidado:** [`reports/InformeFinal_VIRTUS.pdf`](reports/InformeFinal_VIRTUS.pdf) · **Alcance:** [`reports/scope.pdf`](reports/scope.pdf)
> * **Prototipo Android e instalable APK:** [`android-poc/README.md`](android-poc/README.md) · [`android-poc/apk/app-debug.apk`](android-poc/apk/app-debug.apk)
> * **Índice de reportes:** [`reports/README.md`](reports/README.md) · **Índice de protocolos técnicos:** [`docs/README.md`](docs/README.md)

---

## Aspectos técnicos destacados

* **Ingeniería de datos reproducible con trazabilidad SHA-256:** auditoría *metadata-first* de 7 fuentes (~0,7 GB), reglas explícitas de limpieza registradas en `cleaning_log.csv`, versiones inmutables (`v001`, `v002`, `ext_co_001`, `ext_full_001`) y partición por observación sin fuga de copias exactas (`test > val > train`).
* **Compresión y eficiencia para dispositivos móviles:** transición de `ResNet-18` (11,18 M parámetros · 44,80 MB · F1 macro obs. `0,955`) a **`MobileNetV3-Large`** (4,21 M parámetros · **17,06 MB** en PyTorch / **16,85 MB** en ONNX FP32 · **F1 macro obs. `0,972`** en `val`, exactitud `97,7 %`), reduciendo un **61,9 %** el tamaño de pesos y un **44,2 %** la mediana de latencia en CPU de escritorio.
* **Evaluación rigurosa de cambio de dominio:** validación sin reajuste sobre **4.895 observaciones externas** (9.649 fotos de iNaturalist Colombia, Mushroom Observer Colombia, subconjunto Orinoquía y MIND.Funga v2) junto con métricas jerárquicas por nivel taxonómico (género → filo), estabilidad entre semillas y mapas **Grad-CAM**.
* **Exploración multimodal y análisis de incertidumbre:** comparación controlada de variantes con geolocalización, normales climáticas **CHELSA (`Bio1`–`Bio19`)** y sustrato (`A`–`F`), pruebas de sensibilidad ante metadatos ausentes/permutados y diagnóstico de calibración (`ECE ≈ 0,142`).
* **Despliegue Android nativo con verificación de paridad:** [`scripts/mobile/export_android_model.py`](scripts/mobile/export_android_model.py) exporta a ONNX opset 17, valida paridad numérica contra PyTorch (`atol = 1e-4`; diferencia máxima observada `~6,5e-6`) y genera `model_metadata.json`; la app en Kotlin ([`android-poc/`](android-poc/)) verifica la huella SHA-256 en tiempo de ejecución y clasifica localmente sin conexión.

---

## Resultados y Prototipo Android

<table>
  <tr>
    <td width="64%" valign="top">
      <p align="center">
        <img src="reports/figures/s5_s6_size_speed.png" alt="Comparación de parámetros, tamaño serializado y latencia en CPU entre ResNet-18 y MobileNetV3-Large" width="100%" />
      </p>
      <p align="center">
        <img src="reports/s5/comparison/validation_curves.png" alt="Curvas de validación F1 macro por observación para ResNet-18 y MobileNetV3-Large (ensayos A-D)" width="100%" />
      </p>
    </td>
    <td width="36%" align="center" valign="top">
      <img src="android-poc/docs/poc_android_morchella.jpg" alt="Aplicación Virtus en Android clasificando Morchella localmente en 130 ms" width="240" />
      <br />
      <sub><strong>Virtus Android PoC (<code>co.virtus.poc</code>)</strong>: inferencia local sin conexión mediante ONNX Runtime Mobile (<code>130 ms</code> en emulador para la consulta mostrada; 10 géneros; advertencia de comestibilidad). Código en <a href="android-poc/"><code>android-poc/</code></a> y APK en <a href="android-poc/apk/app-debug.apk"><code>app-debug.apk</code></a>.</sub>
    </td>
  </tr>
</table>

### Resumen de métricas

| Evaluación | Cohorte | Unidad / Alcance | F1 macro | Exactitud | Referencia |
|---|---|---|---:|---:|---|
| **ResNet-18** (referencia) | FungiTastic `v002` `val` / `test` | Observación (`mean_prob`, 10 géneros) | `0,955` / `0,946` | `95,9 %` / `95,8 %` | [`reports/baseline_v002/README.md`](reports/baseline_v002/README.md) |
| **MobileNetV3-Large S5-C** | FungiTastic `v002` `val` (3.452 obs.) | Observación (`test` reservado) | **`0,972`** `[0,964; 0,979]` | **`97,7 %`** | [`docs/s5_mobilenet_v002.md`](docs/s5_mobilenet_v002.md) |
| **Estabilidad 3 semillas** (42–44) | FungiTastic `v002` `val` | Ajuste control desde S5-C | `0,9732 ± 0,0037` | `98,07 %` media | [`docs/control_stability_v002.md`](docs/control_stability_v002.md) |
| **Validación externa completa** | `ext_full_001` (4.895 obs. / 9.649 fotos) | iNaturalist CO + MO CO + MIND.Funga v2 | `0,766` `[0,747; 0,786]` | `85,8 %` | [`docs/prueba_externa.md`](docs/prueba_externa.md) |
| **Colombia** / **Orinoquía** | `ext_co_001` (3.348 / 309 obs.) | 10 géneros CO / 8 presentes en Orinoquía | `0,772` / `0,721` | `88,3 %` / `77,0 %` | [`reports/external/ext_co_001/README.md`](reports/external/ext_co_001/README.md) |
| **Multimodal congelado (S11)** | `v002` `val` (variantes `A`–`F`) | Visual S5-C + regresión logística (10 %) | `0,9717` (`A`) vs. `0,9720` (`C`) | `97,68 %` vs. `97,71 %` | [`reports/week_11/main.pdf`](reports/week_11/main.pdf) |

> **Lectura científica clave:** en FungiTastic (Dinamarca), MobileNetV3-Large alcanza `0,972` de F1 macro; al transferir sin reajuste a observaciones neotropicales (`ext_full_001`), el F1 macro cae a `0,766` (con confusión dominante *Auricularia* → *Trametes* en 106 casos). En las variantes multimodales con rama visual congelada (`A`–`F`), los intervalos de confianza frente a solo imagen incluyen cero, por lo que **`A` (solo imagen)** se mantiene como configuración operativa en la PoC.

---

## Arquitectura del pipeline y estándares metodológicos

1. **Unidad estadística = Observación:** las múltiples fotografías de un mismo hallazgo permanecen siempre en la misma partición; en inferencia se promedian sus probabilidades (`mean_prob`) antes de decidir el género.
2. **Métrica principal = `macro_f1` por observación:** evita que clases mayoritarias (*Amanita*, *Trametes*) oculten degradación en clases de soporte reducido (*Morchella*, *Hericium*, *Geastrum*).
3. **Aislamiento de `ClosedSet-Test`:** toda selección de hiperparámetros y checkpoints usa exclusivamente `val`. La evaluación final en `test` del modelo móvil seleccionado está encapsulada en [`scripts/train/evaluate_s5_final.py`](scripts/train/evaluate_s5_final.py) con bloqueo de ejecución única.
4. **Separación datos locales / código versionado:** `data/raw/` y `data/processed/` permanecen locales por tamaño y licencias mixtas (CC-BY-NC, CC-BY-SA, etc.), reconstruibles de forma determinista contra manifiestos en `data/versions/`.
5. **Trazabilidad de cifras:** las estadísticas declaradas distinguen explícitamente `SOURCE_REPORTED`, `LOCAL_VERIFIED`, `DERIVED` y `NOT_VERIFIED`.

---

## Guía rápida de reproducción

> **Nota para Windows:** si el repositorio se clona dentro de una carpeta sincronizada con OneDrive, `data/raw/` y `runs/` pueden generar bloqueos y tráfico de sincronización; se recomienda trabajar en una ruta local fuera de OneDrive.

### 1. Clonar repositorio y descargar pesos/APK (Git LFS)

Los checkpoints `.pt` en `runs/` y el instalable `.apk` en `android-poc/apk/` se gestionan mediante **Git LFS**:

```powershell
git clone https://github.com/cesarspc/edge-ai-virtus.git
cd edge-ai-virtus
git lfs install
git lfs pull
```

### 2. Instalar dependencias (Python 3.12, `curl` en `PATH`)

```powershell
# Adquisición y auditoría de datos
pip install -r requirements.txt

# Entrenamiento y evaluación (instalar primero PyTorch acorde al hardware desde pytorch.org)
# Ejemplo CUDA 12.4:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-train.txt

# Opcional: generación de figuras y compilación de reportes (requiere MiKTeX / TeX Live)
pip install -r requirements-report.txt
```

### 3. Reconstruir el dataset `v002` y verificar entorno

```powershell
# Descargar metadatos (~0,7 GB) y regenerar auditoría
python scripts/data/acquire_datasets.py
python scripts/data/audit_datasets.py

# Construir tablas v002 y descargar imágenes de FungiTastic (~1,1 GB, reanudable y verificado por SHA-256)
powershell -ExecutionPolicy Bypass -File scripts/run_baseline.ps1 -DatasetOnly
python scripts/data/build_dataset.py --config configs/dataset_v002.yaml --check

# Validar bibliotecas, GPU/CPU e integridad local
python scripts/train/check_env.py --config configs/train/s5_mobilenet_v3_large_v002_c.yaml
```

### 4. Exportar modelo ONNX y compilar la app Android

```powershell
pip install onnx==1.19.1 onnxruntime==1.23.2
python scripts/mobile/export_android_model.py
Set-Location android-poc
.\gradlew.bat :app:assembleDebug
```

Instrucciones detalladas, pruebas instrumentadas (`connectedDebugAndroidTest`), descarga del APK precompilado y protocolo de validación biológica en [`android-poc/README.md`](android-poc/README.md).

### 5. Pruebas unitarias y regeneración de reportes

```powershell
# Pruebas del pipeline de datos, métricas, contexto multimodal y regresión
python -m pytest tests -q

# Regenerar informe S11 (requiere datos locales de v002 y ext_full_001)
python scripts/train/evaluate_s11.py
python scripts/reports/build_s11_report.py
```

---

## Líneas abiertas de investigación y mejora

* **Cobertura taxonómica amplia y cola larga:** escalar de los 10 géneros base hacia géneros colombianos adicionales mediante aprendizaje desbalanceado y predicción jerárquica con respaldo taxonómico.
* **Adaptación de dominio neotropical:** incorporar datos curados de Colombia y la Orinoquía respetando licencias por fotografía y atacar las confusiones principales (*Auricularia* vs. *Trametes* / *Pleurotus*).
* **Fusión multimodal no lineal:** auditar la calidad heterogénea del sustrato entre particiones (1.811 casos de baja precisión en `train` frente a 1 en `val`) y evaluar entrenamiento conjunto en GPU con representaciones no lineales (`scripts/train/run_s8_s9.py`).
* **Calibración y detección fuera de distribución:** reducir el ECE (`~0,142`), calibrar probabilidades y validar un umbral de abstención para ejemplares ajenos al catálogo o tomas degradadas.
* **Cierre de evaluación y perfilado físico:** ejecutar la evaluación única en `ClosedSet-Test` de MobileNet (`evaluate_s5_final.py`) y medir latencia P50/P90, memoria RAM pico y consumo en teléfonos Android físicos.

---

## Estructura del repositorio

```text
edge-ai-virtus/
├── README.md                     # Documentación principal en español (este archivo)
├── README.en.md                  # English README
├── requirements*.txt             # Dependencias de datos, entrenamiento y reportes
├── android-poc/                  # App Android en Kotlin + ONNX Runtime Mobile, tests y APK
│   ├── apk/app-debug.apk         # Instalable precompilado (Git LFS)
│   ├── app/                      # Código Kotlin (MainActivity, PhotoInput, VirtusClassifier) y tests
│   └── docs/                     # Capturas de la PoC
├── configs/                      # Especificaciones YAML de datasets (v001, v002) y experimentos
├── data/
│   ├── manifests/                # Inventario de fuentes, hashes SHA-256 y consultas API
│   ├── schemas/                  # Esquema de procedencia y calidad de metadatos
│   ├── taxonomy/v002/            # Mapeo género → familia → orden → clase → filo
│   ├── versions/                 # Versiones inmutables (v001, v002, ext_co_001, ext_full_001)
│   ├── raw/                      # Datos e imágenes originales (solo local, gitignored)
│   └── processed/                # Tablas procesadas deterministas (solo local, gitignored)
├── docs/                         # Protocolos, auditorías y contrato Android (ver docs/README.md)
├── notebooks/                    # Notebook reproducible de auditoría inicial
├── output/pdf/                   # Copias PDF compiladas de S9–S10 y S11
├── reports/                      # Informe final, scope, reportes semanales, CSVs y figuras (ver reports/README.md)
├── runs/                         # Checkpoints (.pt en Git LFS), historiales y métricas
├── scripts/
│   ├── data/                     # Adquisición metadata-first, auditoría, curaduría y descarga
│   ├── mobile/                   # Exportación PyTorch → ONNX y verificación de paridad
│   ├── reports/                  # Generadores de tablas, figuras y reportes LaTeX
│   └── train/                    # Entrenamiento, pipeline modular (pipeline/), evaluación y estabilidad
└── tests/                        # Pruebas unitarias y de regresión
```
