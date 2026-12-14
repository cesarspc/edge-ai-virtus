**Español** | [English](README.en.md)

# Despliegue Móvil y Prueba de Concepto (PoC) Android

Esta carpeta reúne los artefactos entregables de la Prueba de Concepto (PoC) en Android y la guía práctica para **exportar un checkpoint entrenado de este repositorio y empaquetarlo en una aplicación instalable (`.apk`)**.

> **Nota importante sobre el código fuente Android:** el proyecto de Android Studio (Kotlin / Jetpack Compose) de la PoC se desarrolló fuera de este repositorio de investigación; aquí se conserva el instalable compilado ([`poc/app-debug.apk`](poc/app-debug.apk)), el contrato exacto de metadatos extraído del APK ([`poc/model_metadata.json`](poc/model_metadata.json)) y esta guía paso a paso para reproducir el empaquetado con modelos nuevos del siguiente semestre.

---

## 1. Qué incluye la PoC actual

<p align="center">
  <img src="poc/poc_android_morchella.jpg" alt="Captura de pantalla de la PoC en Android clasificando Morchella localmente en 130 ms" width="280" />
</p>

| Elemento | Detalle verificado en [`poc/app-debug.apk`](poc/app-debug.apk) |
|---|---|
| **Archivo instalable** | [`poc/app-debug.apk`](poc/app-debug.apk) (~62,4 MB, versionado con **Git LFS**) |
| **Identificador / AGP** | `co.virtus.poc` (`MainActivity`, `VirtusClassifier`), Android Gradle Plugin `8.7.3` |
| **Modelo empaquetado** | `assets/virtus_classifier.onnx` (~16,1 MB, ONNX opset 17) |
| **Checkpoint de origen** | `runs/20261024T031650621510Z_s5_mobilenet_v3_large_v002_c/best.pt` (MobileNetV3-Large S5-C, `v002`) |
| **Contrato del modelo** | [`poc/model_metadata.json`](poc/model_metadata.json) (`assets/model_metadata.json` dentro del APK) |
| **Runtime de inferencia** | **ONNX Runtime Mobile** (`libonnxruntime.so` + `libonnxruntime4j_jni.so` para `arm64-v8a` y `x86_64`) |
| **Modo de operación** | 100 % **local / sin conexión** (probado en emulador en modo avión; captura de ejemplo: *Morchella* al 96 %, `130 ms` de inferencia local) |
| **Funcionalidades de interfaz** | Tomar foto con cámara (`FileProvider`) o elegir de galería → inferencia local → género sugerido + top alternativas + advertencia de no usar para comestibilidad |

> **Cómo instalar la PoC:** habilita *Orígenes desconocidos* en un teléfono Android (`arm64-v8a`) o arrastra el APK a un emulador (`x86_64` / `arm64-v8a`), o usa:
> ```powershell
> adb install -r mobile/poc/app-debug.apk
> ```

### Limitaciones conocidas de la PoC actual (tareas para el próximo semestre)

1. **Solo clasificación visual (10 géneros cerrados):** cualquier hongo fuera de los 10 géneros recibe igualmente una de las 10 etiquetas.
2. **Calibración y abstención:** el modelo visual actual tiene un ECE aproximado de `0,142` (`InformeFinal_VIRTUS.pdf`, §7.2 y §8); falta recalibrar probabilidades y definir un umbral de abstención antes de uso abierto en campo.
3. **Latencia en teléfonos físicos:** los `130 ms` mostrados en la captura corresponden a una consulta individual en emulador y excluyen apertura de cámara, decodificación y carga inicial de sesión. Queda pendiente medir percentiles reales (`P50`/`P90`), RAM pico y tamaño en dispositivos físicos de referencia.
4. **Multimodalidad:** el contrato para incorporar GPS, fecha, clima y sustrato en Android está especificado en [`docs/android_metadatos.md`](../docs/android_metadatos.md).

---

## 2. Cómo convertir un modelo entrenado (`.pt`) en un APK instalable

Este flujo toma cualquier checkpoint entrenado con `scripts/train/train_ma.py` (o extensiones modulares en `scripts/train/pipeline/`) y lo prepara para Android siguiendo exactamente el patrón validado en la PoC.

### Requisitos previos en Python

Además de `requirements-train.txt`, instala las herramientas de exportación y verificación ONNX:

```powershell
pip install onnx onnxscript onnxruntime
```

> Asegúrate de haber ejecutado `git lfs pull` para que los archivos `runs/**/*.pt` sean pesos reales de PyTorch y no punteros de texto LFS.

---

### Paso 1. Verificar el checkpoint de partida

Los checkpoints guardados por `scripts/train/pipeline/training.py` contienen un diccionario con las claves:
`model`, `epoch`, `val_obs_macro_f1`, `classes`, `config`, `dataset_fingerprint`.

Comprueba en consola que el checkpoint carga y verifica sus clases y configuración de entrada:

```powershell
python -c "import torch; ck=torch.load('runs/20261024T031650621510Z_s5_mobilenet_v3_large_v002_c/best.pt', map_location='cpu', weights_only=True); print('Clases:', ck['classes']); print('Input:', ck['config']['input']); print('Huella:', ck['dataset_fingerprint'])"
```

---

### Paso 2. Exportar el modelo PyTorch a ONNX (opset 17)

La arquitectura se reconstruye exactamente con `build_model(cfg, pretrained=False)` de [`scripts/train/pipeline/models.py`](../scripts/train/pipeline/models.py). Los nombres de entrada (`image`) y salida (`logits`) deben coincidir con lo que espera la app Android:

```python
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, "scripts/train")
from pipeline.models import build_model  # noqa: E402

CKPT_PATH = Path("runs/20261024T031650621510Z_s5_mobilenet_v3_large_v002_c/best.pt")
OUT_DIR = Path("mobile/export_build")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ONNX_PATH = OUT_DIR / "virtus_classifier.onnx"

ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
cfg = ckpt["config"]
classes = ckpt["classes"]
inp = cfg["input"]  # size=224, eval_resize=224, mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]

model = build_model(cfg, pretrained=False)
model.load_state_dict(ckpt["model"], strict=True)
model.eval()

dummy = torch.randn(1, 3, inp["size"], inp["size"], dtype=torch.float32)

torch.onnx.export(
    model,
    dummy,
    str(ONNX_PATH),
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["image"],
    output_names=["logits"],
    dynamo=False,  # exportador TorchScript estable para opset 17 móvil
)
```

> **Si amplías el catálogo a $N$ géneros nuevos:** `classes` tendrá los $N$ géneros ordenados alfabéticamente según `data/versions/<version>/classes.csv`, y la forma de salida pasará automáticamente a `[1, N]`.

---

### Paso 3. Verificar paridad numérica PyTorch vs. ONNX Runtime (obligatorio)

Antes de llevar el modelo al teléfono, comprueba que las salidas (`logits`) de `virtus_classifier.onnx` en CPU coincidan con PyTorch dentro de una tolerancia estricta (en la PoC se exigió `abs_tolerance = 1e-4` y se midieron diferencias máximas del orden de `1e-6` — ver `desktop_parity` en [`poc/model_metadata.json`](poc/model_metadata.json)):

```python
sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
rng = np.random.default_rng(42)
test_input = rng.standard_normal((1, 3, inp["size"], inp["size"]), dtype=np.float32)

with torch.no_grad():
    pt_logits = model(torch.from_numpy(test_input)).numpy()
ort_logits = sess.run(["logits"], {"image": test_input})[0]

max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
assert max_diff < 1e-4, f"Paridad fallida: max_abs_diff={max_diff}"
print(f"OK paridad PyTorch vs ONNX Runtime: max_abs_diff = {max_diff:.3e}")
```

Conviene guardar además casos de prueba con imágenes reales de validación (como hace `desktop_parity` en `model_metadata.json`) para verificar también el preprocesamiento de píxeles en Kotlin.

---

### Paso 4. Generar `model_metadata.json` junto al `.onnx`

No incrustes a mano listas de clases ni medias/desviaciones en el código Android: empaqueta siempre `model_metadata.json` junto a `virtus_classifier.onnx` dentro de `assets/`. La app lee este contrato al arrancar para:

* Verificar que el orden de las clases coincida con `logits[0..N-1]`.
* Aplicar exactamente el preprocesamiento de [`scripts/train/pipeline/transforms.py`](../scripts/train/pipeline/transforms.py):
  * `color_order`: `"RGB"`, `layout`: `"NCHW"`, `dtype`: `"float32"`
  * `resize_shorter`: `224` (`transforms.Resize(224)` con interpolación `"bilinear"`)
  * `crop_size`: `224` (`transforms.CenterCrop(224)`)
  * `pixel_divisor`: `255.0`
  * `mean`: `[0.485, 0.456, 0.406]`, `std`: `[0.229, 0.224, 0.225]`
* Conservar trazabilidad (`sha256` del `.onnx`, `checkpoint`, `checkpoint_sha256`, `dataset_fingerprint`).

Consulta [`poc/model_metadata.json`](poc/model_metadata.json) como plantilla exacta del esquema (`schema_version: 1`).

---

### Paso 5. Integrar en el proyecto Android (Kotlin + ONNX Runtime Mobile)

En un proyecto Android (Android Studio, Kotlin + Jetpack Compose):

1. **Dependencia en `app/build.gradle.kts`:**
   ```kotlin
   dependencies {
       implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2") // o versión compatible vigente
   }
   ```
   *(En `app-debug.apk`, el `desktop_parity` registra ONNX Runtime `1.23.2` y empaqueta `libonnxruntime.so` + `libonnxruntime4j_jni.so` para `arm64-v8a` y `x86_64`).*

2. **Copiar los activos del modelo a `app/src/main/assets/`:**
   * `app/src/main/assets/virtus_classifier.onnx`
   * `app/src/main/assets/model_metadata.json`

3. **Preprocesamiento exacto en Kotlin (paridad con Python):**
   Al decodificar una foto de cámara o galería en un `Bitmap`:
   * Aplicar rotación EXIF si corresponde para que la orientación coincida con Pillow (`Image.open`).
   * Redimensionar manteniendo la relación de aspecto de forma que **el lado menor mida `resize_shorter` (`224` px)** con filtro bilineal (`Bitmap.createScaledBitmap(..., filter = true)`).
   * Hacer **recorte central** de `224 × 224`.
   * Convertir cada píxel ARGB a tres planos separados **`NCHW` en orden `RGB`**:
     ```kotlin
     // Para cada canal c en {R, G, B}:
     val normalized = ((channelValue / 255.0f) - mean[c]) / std[c]
     ```
   * Cargar el arreglo en un `FloatBuffer` de forma `[1, 3, 224, 224]` y pasarlo como `OnnxTensor.createTensor(env, buffer, longArrayOf(1, 3, 224, 224))` bajo el nombre `"image"`.

4. **Inferencia y posprocesamiento:**
   * Ejecutar `session.run(mapOf("image" to inputTensor))` en un hilo de fondo (`Dispatchers.Default`).
   * Leer el vector de salida `"logits"` (`FloatArray` de tamaño `classes.size`).
   * Calcular **softmax** en Kotlin (el modelo exportado entrega `logits`, igual que `scripts/train/pipeline/evaluation.py`):
     `p_i = exp(logit_i - maxLogit) / sum_j exp(logit_j - maxLogit)`.
   * Ordenar por probabilidad descendente, mostrar el género sugerido, alternativas y (en futuras versiones) aplicar el umbral de abstención calibrado.
   * Mantener siempre visible la advertencia sanitaria: *"Identificación orientativa. No uses el resultado para decidir si un hongo es comestible."*

---

### Paso 6. Compilar, instalar y medir en teléfono físico

Desde la raíz del proyecto Android:

```powershell
# Compilar APK de depuración
.\gradlew assembleDebug

# Instalar por USB / ADB en el dispositivo o emulador
adb install -r app\build\outputs\apk\debug\app-debug.apk
```

Para distribución de campo o entregas firmadas, genera un APK *release* (`.\gradlew assembleRelease` con keystore) y registra las métricas pendientes de la hoja de ruta:
* Modelo exacto del teléfono y versión de Android.
* Tiempo de carga de sesión (`OrtSession`), tiempo de preprocesamiento, tiempo de inferencia y latencia extremo a extremo (mediana y P90 en múltiples ejecuciones).
* Memoria RAM pico, tamaño del APK y pruebas sin conexión (modo avión) según la lista de verificación de [`docs/android_metadatos.md`](../docs/android_metadatos.md).

---

### Cómo adaptar esta guía cuando se incorpore multimodalidad (`M_B`, `M_C`, `M_D`)

Cuando el siguiente semestre resuelva la fusión multimodal (`docs/s8_multimodalidad.md`):
* El archivo `.onnx` podrá recibir **dos entradas**: `"image"` `[1, 3, 224, 224]` y `"metadata"` `[1, F]`, usando la misma lógica de máscaras y codificación de [`scripts/train/pipeline/context.py`](../scripts/train/pipeline/context.py).
* El contrato `model_metadata.json` deberá ampliarse con `climate_mean`, `climate_std`, `coordinate_decimals` y `substrate_categories` (`ContextEncoder.state_dict()`), garantizando que si faltan GPS, clima o sustrato la app envíe las máscaras explícitas y nunca valores inventados.
