**Español** | [English](README.en.md)

# Virtus para Android (`android-poc`)

Prototipo funcional en **Kotlin** que ejecuta inferencia visual **100 % local y sin conexión** sobre dispositivos Android mediante **ONNX Runtime Mobile** (`onnxruntime-android:1.23.2`). La aplicación captura fotografías desde la cámara del sistema o las importa desde la galería, valida la integridad del modelo mediante SHA-256, realiza el preprocesamiento de tensores en memoria y muestra el género sugerido con alternativas y latencia local.

<p align="center">
  <img src="docs/poc_android_morchella.jpg" alt="Captura de pantalla de Virtus en Android clasificando Morchella localmente en 130 ms" width="280" />
</p>

## Arquitectura e implementación

* **Exportación y paridad ([`scripts/mobile/export_android_model.py`](../scripts/mobile/export_android_model.py)):** exporta el checkpoint visual seleccionado (`mobilenet_v3_large` S5-C) desde PyTorch a ONNX FP32 (`opset 17`, entrada `image` `[1, 3, 224, 224]`, salida `logits` `[1, 10]`), valida el grafo con `onnx.checker`, comprueba paridad numérica contra `onnxruntime` CPU (`atol = 1e-4`; diferencia máxima observada `~6,5e-6`) y genera [`app/src/main/assets/model_metadata.json`](app/src/main/assets/model_metadata.json).
* **Preprocesamiento exacto ([`PhotoInput.kt`](app/src/main/java/co/virtus/poc/PhotoInput.kt)):** decodifica la imagen con `ImageDecoder` en espacio sRGB respetando la orientación EXIF (limitando el lado mayor a `2048` px), escala proporcionalmente el lado menor a `224` px, aplica recorte central `224 × 224` y normaliza en formato `NCHW` (`RGB`, divisor `255.0`, media y desviación de ImageNet).
* **Motor de inferencia ([`VirtusClassifier.kt`](app/src/main/java/co/virtus/poc/VirtusClassifier.kt)):** al inicializar la sesión verifica el `sha256` y las dimensiones de `virtus_classifier.onnx` frente a `model_metadata.json`, ejecuta la sesión CPU en 2 hilos (`OrtSession`) y aplica `softmax` estable sobre los *logits*.
* **Interfaz y captura ([`MainActivity.kt`](app/src/main/java/co/virtus/poc/MainActivity.kt)):** captura mediante `FileProvider` en caché privada, selección de galería (`GetContent`), inferencia en hilo dedicado y preservación de estado ante rotación. No solicita permisos de red, ubicación ni almacenamiento general.
* **Alcance biológico:** compara los **10 géneros** de FungiTastic `v002` por fotografía individual y mantiene visible el aviso de uso orientativo (ver [`VALIDACION_BIOLOGICA.md`](VALIDACION_BIOLOGICA.md) y [`../docs/android_metadatos.md`](../docs/android_metadatos.md)).

---

## Probar el APK precompilado

El repositorio incluye un compilado de depuración listo para instalar en [`apk/app-debug.apk`](apk/app-debug.apk) (~62,4 MB, versionado con **Git LFS**, con librerías nativas para `arm64-v8a` y `x86_64`).

1. Descarga el binario completo con Git LFS (`git lfs pull`).
2. Instálalo en un dispositivo Android 9+ (`minSdk 28`, ARM64) o en un emulador `x86_64` / `arm64-v8a`:
   ```powershell
   adb install -r android-poc/apk/app-debug.apk
   ```
3. Abre **Virtus**, pulsa **Tomar foto** o **Elegir foto** y luego **Analizar foto**. Verifica también el funcionamiento en modo avión.

---

## Compilar desde fuente y empaquetar otro modelo

**Requisitos de compilación:** JDK 17, Android SDK Platform 35 (`compileSdk 35`, `targetSdk 35`) y Build Tools `34.0.0`. Abre `android-poc/` en Android Studio o configura `JAVA_HOME` y `ANDROID_HOME` para ejecutar Gradle desde PowerShell.

El archivo `virtus_classifier.onnx` no se versiona en Git (`*.onnx` en `.gitignore`); el paso `:app:preBuild` de [`app/build.gradle.kts`](app/build.gradle.kts) exige generarlo antes de compilar:

```powershell
# 1. Traer los pesos del checkpoint desde Git LFS (desde la raíz del repositorio)
git lfs pull --include="runs/20261024T031650621510Z_s5_mobilenet_v3_large_v002_c/best.pt"

# 2. Instalar dependencias de exportación ONNX
pip install -r requirements-train.txt onnx==1.19.1 onnxruntime==1.23.2

# 3. Exportar virtus_classifier.onnx y model_metadata.json a android-poc/app/src/main/assets/
python scripts/mobile/export_android_model.py

# 4. Compilar el APK
Set-Location android-poc
.\gradlew.bat :app:assembleDebug
```

El APK compilado queda en `android-poc/app/build/outputs/apk/debug/app-debug.apk` (puedes instalarlo con `adb install -r app/build/outputs/apk/debug/app-debug.apk`, o generar un paquete firmado de producción con `.\gradlew.bat :app:assembleRelease`).

> **Cómo adaptar un modelo nuevo:** si entrenas otro checkpoint con el pipeline modular (`scripts/train/train_ma.py`) o amplías el catálogo de géneros, actualiza la selección o ajusta el script `scripts/mobile/export_android_model.py` (y la validación de `classes.size` en `VirtusClassifier.kt` si cambia el número de géneros) para regenerar el `.onnx` junto con su `model_metadata.json` y recompilar el APK con paridad verificada.

---

## Verificación y pruebas instrumentadas

Las pruebas en [`MobileInferenceTest.kt`](app/src/androidTest/java/co/virtus/poc/MobileInferenceTest.kt) comprueban en dispositivo o emulador:
1. Paridad exacta (`1e-4`) entre las 10 puntuaciones en Android y los `reference_logits` exportados desde PyTorch (`synthetic_square`), así como el orden `top-3`.
2. Decodificación respetando rotación EXIF (`ImageDecoder`) y rechazo explícito de archivos corruptos.

```powershell
# Con un dispositivo o emulador conectado:
.\gradlew.bat :app:connectedDebugAndroidTest

# En escritorio, incluir hasta 10 fotos locales de validación en la comprobación de paridad ONNX:
python scripts/mobile/export_android_model.py --local-val-samples 10
```

### Resultados verificados en la PoC

* Compilación, verificación de firma y comprobación estática (`lint` / build checks) completadas sin errores.
* Flujo completo de captura simulada, vista previa, cancelación/reemplazo de toma y clasificación offline comprobado en emulador Android 15 (API 35, `x86_64`) en modo avión (`130 ms` en la consulta individual de la captura).
* Al importar una fotografía local de validación, el clasificador sugirió `Auricularia` en concordancia con el modelo visual de referencia.
* Las dos pruebas instrumentadas pasaron; en escritorio, PyTorch y ONNX Runtime coincidieron en el `top-3` de las 13 entradas evaluadas (3 sintéticas + 10 fotos reales de validación), con diferencia máxima absoluta de logits de `~0,0000065`.

> La latencia mostrada en pantalla excluye apertura de cámara, decodificación inicial y carga única de la sesión `OrtSession`. La medición de percentiles extremo a extremo (`P50`/`P90`) y consumo de RAM en teléfonos físicos forma parte del trabajo experimental abierto.
