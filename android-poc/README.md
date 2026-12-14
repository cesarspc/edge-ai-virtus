# Virtus para Android

Prueba de concepto en Kotlin. La app abre la cámara del teléfono, recibe la foto de tamaño completo en la caché privada, permite revisarla y ejecuta la clasificación local. También puedes seleccionar una foto para repetir una prueba. El resultado muestra un género sugerido, dos alternativas y el tiempo de preparación del tensor e inferencia. Para repetir la captura, pulsa **Tomar foto**.

## Probar en un teléfono

Instala el APK de depuración en un dispositivo Android 9 o superior con CPU ARM64, o usa un emulador x86_64. Abre **Virtus**, pulsa **Tomar foto**, confirma la captura y pulsa **Analizar foto**. Comprueba el flujo también en modo avión. La app no solicita permisos de red, ubicación ni acceso general a los archivos. La captura la realiza la app de cámara del sistema.

La salida compara los diez géneros de FungiTastic v002. La PoC usa el modelo visual MobileNetV3-Large S5-C y evalúa cada foto por separado. Los porcentajes representan puntuaciones relativas del modelo. El [protocolo de validación biológica](VALIDACION_BIOLOGICA.md) describe el encuadre, la interpretación y las pruebas de campo.

## Compilar y reproducir

Requisitos de compilación: JDK 17, Android SDK Platform 35 y Build Tools 34.0.0. Abre esta carpeta en Android Studio o configura `JAVA_HOME` y `ANDROID_HOME` para usar Gradle desde PowerShell.

El modelo ONNX se genera localmente a partir del checkpoint S5-C del repositorio. Tras clonar, trae los pesos de Git LFS antes de exportar. Ejecuta desde la raíz:

```powershell
git lfs pull --include="runs/20261024T031650621510Z_s5_mobilenet_v3_large_v002_c/best.pt"
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt onnx==1.19.1 onnxruntime==1.23.2
.\.venv\Scripts\python.exe scripts\mobile\export_android_model.py
Set-Location android-poc
.\gradlew.bat :app:assembleDebug
```

El APK queda en `app/build/outputs/apk/debug/app-debug.apk`. Con ADB y un teléfono con depuración USB habilitada puedes instalarlo con `adb install -r app/build/outputs/apk/debug/app-debug.apk`.

La app verifica la huella SHA-256 y las dimensiones del modelo al abrir la primera sesión. ONNX Runtime ejecuta MobileNetV3-Large en CPU con dos hilos. El preprocesamiento usa RGB, orientación de la foto, ajuste proporcional, recorte central de 224 píxeles y normalización de ImageNet. El escalado de Android puede producir diferencias frente a Pillow. La prueba sintética de paridad usa una entrada de 224 × 224, y los casos de paridad adicionales en escritorio verifican el grafo con el mismo tensor de entrada en ambos motores.

## Verificación

Con un emulador o dispositivo conectado ejecuta `.\gradlew.bat :app:connectedDebugAndroidTest`. Las pruebas comprueban las diez puntuaciones y el orden de las primeras tres clases con una entrada de referencia, así como decodificación con orientación EXIF y rechazo de archivos inválidos. El exportador puede repetir su comparación con PyTorch sobre diez fotos locales de validación mediante `--local-val-samples 10`.

Resultados de la PoC:

- Se compiló y verificó la firma del APK. La comprobación estática de Android terminó sin errores.
- En un emulador Android 15 (API 35, x86_64), se completaron la captura con cámara simulada, la vista previa y la clasificación en modo avión. Al cancelar otra toma se mantuvo el resultado anterior. Al confirmar una nueva toma se limpió ese resultado antes del análisis.
- Al importar una foto local de validación, Virtus sugirió `Auricularia`, igual que el modelo visual de referencia. Este caso comprueba el flujo de importación y es un ejemplo individual.
- Pasaron las dos pruebas instrumentadas. En escritorio, PyTorch y ONNX Runtime coincidieron en el top 3 de las 13 entradas evaluadas. La máxima diferencia absoluta de logits fue de aproximadamente 0,0000065 con el mismo tensor.

La latencia mostrada excluye apertura de cámara, decodificación y carga inicial de la sesión. Para estimar rendimiento en campo, mide esos tiempos y la calidad por foto en un teléfono físico con la metodología del protocolo.
