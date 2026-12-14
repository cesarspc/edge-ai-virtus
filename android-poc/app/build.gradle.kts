plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "co.virtus.poc"
    compileSdk = 35

    defaultConfig {
        applicationId = "co.virtus.poc"
        minSdk = 28
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions.jvmTarget = "17"
    androidResources.noCompress += "onnx"
}

dependencies {
    implementation("androidx.activity:activity-ktx:1.10.1")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
}

val modelAssets = layout.projectDirectory.dir("src/main/assets")
tasks.named("preBuild") {
    doFirst {
        check(modelAssets.file("virtus_classifier.onnx").asFile.isFile &&
              modelAssets.file("model_metadata.json").asFile.isFile) {
            "Faltan los artefactos del modelo. Sigue la sección de exportación en android-poc/README.md."
        }
    }
}
