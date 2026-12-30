plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("com.chaquo.python")
}

val generatedPythonDir = layout.buildDirectory.dir("generated/holodreams_python")

val syncCorePython by tasks.registering(Sync::class) {
    from(rootProject.projectDir.resolve("../holodreams_auto")) {
        exclude(
            "**/__pycache__/**",
            "**/*.pyc",
            "**/*.pyo",
            "device/pc_win32.py",
            "device/mumu_ipc.py",
            "gui.py",
            "gui_web.py",
            "corner_popup.py",
            "ui_assets/**",
            "portal_minigames/**",
        )
    }
    from(rootProject.projectDir.resolve("../resource/image/play_pause.png")) {
        into("assets")
    }
    into(generatedPythonDir.map { it.dir("holodreams_auto") })
}

val stableKeystoreFile = System.getenv("HOLOAA_KEYSTORE_FILE")
    ?.takeIf { it.isNotBlank() }
    ?.let { file(it) }
    ?.takeIf { it.isFile }
val stableKeystorePass = System.getenv("HOLOAA_KEYSTORE_PASSWORD")?.takeIf { it.isNotBlank() }
val stableKeyAlias = System.getenv("HOLOAA_KEY_ALIAS")?.takeIf { it.isNotBlank() }
val stableKeyPass = System.getenv("HOLOAA_KEY_PASSWORD")?.takeIf { it.isNotBlank() }
val hasStableSigning = stableKeystoreFile != null &&
    stableKeystorePass != null &&
    stableKeyAlias != null &&
    stableKeyPass != null
val envVersionCode = System.getenv("HOLOAA_VERSION_CODE")?.toIntOrNull()?.coerceAtLeast(1) ?: 1

android {
    namespace = "dev.holoaa.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "dev.holoaa.app"
        minSdk = 30
        targetSdk = 34
        versionCode = envVersionCode
        versionName = "0.1.0-m1"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    signingConfigs {
        if (hasStableSigning) {
            create("stable") {
                storeFile = stableKeystoreFile
                storePassword = stableKeystorePass
                keyAlias = stableKeyAlias
                keyPassword = stableKeyPass
                storeType = "PKCS12"
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            if (hasStableSigning) {
                signingConfig = signingConfigs.getByName("stable")
            }
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
        debug {
            isMinifyEnabled = false
            if (hasStableSigning) {
                signingConfig = signingConfigs.getByName("stable")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        aidl = true
        viewBinding = true
    }

    packaging {
        resources {
            excludes += setOf(
                "META-INF/LICENSE*",
                "META-INF/NOTICE*",
                "META-INF/AL2.0",
                "META-INF/LGPL2.1",
            )
        }
    }
}

chaquopy {
    defaultConfig {
        version = "3.10"
        val customBuildPython = providers.gradleProperty("chaquopy.buildPython").orNull
        if (!customBuildPython.isNullOrBlank()) {
            buildPython(customBuildPython)
        }
        pip {
            install("numpy")
            install("opencv-python-headless")
            install("PyYAML")
            install("requests")
        }
    }
    sourceSets {
        getByName("main") {
            srcDir(generatedPythonDir)
        }
    }
}

tasks.matching {
    it.name != "syncCorePython" &&
        (it.name == "preBuild" || it.name.contains("Python", ignoreCase = true))
}.configureEach {
    dependsOn(syncCorePython)
}

dependencies {
    implementation("dev.rikka.shizuku:api:13.1.5")
    implementation("dev.rikka.shizuku:provider:13.1.5")
    implementation("org.lsposed.hiddenapibypass:hiddenapibypass:4.3")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
}
