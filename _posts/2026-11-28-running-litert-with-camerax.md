---
title: "How to Run a LiteRT Model with CameraX on Android"
date: 2026-11-28 19:40:00 +0700
summary: "Build a live image classifier in Kotlin, convert CameraX frames to LiteRT tensors, and measure how quickly predictions reach the screen."
share_image: "/blog/images/share/running-litert-with-camerax.png"
share_image_alt: "Lab Notes card showing a camera preview from the Android emulator and the CameraX-to-LiteRT inference path."
lab_category: android-edge-ai
tags: ["CameraX", "Kotlin", "LiteRT"]
android_series_order: 3
android_series_title: "Run LiteRT with CameraX"
---

A model that runs quickly in the benchmark from [Part 2]({{ '/blog/benchmarking-litert-on-android/' | relative_url }}) can still feel sluggish in a camera app. Every prediction depends on an image arriving, being cropped and rotated, becoming a tensor, and making it back to the UI. A bad crop or a rotated input can also make a fast classifier consistently wrong.

This guide builds a live, on-device image classifier using CameraX and LiteRT's Kotlin `CompiledModel` API. You'll feed a MobileNetV2 classifier real camera frames, show its top label, and measure the camera path alongside inference. The example uses the rear camera and CPU so you can establish a baseline on a physical Android phone.

<figure style="margin-inline: 0">
  <img src="{{ '/blog/images/camerax-litert-pipeline.png' | relative_url }}" alt="The live camera feeds PreviewView directly and sends the latest analysis frame to a background worker. The worker crops, rotates, and normalizes the frame, runs LiteRT, and sends the top label to the UI." width="1200" height="465" style="max-width: 100%; height: auto" loading="lazy">
  <figcaption>Preview and analysis are separate CameraX use cases. A single worker owns preprocessing and inference, and the main thread displays the prediction.</figcaption>
</figure>

## Setup

### Download the Android project

[Download the complete CameraX and LiteRT Android project (ZIP, 13 MB)]({{ '/blog/downloads/camerax-litert-android.zip' | relative_url }}). It includes the tested Kotlin sample, Gradle Wrapper, MobileNetV2 model, and all 1,000 ImageNet labels.

Extract the ZIP and open the `camerax-litert-android` folder in Android Studio. Use JDK 21 and Android SDK Platform 36. From a terminal with `ANDROID_HOME` set, run `./gradlew :app:assembleDebug` (Windows PowerShell: `.\gradlew.bat :app:assembleDebug`). The first build downloads Gradle and the Android dependencies. The model is ready to use from the included assets.

### Configure a project from scratch

Start with a view-based Android app. Use JDK 21, the Gradle 9.5.0 wrapper, Android Gradle Plugin (AGP) 9.3.0, and Android SDK Platform 36. Set `compileSdk = 36`, `targetSdk = 36`, and `minSdk = 24`. Set Java source and target compatibility to `JavaVersion.VERSION_17` in `android.compileOptions`. Keep `android.useAndroidX=true` in `gradle.properties`, `google()` in both plugin and dependency repositories, and `mavenCentral()` in dependency repositories.

LiteRT 2.4.0 ships Kotlin 2.4 metadata. With Kotlin 2.2, the compiler reports an incompatible metadata version for classes such as `CompiledModel`. AGP 9.3 enables built-in Kotlin and defaults to Kotlin 2.2.10. For this setup, pin Kotlin 2.4.21 in the root `build.gradle.kts` and use AGP's built-in Kotlin support in the app module. [Android's built-in Kotlin setup](https://developer.android.com/build/migrate-to-built-in-kotlin)

```kotlin
buildscript {
    repositories {
        google()
        mavenCentral()
    }
    dependencies {
        classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:2.4.21")
    }
}

plugins {
    id("com.android.application") version "9.3.0" apply false
}
```

In the app module, apply `id("com.android.application")` and remove any `org.jetbrains.kotlin.android` plugin declaration or equivalent version-catalog alias. Add these lines to the app module's `dependencies` block. [CameraX release notes](https://developer.android.com/jetpack/androidx/releases/camera) · [LiteRT for Android](https://developers.google.com/edge/litert/android)

```kotlin
implementation("androidx.activity:activity-ktx:1.10.1")
implementation("androidx.camera:camera-camera2:1.5.3")
implementation("androidx.camera:camera-lifecycle:1.5.3")
implementation("androidx.camera:camera-view:1.5.3")
implementation("com.google.ai.edge.litert:litert:2.4.0")
```

Declare camera permission directly under `<manifest>`. Register `LiveClassifierActivity` under `<application>` and move the launcher intent filter from the template activity to it. This example assumes the activity's Kotlin package matches the app's namespace. The activity requests camera permission at runtime.

```xml
<uses-permission android:name="android.permission.CAMERA" />
```

```xml
<activity android:name=".LiveClassifierActivity" android:exported="true">
    <intent-filter>
        <action android:name="android.intent.action.MAIN" />
        <category android:name="android.intent.category.LAUNCHER" />
    </intent-filter>
</activity>
```

Keep the model asset uncompressed so LiteRT can open it through the Android asset manager. Add this to the module's `android` block.

```kotlin
androidResources {
    noCompress += "tflite"
}
```

### Pin down the model's input and output

An image tensor has a contract beyond its dimensions. Use the same crop, channel order, normalization, and label order as the model you exported. This example uses the following MobileNetV2 contract. [Keras MobileNetV2 documentation](https://keras.io/api/applications/mobilenet/mobilenet_models/)

| Property | Value used here |
| --- | --- |
| Input | One float32 tensor of shape `[1, 224, 224, 3]` in NHWC order |
| Pixels | RGB, center-cropped to a square, rotated upright, and resized to 224 × 224 |
| Normalization | `channel / 127.5f - 1f` maps bytes to `[-1, 1]` |
| Output | One float32 tensor of shape `[1, 1000]` with ImageNet softmax scores |
| Labels | One line per output index, in the export's original class order |

To reproduce the assets, install `tensorflow==2.20.0` in a Python 3.11 environment and run this script from the Android project root. The first run downloads the pretrained weights and Keras's class index. The script exports the classifier with normalization outside the model and writes the labels in index order.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf

assets = Path("app/src/main/assets")
assets.mkdir(parents=True, exist_ok=True)
model = tf.keras.applications.MobileNetV2(weights="imagenet")

with TemporaryDirectory() as saved_model:
    model.export(
        saved_model,
        input_signature=[tf.TensorSpec((1, 224, 224, 3), tf.float32, name="image")],
    )
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model)
    (assets / "model.tflite").write_bytes(converter.convert())

# Unique descending scores make decode_predictions return class-index order.
ordered = np.arange(1000, 0, -1, dtype=np.float32)[None, :]
classes = tf.keras.applications.mobilenet_v2.decode_predictions(ordered, top=1000)[0]
(assets / "labels.txt").write_text(
    "\n".join(name.replace("_", " ") for _, name, _ in classes) + "\n",
    encoding="utf-8",
)
```

## Procedure

### Turn an analysis frame into a tensor

CameraX supplies a crop rectangle in buffer coordinates and reports how many degrees to rotate the image clockwise to match the target orientation. Take the largest centered square inside that rectangle. Map its top-left, top-right, and bottom-left corners to the corresponding corners of a 224 × 224 bitmap. A single draw performs the crop, rotation, and bilinear resize. The output bitmap and arrays can be reused across frames.

Place this class and the activity below in the same Kotlin file after your app's package declaration. The example asks CameraX for RGBA output and uses `ImageProxy.toBitmap()` for conversion. The code reads RGB from Android's packed pixel integers and ignores alpha. [CameraX image analysis](https://developer.android.com/media/camera/camerax/analyze) · [ImageProxy API](https://developer.android.com/reference/androidx/camera/core/ImageProxy)

```kotlin
import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.Gravity
import android.view.Surface
import android.widget.FrameLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.Lifecycle
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

private const val SIZE = 224

private class Preprocessor : AutoCloseable {
    private val bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(bitmap)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val transform = Matrix()
    private val source = FloatArray(6)
    private val pixels = IntArray(SIZE * SIZE)
    private val tensor = FloatArray(SIZE * SIZE * 3)
    private val edge = SIZE.toFloat()

    // Source corners are top-left, top-right, bottom-left.
    private val destinations = mapOf(
        0 to floatArrayOf(0f, 0f, edge, 0f, 0f, edge),
        90 to floatArrayOf(edge, 0f, edge, edge, 0f, 0f),
        180 to floatArrayOf(edge, edge, 0f, edge, edge, 0f),
        270 to floatArrayOf(0f, edge, 0f, 0f, edge, edge),
    )

    fun fill(frame: ImageProxy): FloatArray {
        val crop = frame.cropRect
        val side = minOf(crop.width(), crop.height()).toFloat()
        check(side > 0)
        val left = crop.left + (crop.width() - side) / 2f
        val top = crop.top + (crop.height() - side) / 2f
        source[0] = left
        source[1] = top
        source[2] = left + side
        source[3] = top
        source[4] = left
        source[5] = top + side
        val destination = destinations.getValue(frame.imageInfo.rotationDegrees)
        check(transform.setPolyToPoly(source, 0, destination, 0, 3))

        val raw = frame.toBitmap()
        try {
            canvas.drawBitmap(raw, transform, paint)
        } finally {
            raw.recycle()
        }

        bitmap.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        var index = 0
        for (pixel in pixels) {
            tensor[index++] = ((pixel ushr 16) and 255) / 127.5f - 1f
            tensor[index++] = ((pixel ushr 8) and 255) / 127.5f - 1f
            tensor[index++] = (pixel and 255) / 127.5f - 1f
        }
        return tensor
    }

    override fun close() = bitmap.recycle()
}
```

The model sees the central square of the analysis image. A full-screen preview may crop the scene differently. For an in-preview crop guide or detector boxes, bind preview and analysis in a `UseCaseGroup` with the same `ViewPort`. For boxes, undo any model-input scaling, crop, or letterbox padding, then map the analysis coordinates to `PreviewView` coordinates. Check front-camera mirroring separately if you add a lens switch. [CameraX output transforms](https://developer.android.com/media/camera/camerax/transform-output)

### Bind the camera and run inference on one worker

`STRATEGY_KEEP_ONLY_LATEST` lets the analyzer skip old frames while it is busy. The worker owns the model and buffers. It closes each `ImageProxy` in `finally`, then posts a label to the main thread. At most one result waits for the UI at a time. On teardown, the activity clears its analyzer and queues buffer and model cleanup behind the work already submitted.

```kotlin
class LiveClassifierActivity : ComponentActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var resultView: TextView
    private var analysis: ImageAnalysis? = null
    private val worker = Executors.newSingleThreadExecutor()
    private val uiPending = AtomicBoolean(false)

    // Accessed only on the worker.
    private var model: CompiledModel? = null
    private var preprocessor: Preprocessor? = null
    private var inputs = emptyList<TensorBuffer>()
    private var outputs = emptyList<TensorBuffer>()
    private var labels = emptyList<String>()
    private var failed = false

    private val requestCamera = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera() else resultView.text =
            "Camera permission is needed. Enable it in Settings and reopen the app."
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        previewView = PreviewView(this)
        resultView = TextView(this).apply {
            setBackgroundColor(0xCC000000.toInt())
            setTextColor(0xFFFFFFFF.toInt())
            setPadding(24, 24, 24, 24)
            text = "Waiting for camera…"
        }
        setContentView(FrameLayout(this).apply {
            addView(previewView, FrameLayout.LayoutParams(-1, -1))
            addView(resultView, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))
        })
        ViewCompat.setOnApplyWindowInsetsListener(resultView) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.setPadding(24 + bars.left, 24, 24 + bars.right, 24 + bars.bottom)
            insets
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            requestCamera.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            if (isDestroyed) return@addListener
            try {
                val provider = future.get()
                val rotation = previewView.display?.rotation ?: Surface.ROTATION_0
                val preview = Preview.Builder().setTargetRotation(rotation).build()
                preview.setSurfaceProvider(previewView.surfaceProvider)
                val imageAnalysis = ImageAnalysis.Builder()
                    .setTargetRotation(rotation)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                analysis = imageAnalysis
                imageAnalysis.setAnalyzer(worker, ::analyze)
                provider.bindToLifecycle(
                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageAnalysis
                )
            } catch (error: Exception) {
                analysis?.clearAnalyzer()
                Log.e("CameraLiteRT", "Camera binding failed", error)
                resultView.text = "Could not start the rear camera."
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyze(frame: ImageProxy) {
        val received = SystemClock.elapsedRealtimeNanos()
        try {
            if (failed) return
            val engine = model ?: CompiledModel.create(
                assets, "model.tflite", CompiledModel.Options(Accelerator.CPU)
            ).also {
                model = it
                inputs = it.createInputBuffers()
                outputs = it.createOutputBuffers()
                check(inputs.size == 1 && outputs.size == 1)
                labels = assets.open("labels.txt").bufferedReader().use { it.readLines() }
                check(labels.size == 1000 && labels.none { label -> label.isBlank() })
                preprocessor = Preprocessor()
            }

            inputs.single().writeFloat(checkNotNull(preprocessor).fill(frame))
            val runStart = SystemClock.elapsedRealtimeNanos()
            engine.run(inputs, outputs)
            val runEnd = SystemClock.elapsedRealtimeNanos()
            val scores = outputs.single().readFloat()
            check(scores.size == labels.size && scores.all { it.isFinite() })
            val best = scores.indices.maxByOrNull { scores[it] } ?: error("Empty output")
            val label = labels[best]
            val score = scores[best]
            if (uiPending.compareAndSet(false, true)) {
                runOnUiThread {
                    try {
                        if (lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
                            val uiMs = (SystemClock.elapsedRealtimeNanos() - received) / 1e6
                            resultView.text = String.format(
                                Locale.US, "%s  %.1f%%  |  run %.1f ms  |  UI %.1f ms",
                                label, score * 100, (runEnd - runStart) / 1e6, uiMs
                            )
                        }
                    } finally {
                        uiPending.set(false)
                    }
                }
            }
        } catch (error: Exception) {
            failed = true
            Log.e("CameraLiteRT", "Frame processing failed", error)
            runOnUiThread {
                if (!isDestroyed) resultView.text = "Inference failed. See CameraLiteRT in Logcat."
            }
        } finally {
            frame.close()
        }
    }

    override fun onDestroy() {
        analysis?.clearAnalyzer()
        worker.execute {
            outputs.forEach { it.close() }
            inputs.forEach { it.close() }
            model?.close()
            preprocessor?.close()
        }
        worker.shutdown()
        super.onDestroy()
    }
}
```

This sample reads the target rotation when it binds and relies on ordinary activity recreation for configuration changes. If the activity handles configuration changes itself, or if the display rotates 180° without recreation, update the target rotation on both use cases with a display or orientation listener. Test rotation on the device you plan to ship. [CameraX use case rotations](https://developer.android.com/media/camera/camerax/orientation-rotation)

### Run the example in an emulator

Create an Android 16 virtual device in Android Studio's Device Manager. Set its back camera to **Virtual Scene**, then cold boot it. From a terminal with the Android SDK tools on your path, you can also start it by AVD name. [Android Emulator command-line options](https://developer.android.com/studio/run/emulator-commandline)

```sh
emulator -avd YOUR_AVD_NAME -camera-back virtualscene -camera-front none -no-snapshot-load
```

If you configured the project from scratch, generate the model and labels before building. The ZIP already includes both files. Install and launch the app from Android Studio with the virtual device selected. Allow camera access when prompted. Look for the virtual scene in the preview and a label, score, and two timing values at the bottom. Rotate the device to landscape, press Home, and reopen the app to check that predictions resume.

On an Android 16 x86-64 emulator, the sample displayed the permission message after denial and then showed the rear-camera scene with live predictions after permission was granted. Predictions appeared in portrait and landscape. Android released the camera when the app went to the background and reopened it when the app returned. Use this check to verify the camera and inference path, then collect performance and accuracy results on a physical phone.

<figure style="margin-inline: 0">
  <img src="{{ '/blog/images/camerax-litert-emulator.png' | relative_url }}" alt="A virtual room fills the Android emulator's camera preview. The prediction bar reads shoji, 18.8%, with a run time of 55.1 ms and an analyzer-to-UI time of 111.9 ms." width="2400" height="1080" style="max-width: 100%; height: auto" loading="lazy">
  <figcaption>CameraX rear-camera preview on the Android 16 emulator in landscape. The bottom bar shows LiteRT’s top label and score, inference time, and analyzer-to-UI time for one frame.</figcaption>
</figure>

## Results to collect on your phone

The display shows the top ImageNet label and its softmax score, how long the `run()` call took, and how long elapsed between the analyzer callback and the UI update. The first frame's UI time includes model setup. The later UI times include frame conversion, tensor writes and reads, postprocessing, and waiting for the UI thread. They end around the text update, before the screen necessarily presents it. Capture-to-display timing requires a separate measurement with compatible timestamp timebases and a display presentation endpoint.

| Check | What to record |
| --- | --- |
| Correctness | Run a known image through the Android preprocessing path and a desktop reference using the same crop, interpolation, and normalization. Compare selected tensor pixels and top-five predictions within a tolerance. |
| Orientation and crop | Hold a clearly identifiable object near the center. Repeat in portrait and landscape. Move it to an edge to see when it leaves the analyzed square. |
| First result and steady state | Record setup and first result separately. After 10 warm-up frames, collect at least 100 samples. Report median and p95 for the `run()` call and for analyzer-to-UI time. Record the sample count for each. |
| Throughput and lifecycle | Count analyzed frames and displayed predictions per second over a fixed interval. Watch the preview while backgrounding and reopening the app, denying permission, and rotating the phone. |

For comparable runs, record the model file, phone, Android version, chosen runtime and accelerator, delivered camera resolution, and test duration. Keep the scene and light stable. The live UI samples only predictions accepted by the main-thread gate, so collect inference samples on the worker if you need the distribution of all analyzed frames. Repeat a longer run to see whether performance changes after the phone warms up. The table is a measurement protocol for you to run. [Part 2’s isolated benchmark]({{ '/blog/benchmarking-litert-on-android/' | relative_url }})

## Interpretation

| Symptom | Check first |
| --- | --- |
| The preview freezes or stalls | Check that every analyzer path closes the `ImageProxy`. Keep decoding and inference on the worker. |
| The same wrong label keeps winning | Compare the Android tensor with a known-good reference. Check rotation, RGB order, scaling, crop, and label-index alignment. |
| `run()` is fast but the UI lags | Time CameraX format conversion and bitmap-to-tensor work separately. Measure how long the result waits for the main thread. |
| Predictions flicker between classes | Try top-three results or time-based smoothing. Measure how much smoothing delays a real scene change. A large softmax score alone gives no calibration guarantee. |
| A quantized replacement fails | Inspect the new input and output types, scale, and zero point. Quantize using `q = round(real / scale) + zeroPoint`, clamp to the tensor's range, and dequantize with `real = scale × (q − zeroPoint)`. Use matching typed buffer APIs and the model's own preprocessing. |

The bitmap path makes the preprocessing easy to inspect. CameraX converts the camera stream to RGBA, and `toBitmap()` yields a frame bitmap that the worker releases after drawing. If that work dominates, compare a lower delivered analysis resolution or a direct YUV-to-tensor pipeline while preserving pixel parity. If inference dominates, test an acceleration option supported by your model and device. Compare first result, steady-state p95, and output agreement against the CPU baseline. [LiteRT GPU acceleration](https://developers.google.com/edge/litert/next/gpu) · [LiteRT quantization specification](https://developers.google.com/edge/litert/models/quantization_spec)

## Try it yourself

Pick one object from the ImageNet labels. Take a well-lit still of it and check the desktop and Android predictions against each other. Then run the live sample with the same object and compare the two latency columns. Change one variable, such as analysis resolution, and repeat the protocol. Use the [evaluation guide from Part 1]({{ '/blog/evaluating-computer-vision-on-android/' | relative_url }}) to judge whether the change helps during a real camera session.

## References

- [CameraX image analysis and backpressure](https://developer.android.com/media/camera/camerax/analyze)
- [CameraX rotation and coordinate transforms](https://developer.android.com/media/camera/camerax/transform-output)
- [LiteRT CompiledModel Kotlin API](https://developers.google.com/edge/api/litert/kotlin/com/google/ai/edge/litert/CompiledModel)
- [Keras MobileNetV2 and its preprocessing contract](https://keras.io/api/applications/mobilenet/mobilenet_models/)
