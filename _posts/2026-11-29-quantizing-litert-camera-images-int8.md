---
title: "From Camera Pixels to INT8 Tensors: Quantizing a LiteRT Image Classifier"
date: 2026-11-29 10:25:00 +0700
summary: "Compare float32 and INT8 in the same CameraX classifier, from RGB pixels and tensor metadata to model size, accuracy, and latency."
share_image: "/blog/images/share/quantizing-litert-camera-images-int8.png"
share_image_alt: "Lab Notes card showing an illustrative conversion from RGB channel value 64 to normalized float32 value minus 0.498 and INT8 code minus 64."
lab_category: android-edge-ai
tags: ["CameraX", "Kotlin", "LiteRT", "Quantization"]
android_series_order: 4
android_series_title: "Compare float32 and INT8"
---

CameraX delivers a frame whose RGB channels already fit in eight bits. Yet if you feed those bytes directly into an INT8 MobileNetV2, the model can run and still give the wrong answer. The pixel value, the normalized value the model was trained on, and the integer code LiteRT expects each mean something different.

This guide takes the live classifier from [Part 3]({{ '/blog/running-litert-with-camerax/' | relative_url }}) and adds a full-integer version of the same MobileNetV2. You will export it, inspect the input and output tensor metadata, change the Kotlin buffer reads and writes, and compare the two models under the same conditions.

## Setup

### Download the Android project

[Download the complete float32 and INT8 CameraX project (ZIP, 16.4 MB)]({{ '/blog/downloads/camerax-litert-float32-int8.zip' | relative_url }}). It includes both MobileNetV2 models, the matching INT8 tensor parameters, all 1,000 ImageNet labels, the Kotlin sample, and the Gradle Wrapper.

Extract the ZIP and open the `camerax-litert-float32-int8` folder in Android Studio. Use JDK 21 and Android SDK Platform 36. To build from a terminal with `ANDROID_HOME` set, run `./gradlew :app:assembleDebug` (Windows PowerShell: `.\gradlew.bat :app:assembleDebug`). The first build downloads Gradle and the Android dependencies.

The app starts in **INT8** mode. Tap **float32** or **INT8** in the **Model** control below the preview to switch in the running app. The result bar names the model that produced the prediction. Wait for the first new result after each switch. Both models are ready to use from the included assets. The bundled INT8 model comes from the synthetic conversion check below. Use representative camera images when calibrating for real use.

Tap **Run benchmark** while the camera is active to compare both models on the same frames. The app displays median and p95 inference latency in milliseconds for each model. The result stays visible when live predictions resume. Open the [Benchmark Explorer](#benchmark-explorer) to inspect the recorded emulator run.

### Reproduce the conversion from Part 3

To follow the manual setup, start with the [tested CameraX and LiteRT Android project from Part 3]({{ '/blog/downloads/camerax-litert-android.zip' | relative_url }}). It uses CameraX 1.5.3, LiteRT 2.4.0, a CPU `CompiledModel`, and an ImageNet MobileNetV2 with a fixed `[1, 224, 224, 3]` input and `[1, 1000]` output. Keep its existing `model.tflite`, `labels.txt`, and Kotlin preprocessing as your float32 baseline. Run that app once before changing it.

For conversion and evaluation, use Python 3.11 in a virtual environment and install `tensorflow==2.20.0` and `Pillow`. The pretrained weights download on the first export. Put representative JPEG or PNG images directly in a `calibration/` folder at the Android project root. Use camera images that cover the lighting, colors, backgrounds, and framing the deployed app will see. Start with 100–500 images if available. For evaluation, set aside a different, labeled set before calibration. [Post-training quantization in LiteRT](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/post_training_quantization)

### Three types in one camera pipeline

| Stage | Representation | Meaning |
| --- | --- | --- |
| Camera color | RGB channels with values in `0…255` | Part 3 gets these unsigned channel values from packed Android pixel integers. CameraX supplies RGBA in that sample, and the model uses RGB. |
| Model preprocessing | float32 values in `−1…1` | MobileNetV2 expects `pixel / 127.5 − 1` after center crop, rotation, and resize. |
| Quantized model input | Signed `int8` values in `−128…127` | Each byte encodes a real value using the input tensor's scale and zero point. Kotlin stores signed INT8 values in a `ByteArray`. |

`uint8` also has 256 codes, with a numeric range of `0…255`. If a different model declares UINT8 input, use its metadata and clamp to that range. The same byte pattern can mean `255` as UINT8 and `−1` as INT8. In Kotlin, `byte.toInt() and 0xff` recovers the unsigned numeric value from that pattern. For this article, both model tensors use signed INT8. Check each tensor independently. A model can have quantized weights and still expose float32 input and output. Float16 weight quantization is another export option and can also keep a float32 interface. [LiteRT tensor quantization specification](https://developers.google.com/edge/litert/quantization/quantization_spec)

The scale is the real-value step between adjacent codes. The zero point is the integer code that represents real zero. In a LiteRT INT8 convolution, weights can have a separate scale for each output channel, while the bias uses INT32. The app only feeds the input tensor and reads the output tensor. LiteRT handles these internal types.

<figure style="margin-inline: 0">
  <img src="{{ '/blog/images/camerax-int8-pixel-pipeline.png' | relative_url }}" alt="An RGB channel value of 64 becomes approximately minus 0.498 after MobileNetV2 normalization. With an illustrative scale of one over 128 and a zero point of zero, it becomes the signed INT8 code minus 64." width="1200" height="380" style="max-width: 100%; height: auto" loading="lazy">
  <figcaption>One channel value follows the same normalization in both builds. The INT8 build adds a conversion using the exported input tensor’s scale and zero point.</figcaption>
</figure>

## Procedure

### Export full-integer MobileNetV2

The converter uses the representative images to estimate ranges inside the network. Apply the same preprocessing policy that the live model receives. Save camera images upright or preserve their EXIF orientation, and retain a center square with the same framing as the analyzer. Pillow and Android can differ at interpolation and crop boundaries, so use the desktop helper for a repeatable offline comparison and verify Android tensor parity separately.

Save this as `export_int8.py` in the Android project root. The converter is restricted to integer built-in operators and requested to expose INT8 at both ends. If an operation cannot be converted with these settings, fix the export rather than quietly changing the benchmark to a mixed-precision model. [Full integer quantization](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/post_training_integer_quant)

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

ASSETS = Path("app/src/main/assets")


def preprocess(path):
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        side = min(rgb.size)
        left, top = (rgb.width - side) / 2, (rgb.height - side) / 2
        box = (left, top, left + side, top + side)
        resized = rgb.resize((224, 224), Image.Resampling.BILINEAR, box)
        return (np.asarray(resized, dtype=np.float32) / 127.5 - 1.0)[None, ...]


def representative_images(paths):
    for path in paths:
        yield [preprocess(path)]


def quant_params(detail, expected_shape):
    params = detail["quantization_parameters"]
    scales, zeros = params["scales"], params["zero_points"]
    if (tuple(detail["shape"]) != expected_shape or detail["dtype"] != np.int8
            or len(scales) != 1 or len(zeros) != 1
            or not np.isfinite(scales[0]) or scales[0] <= 0
            or not -128 <= zeros[0] <= 127):
        raise ValueError("Expected a fixed-shape, per-tensor INT8 interface")
    return {"scale": float(scales[0]), "zeroPoint": int(zeros[0])}


def main():
    paths = sorted(
        path for path in Path("calibration").iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not paths:
        raise ValueError("Add representative images to calibration/")

    model = tf.keras.applications.MobileNetV2(weights="imagenet")
    with TemporaryDirectory() as saved_model:
        spec = tf.TensorSpec((1, 224, 224, 3), tf.float32, name="image")
        model.export(saved_model, input_signature=[spec], verbose=False)
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: representative_images(paths)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        model_bytes = converter.convert()

    runner = tf.lite.Interpreter(model_content=model_bytes)
    runner.allocate_tensors()
    (input_detail,) = runner.get_input_details()
    (output_detail,) = runner.get_output_details()
    metadata = {
        "input": quant_params(input_detail, (1, 224, 224, 3)),
        "output": quant_params(output_detail, (1, 1000)),
    }
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "model-int8.tflite").write_bytes(model_bytes)
    (ASSETS / "model-int8.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"{len(paths)} calibration images, {len(model_bytes):,} model bytes")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
```

Run `python export_int8.py`. The JSON is a sidecar file generated from the actual input and output tensors. Copy or regenerate it together with its matching `.tflite` file. The internal convolution weights can use one scale per output channel. The Kotlin changes need only the per-tensor parameters for the model interface.

### Convert the input and decode the output in Kotlin

The downloadable project's `LiveClassifierActivity.kt` keeps the CameraX analyzer, crop, rotation, resizing, and normalization from Part 3. The Model control changes which asset the worker opens. Both assets use the existing `noCompress += "tflite"` packaging rule.

The activity uses these declarations at file scope. The supported signed INT8 range is applied before narrowing to `Byte`, which would otherwise wrap. [LiteRT Kotlin TensorBuffer API](https://developers.google.com/edge/api/litert/kotlin/com/google/ai/edge/litert/TensorBuffer)

```kotlin
import kotlin.math.roundToInt
import org.json.JSONObject

private enum class ModelMode(val label: String, val assetName: String) {
    FLOAT32("float32", "model.tflite"),
    INT8("INT8", "model-int8.tflite"),
}

private data class Quantization(val scale: Double, val zeroPoint: Int) {
    init {
        require(scale.isFinite() && scale > 0 && zeroPoint in -128..127)
    }

    fun encode(value: Float): Byte =
        ((value / scale + zeroPoint).roundToInt()).coerceIn(-128, 127).toByte()

    fun decode(value: Byte): Float =
        ((value.toInt() - zeroPoint) * scale).toFloat()
}

private fun JSONObject.quantization(name: String): Quantization {
    val tensor = getJSONObject(name)
    return Quantization(tensor.getDouble("scale"), tensor.getInt("zeroPoint"))
}
```

The analyzer worker owns the quantization parameters and reuses the input byte array across frames.

```kotlin
private var inputQuant: Quantization? = null
private var outputQuant: Quantization? = null
private val quantizedPixels = ByteArray(SIZE * SIZE * 3)
```

When the reader picks a model, the UI records a new selection. The analyzer snapshots it at the start of a frame. If the loaded model differs, the same worker releases its buffers and compiles the newly selected asset. `releaseModel()` also clears the old quantization parameters. The camera stays bound during the switch. The UI checks that each result belongs to the current selection before displaying it, so a frame already in flight cannot overwrite the new selection's status.

```kotlin
private fun modelFor(mode: ModelMode): CompiledModel {
    if (loadedMode == mode) return checkNotNull(model)

    releaseModel()
    val engine = CompiledModel.create(assets, mode.assetName, CompiledModel.Options(Accelerator.CPU))
    model = engine
    inputs = engine.createInputBuffers()
    outputs = engine.createOutputBuffers()
    check(inputs.size == 1 && outputs.size == 1)
    if (mode == ModelMode.INT8) {
        val json = assets.open("model-int8.json").bufferedReader().use { it.readText() }
        val metadata = JSONObject(json)
        inputQuant = metadata.quantization("input")
        outputQuant = metadata.quantization("output")
    }
    loadedMode = mode
    Log.i("CameraLiteRT", "Loaded ${mode.label} from ${mode.assetName}")
    return engine
}
```

Once the selected model is ready, the analyzer writes that frame using its tensor type. LiteRT returns a new output array, and the INT8 path converts it to floats so the UI can display a score.

```kotlin
val pixels = processor.fill(frame)
val encoding = inputQuant
if (encoding == null) {
    inputs.single().writeFloat(pixels)
} else {
    check(pixels.size == quantizedPixels.size)
    for (i in pixels.indices) {
        quantizedPixels[i] = encoding.encode(pixels[i])
    }
    inputs.single().writeInt8(quantizedPixels)
}

val runStart = SystemClock.elapsedRealtimeNanos()
engine.run(inputs, outputs)
val runEnd = SystemClock.elapsedRealtimeNanos()

val decoding = outputQuant
val scores = if (decoding == null) {
    outputs.single().readFloat()
} else {
    val bytes = outputs.single().readInt8()
    FloatArray(bytes.size) { decoding.decode(bytes[it]) }
}
```

The formulas are `q = clamp(round(real / scale + zeroPoint))` for input and `real = (q − zeroPoint) × scale` for output. With an illustrative input scale of `1/128` and zero point of `0`, `64 / 127.5 − 1` is about `−0.498`, so the signed byte is `−64`. At the high end, `+1` would round to `128` and be clamped to `127`. Read the actual output parameters separately. Use the dequantized scores for display and thresholds. Equal INT8 codes can create ties between classes that had different float scores.

### Evaluate both models on held-out images

Make `eval.csv` with columns `path,label_index`. Paths are relative to the CSV file, and each index is zero-based in the original `labels.txt`. Use images with known ImageNet-equivalent classes and verify the label mapping. If you have no ground-truth labels, report prediction agreement or manually inspect disagreements separately from accuracy.

Save this as `compare_models.py` alongside the exporter. It feeds each image to both models and reports top-1 accuracy and agreement. Kotlin's `roundToInt()` rounds ties toward positive infinity, so the offline encoder uses `floor(x + 0.5)` for the same rule.

```python
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf

from export_int8 import ASSETS, preprocess, quant_params


def open_model(name):
    path = ASSETS / name
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
    interpreter.allocate_tensors()
    (input_detail,) = interpreter.get_input_details()
    (output_detail,) = interpreter.get_output_details()
    return interpreter, input_detail, output_detail


def predict(model, pixels, int8=False):
    runner, input_detail, output_detail = model
    if int8:
        qin = quant_params(input_detail, (1, 224, 224, 3))
        qout = quant_params(output_detail, (1, 1000))
        codes = np.floor(pixels.astype(np.float64) / qin["scale"] + qin["zeroPoint"] + 0.5)
        pixels = np.clip(codes, -128, 127).astype(np.int8)
    runner.set_tensor(input_detail["index"], pixels)
    runner.invoke()
    scores = runner.get_tensor(output_detail["index"])[0]
    if int8:
        scores = (scores.astype(np.int32) - qout["zeroPoint"]) * qout["scale"]
    return int(scores.argmax())


float_model = open_model("model.tflite")
int8_model = open_model("model-int8.tflite")
manifest = Path("eval.csv")
float_correct = int8_correct = agreement = total = 0
with manifest.open(newline="", encoding="utf-8") as stream:
    for row in csv.DictReader(stream):
        truth = int(row["label_index"])
        if not 0 <= truth < 1000:
            raise ValueError(f"Invalid ImageNet index: {truth}")
        pixels = preprocess(manifest.parent / row["path"])
        fp = predict(float_model, pixels)
        qp = predict(int8_model, pixels, int8=True)
        float_correct += int(fp == truth)
        int8_correct += int(qp == truth)
        agreement += int(fp == qp)
        total += 1
if not total:
    raise ValueError("Add held-out, labeled images to eval.csv")
for label, count in (("float32 top-1", float_correct), ("INT8 top-1", int8_correct),
                     ("top-1 agreement", agreement)):
    print(f"{label}: {count}/{total} ({count / total:.1%})")
```

Desktop scores help isolate model and preprocessing changes. For a device parity check, save a test tensor after Android preprocessing, run the same tensor offline, and compare several dequantized scores and ranked labels. Use a tolerance for floating-point differences. For image conversion parity, start with an upright, known-color image and compare pixels away from edges, then test the crop and rotation separately.

## Results

### Conversion check

Using TensorFlow 2.20.0, a smoke test exported the INT8 model with 12 synthetic color-pattern images and ran both models on three separate synthetic inputs. The Part 3 float32 file was 13,983,292 bytes and the INT8 file was 4,011,952 bytes, a 71.3% reduction for these two files. The exported INT8 input used a scale of about `0.00784314` and zero point `−1`. Its output used a scale of `0.00390625` and zero point `−128`. These inputs and placeholder labels exercise the code path. Use labeled camera images to measure accuracy.

The downloadable project built from a fresh ZIP extraction and ran on an Android 16 x86-64 emulator using Virtual Scene. On one installation, the app switched from INT8 to float32 and back to INT8. Both modes displayed a prediction, and the camera stayed active in the same app process. For device performance, follow the measurements below on a physical phone.

<figure id="int8-emulator-result" style="width: 100%; max-width: 22rem; margin-inline: auto">
  <img src="{{ '/blog/images/camerax-litert-int8-emulator.png' | relative_url }}" alt="The CameraX preview shows a virtual room. The Model control offers float32 and INT8, with INT8 selected. The prediction bar shows home theater at 11.3%." width="1080" height="2400" style="max-width: 100%; height: auto" loading="lazy">
  <figcaption>The Model control on the Android 16 emulator after switching back to INT8. The camera preview stays active, and the result bar names the model that produced the label, score, and timings for one frame.</figcaption>
</figure>

### Run the paired benchmark

The download includes `PairedBenchmark.kt`. **Run benchmark** keeps the CameraX preview active and pauses live prediction updates. For every frame that reaches the analyzer during the run, the app crops, rotates, resizes, and normalizes it once. It writes those values to the float32 input tensor and encodes the same values using the INT8 input tensor's scale and zero point. This gives both models the same scene, crop, and orientation for every pair.

The app alternates which model runs first on each frame, discards the first 10 pairs as warm-up, and records the next 60 pairs. Each model contributes one timing per pair. The timer surrounds the synchronous `CompiledModel.run()` call. Model loading, frame preprocessing, input quantization, tensor writes, output decoding, and UI updates are outside that interval. CameraX can still drop frames while the worker is busy, so 60 pairs means 60 analyzed frames, with two inference calls per frame.

The median averages the two middle timings after sorting. With 60 timings per model, p95 is the 57th value in ascending order, using nearest rank. Wait for both rows to appear before recording a run. The previous live model resumes after the benchmark, and tapping the button again starts a fresh run.

<figure id="paired-benchmark-result" style="width: 100%; max-width: 22rem; margin-inline: auto">
  <img src="{{ '/blog/images/camerax-litert-paired-benchmark.png' | relative_url }}" alt="CameraX preview with the completed 60-frame benchmark below it. Float32 shows median 64.55 ms and p95 125.59 ms. INT8 shows median 63.47 ms and p95 169.63 ms." width="1080" height="2400" style="max-width: 100%; height: auto" loading="lazy">
  <figcaption>One Android 16 emulator run with 60 measured frame pairs. The panel shows median and p95 inference latency for both models after live CameraX predictions have resumed.</figcaption>
</figure>

{% include benchmark-explorer.html %}

### Measurements on a phone

Use the [benchmark protocol in Part 2]({{ '/blog/benchmarking-litert-on-android/' | relative_url }}) as a starting point. For inference latency, run the paired benchmark several times on one physical phone and record the median and p95 from each run. Keep the LiteRT version, CPU configuration, camera resolution, and scene fixed. For analyzer-to-UI latency, measure each model separately with the Model control and record the first prediction after switching separately, since it can include model loading. Use a stable scene or replay fixed inputs for an end-to-end comparison.

| Metric | How to compare |
| --- | --- |
| Model size | Compare the bytes of the two `.tflite` files. Record APK size separately if both models are packaged. |
| Accuracy | Report top-1 correct out of the same number of held-out labeled images and the percentage for each model. Record agreement separately. |
| Inference latency | Report median and p95 in milliseconds around `engine.run()` on the same phone and accelerator. |
| Analyzer-to-UI latency | Report median and p95 from analyzer callback to UI update. This includes preprocessing, tensor conversion, output decoding, and UI scheduling. |
| Throughput | Count analyzed frames and displayed predictions per second over a fixed interval. CameraX can skip waiting frames, and Part 3's UI gate can skip a display update. |

Collect inference timings on the worker for every analyzed frame you count. For analyzer-to-UI latency, collect timings where the UI update actually occurs and record that sample count separately. Avoid logging every frame inside the timed interval. Keep the first-run and steady-state records separate, and note the phone, Android version, delivered resolution, and whether the device was warming up.

## Interpretation

- **Smaller model, similar latency.** The file size reduction concerns stored weights. End-to-end speed also depends on frame conversion, memory copies, and the runtime kernels used on the phone. This Kotlin example adds an explicit float-to-byte pass before inference.
- **Faster inference, little UI improvement.** Time preprocessing, buffer writes and reads, and UI scheduling separately. A shorter `engine.run()` can leave the rest of the pipeline as the main cost.
- **Agreement drops sharply.** Check RGB order, the MobileNetV2 normalization range, and both tensors' data types, scales, and zero points before changing the model. A mismatch can still produce finite scores. If preprocessing matches, compare INT8 errors across lighting conditions and revisit what the calibration set covers.
- **INT8 loses accuracy on a few classes.** Inspect the paired examples and score margins. Report the held-out sample count and class distribution so readers can judge how much weight to place on the change.

For an accelerator comparison, start with the CPU baseline and record the actual runtime configuration and the separate timing distributions for each supported backend. Integer input alone does not identify which backend executed the graph.

## Try it yourself

Export your INT8 model, run a few held-out images through both models, and check the label and score for one case where they disagree. Then open the app with the virtual camera active and tap **Run benchmark**. For production measurements, repeat on a physical phone and save the sample counts, median, and p95.

## References

- [Part 3 and the tested CameraX Android project]({{ '/blog/running-litert-with-camerax/' | relative_url }})
- [Keras MobileNetV2 preprocessing](https://keras.io/api/applications/mobilenet/mobilenet_models/)
- [LiteRT post-training integer quantization](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/post_training_integer_quant)
- [LiteRT INT8 tensor specification](https://developers.google.com/edge/litert/quantization/quantization_spec)
- [LiteRT Kotlin TensorBuffer API](https://developers.google.com/edge/api/litert/kotlin/com/google/ai/edge/litert/TensorBuffer)
