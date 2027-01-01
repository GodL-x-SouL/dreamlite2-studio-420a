# DreamLite Studio

A native Android app that runs ByteDance's **DreamLite2-mobile** directly on your phone to create and edit images.
Once the model is downloaded, it works offline. This is an experimental app.

- 📱 **Get the app:** [GitHub Releases](https://github.com/bear2u/Dreamlite-mobile-app-test/releases/latest)
- 🤗 **Model (Hugging Face):** [Tommyksjw82/DreamLite2-mobile-android-onnx](https://huggingface.co/Tommyksjw82/DreamLite2-mobile-android-onnx)
- Original model: [ByteDance/DreamLite2](https://huggingface.co/ByteDance/DreamLite2)

| Create                   | Edit with drawing      | Korean input                                           |
| ------------------------ | ---------------------- | ------------------------------------------------------ |
| ![Create](docs/make.jpg) | ![Edit](docs/edit.jpg) | ![Korean](docs/korean.jpg) |

## Features

- **Create**: Generate images from text. 5 aspect ratios (1:1, 3:4, 4:3, 9:16, 16:9), sizes 512, 768, and 1024
- **Edit**: Fix images with text instructions, turn lines drawn on a photo into real objects, and composite up to 3 photos
- **Korean input**: The model only understands English, so ML Kit translates on-device. The translated text can be edited on screen.
- **Library**: Save, share, and delete. Fixed seeds and stopping mid-generation are also supported.

## Requirements

- Android 10 (API 29) or later, arm64 phone. 8GB or more of RAM recommended
- Build: JDK 17 or later, Android SDK 37 (macOS/Linux. There is no `gradlew.bat`)
- The model bundle (approx. 1.4GB) is downloaded by the app from Hugging Face on first launch.

## Building

Create a `local.properties` file. It is not committed to git.

```properties
sdk.dir=/path/to/Android/sdk
# Optional: only when downloading the model from somewhere else
model.server=http://192.168.0.10:8000
```

```bash
./gradlew testDebugUnitTest assembleRelease
# app/build/outputs/apk/release/app-release.apk
```

If there is no signing key, the release build is signed with the debug key. To sign with your own key, place a `release.jks` file (key alias `app`) in the root and a `keystore.properties` file containing one line, `password=...`. Both files are in `.gitignore`, so do not commit them.

## Model bundle

On first launch, the app downloads `DreamLite2-android-model-v1.bin` from Hugging Face [Tommyksjw82/DreamLite2-mobile-android-onnx](https://huggingface.co/Tommyksjw82/DreamLite2-mobile-android-onnx). The URL can be changed on the app's first screen. Links ending in `.bin` are used as-is; if you enter only a server address, the app downloads `<address>/download/DreamLite2-android-model-v1.bin`.
The model conversion script is not in this repository.

The bundle is a sequence of the 4-byte `"DLPK"` magic, a header length (little-endian uint32), a JSON header, and the file contents.

```json
{"version": 1, "files": [{"name": "...", "size": 0, "sha256": "..."}]}
```

Inside are 8-bit quantized ONNX models (a sentence encoder, a DiT split into three parts, and an autoencoder split into four parts) and vocabulary/embedding files.
The names and inputs/outputs the app reads are in `Engine.kt`.

## Benchmarks

Measured on an **Android virtual phone** (8GB memory) on a Mac Studio (M5 Ultra). Not measured on a real phone, and will be slower on one.

| Task                          | Time       | Peak app memory |
| ----------------------------- | ---------- | --------------- |
| 512×512 generation            | approx. 4s | not measured    |
| 768×1376 generation           | 12.6s      | not measured    |
| 1024×1024 image edit          | 22.2s      | 1.45GB          |
| 3-photo composite at 768×1376 | 39.8s      | 1.7GB           |

Known limitations: words are sometimes dropped in translation, and clothing colors can bleed when compositing multiple people.

## Source structure

`app/src/main/java/dev/dreamlite/studio/`

| File                           | Role                                                                                                     |
| ------------------------------ | -------------------------------------------------------------------------------------------------------- |
| `Engine.kt`                    | Text → 4-step generation → image conversion with ONNX Runtime (CPU). Large images are processed in tiles |
| `Sampling.kt`, `Tokenizer.kt`  | Noise steps and size calculation, converting text to tokens                                              |
| `Models.kt`                    | Model bundle download, SHA-256 checks, skipping already-finished files                                   |
| `Translate.kt`                 | Korean → English                                                                                         |
| `Gallery.kt`, `StudioModel.kt` | Library, screen state                                                                                    |
| `Ui.kt`, `MainActivity.kt`     | Jetpack Compose screens                                                                                  |

## License

DreamLite2 weights are under ByteDance's **CC BY-NC 4.0 (non-commercial)**. Check the original model's terms before using results made with this app.
The license for this app's source code has not been decided yet.
