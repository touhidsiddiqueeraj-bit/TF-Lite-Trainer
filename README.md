# TFLite Trainer GUI

> **Train MobileNetV2 image classifiers directly on your PC and deploy them to ESP32, Arduino, or any MCU — with one click.**

A single-file Python GUI that takes a folder of labelled images and produces a ready-to-flash Arduino ZIP library containing an INT8 quantized TFLite model, auto-generated C headers, a usage example, and a PDF training report.

---

## Screenshots

> Left panel: configuration · Right panel: live training console

```
┌─────────────────────────────────┬───────────────────────────────────┐
│  📁 Dataset                     │  Training Console                 │
│  🔀 Split Configuration         │  [INFO] TensorFlow 2.x loaded     │
│  🔧 Hardware Target             │  [PHASE] Phase 1: Warm-up...      │
│  ⚙️  Training Parameters        │  [EPOCH] Ep 001 | acc=0.72 ...    │
│  ⚡ Compute Backend             │  [OK]   Fine-tune done in 84s     │
│  🛡️  Resource Governor          │  [DONE] Accuracy: 96.40%          │
│  ▶ Start Training               │  ████████████████████ 100%        │
└─────────────────────────────────┴───────────────────────────────────┘
```

---

## Features

### Dataset Splitting (5 modes)
| Mode | Description |
|------|-------------|
| `auto` | Detects existing `train/test` folders, or auto-splits a single flat folder |
| `manual` | Browse to separate train, validation, and test folders |
| `ratio` | Set custom percentages (e.g. 70 / 15 / 15) with optional stratification |
| `kfold` | K-Fold cross-validation — trains on the first fold |
| `separate_test` | Existing `train/` folder + a separately browsed test folder |

### Hardware Presets
| Preset | Flash | RAM | Alpha | Input |
|--------|-------|-----|-------|-------|
| ESP32-S3 N16R8 *(recommended)* | 16 MB | 8 MB | 0.35 | 96 px |
| ESP32-S3 Standard | 4 MB | 2 MB | 0.35 | 96 px |
| Arduino Nano 33 BLE Sense | 1 MB | 256 KB | 0.35 | 64 px |
| Raspberry Pi Pico W | 2 MB | 264 KB | 0.50 | 96 px |
| Generic / Custom | — | — | any | any |

### Resource Governor (Power Modes)
| Mode | CPU | GPU mem | Cooldown | Temp pause | Temp stop |
|------|-----|---------|----------|------------|-----------|
| Performance | 100% | 100% | none | 90 °C | 95 °C |
| Balanced | 75% | 80% | every 10 ep / 5 s | 85 °C | 90 °C |
| Laptop Safe | 50% | 50% | every 5 ep / 10 s | 75 °C | 85 °C |
| Custom | ✏️ | ✏️ | ✏️ | ✏️ | ✏️ |

### Compute Backends
- **Auto-detect** — tries CUDA → ROCm → CPU
- **AMD ROCm** (CachyOS / Arch Linux) — configurable GFX version string
- **NVIDIA CUDA** — auto-detected via TensorFlow
- **CPU Only** — always works, good for small datasets or testing

### Training Pipeline
- Two-phase transfer learning: frozen warm-up → partial fine-tune
- Data augmentation: random flip, rotation, zoom, brightness, contrast
- Callbacks: ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
- INT8 full-integer quantization via representative dataset
- Cross-platform CPU temperature monitoring with automatic pause / emergency stop

### Outputs (per run)
```
<output_dir>/
├── <ModelName>.keras          # Full Keras model
├── <ModelName>.tflite         # INT8 quantized TFLite model
├── <ModelName>.zip            # Arduino-compatible library ZIP
│   ├── <ModelName>.h          # Master include
│   ├── model_data.h / .cpp    # C array of model bytes
│   ├── labels.h               # CLASS_LABELS[] array
│   ├── model_info.h           # Dimensions, arena size, threshold
│   ├── keywords.txt
│   ├── library.properties
│   ├── examples/BasicInference/BasicInference.ino
│   └── <ModelName>_report.pdf
├── confusion_matrix.png
└── training_history.png
```

---

## Requirements

```bash
pip install tensorflow scikit-learn matplotlib seaborn fpdf2
```

Python **3.9 – 3.14** · tkinter (ships with Python on all platforms)

> **ROCm users (Arch / CachyOS):**
> ```bash
> yay -S tensorflow-rocm rocm-opencl-runtime
> ```

---

## Quick Start

```bash
git clone https://github.com/<you>/tflite-trainer.git
cd tflite-trainer
pip install -r requirements.txt
python tflite_trainer_gui.py
```

1. **Browse** to your dataset folder (subfolders = class names)
2. Choose a **hardware preset** or set custom parameters
3. Pick a **split method** (default: `auto`)
4. Select a **power mode** (use `Laptop Safe` on battery)
5. Click **▶ Start Training**
6. When done, click **📂 Open Output Folder** and install the ZIP in Arduino IDE via  
   *Sketch → Include Library → Add .ZIP Library*

---

## Dataset Format

Any of these structures work:

```
# Option A — single flat folder (auto-split)
dataset/
  cat/   img1.jpg  img2.jpg ...
  dog/   img1.jpg  img2.jpg ...

# Option B — pre-split
dataset/
  train/
    cat/  ...
    dog/  ...
  test/
    cat/  ...
    dog/  ...
```

Supported image types: `.jpg` `.jpeg` `.png` `.bmp` `.gif`

---

## Arduino Usage

```cpp
#include <MyModel.h>          // generated header
#include <TensorFlowLite.h>

void setup() {
    modelSetup();             // allocates tensor arena
}

void loop() {
    uint8_t* rgb = getCameraFrame();   // your camera code
    String result = runInference(rgb); // e.g. "cat (94.2%)"
    Serial.println(result);
}
```

The generated `model_info.h` defines `MODEL_INPUT_WIDTH`, `MODEL_INPUT_HEIGHT`, `TENSOR_ARENA_SIZE`, and `CONFIDENCE_THRESHOLD` — adjust them without retraining.

---

## Compatibility

| Platform | Tested |
|----------|--------|
| Linux (Ubuntu, Arch, CachyOS) | ✅ |
| Windows 10 / 11 | ✅ |
| macOS 13+ | ✅ |
| Python 3.9 – 3.14 | ✅ |
| TensorFlow 2.10 – 2.18 | ✅ |

---

## License

MIT — see [LICENSE](LICENSE)
