# Changelog

All notable changes to TFLite Trainer GUI are documented here.

---

## [2.0.0] — 2025

### Added
- **5 dataset split modes**: auto, manual, ratio (stratified), k-fold, separate test folder
- **Resource Governor** with 4 power modes: Performance, Balanced, Laptop Safe, Custom
- **Thermal protection**: cross-platform CPU temperature monitoring with configurable pause/stop thresholds
- **Epoch cooldown**: configurable pause between epochs to prevent sustained heat buildup
- **ROCm backend**: AMD GPU support for CachyOS / Arch Linux with GFX version override
- **Batch factor scaling**: automatically reduces batch size in power-limited modes
- Custom power mode UI: per-field control of CPU %, GPU memory %, cooldown intervals, and temperature thresholds
- Dataset scanner: shows class counts, format detection, and split preview on folder selection
- Scrollable left config panel with dynamic split and power option sections

### Fixed
- `StyledLabel` crashed on Python 3.14 when `pady=(tuple)` passed to widget constructor — moved to `.pack()`
- `StyledOptionMenu` crashed on Python 3.14 (`TclError: unknown option -bg`) — all style kwargs now applied via post-construction `.configure()` instead of constructor arguments

---

## [1.0.0] — initial release

- Single-file MobileNetV2 trainer GUI
- Two-phase training (frozen warm-up + fine-tune)
- INT8 TFLite quantization
- Arduino ZIP library generation (C array, headers, `.ino` example)
- PDF training report with confusion matrix and accuracy/loss curves
- Hardware presets: ESP32-S3, Arduino Nano 33 BLE Sense, Raspberry Pi Pico W
- CUDA / CPU backend support
