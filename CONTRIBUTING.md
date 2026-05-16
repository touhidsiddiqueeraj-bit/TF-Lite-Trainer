# Contributing

Contributions are welcome. Please follow these guidelines.

## Reporting bugs

Open an issue and include:
- Your OS and Python version (`python --version`)
- TensorFlow version (`python -c "import tensorflow as tf; print(tf.__version__)"`)
- The full traceback from your terminal
- What you were doing when it crashed

## Suggesting features

Open an issue with the `enhancement` label. Describe the use case, not just the feature.

## Pull requests

1. Fork the repo and create a branch: `git checkout -b feature/my-thing`
2. Keep changes focused — one feature or fix per PR
3. Test on at least one platform before submitting
4. Update `CHANGELOG.md` under a new `[Unreleased]` section
5. Open the PR against `main`

## Code style

- Standard Python (PEP 8, 4-space indent)
- Keep the app single-file (`tflite_trainer_gui.py`) — don't split into packages without discussion
- All GUI code must remain tkinter-only (no PyQt, wx, etc.)
- New widget styling must be compatible with Python 3.9 – 3.14 tkinter

## Running locally

```bash
git clone https://github.com/<you>/tflite-trainer.git
cd tflite-trainer
pip install -r requirements.txt
python tflite_trainer_gui.py
```
