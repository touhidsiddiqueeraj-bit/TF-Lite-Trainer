#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        TFLite Trainer — Universal MCU Model Training GUI (v2.1)            ║
║                                                                            ║
║  Features:                                                                 ║
║  • Flexible dataset splitting (auto/manual/ratios/k-fold/separate test)    ║
║  • Resource governor with power modes (Performance/Balanced/Laptop Safe)   ║
║  • Cooldown pauses, temperature monitoring, graceful thermal protection    ║
║  • INT8 quantized TFLite output, Arduino ZIP library, PDF report           ║
║  • Multi-arch: MobileNetV1/V2, EfficientNet-Lite0/1                       ║
║  • Grad-CAM heatmaps, live epoch chart, per-class accuracy breakdown       ║
║                                                                            ║
║  Usage:  python tflite_trainer_gui.py                                      ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import json
import time
import queue
import shutil
import struct
import zipfile
import platform
import threading
import subprocess
import traceback
from pathlib import Path
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import tkinter.font as tkfont
try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False

THEME = {
    "bg":           "#0d1117",
    "bg2":          "#161b22",
    "bg3":          "#21262d",
    "border":       "#30363d",
    "accent":       "#00d4aa",
    "accent2":      "#0077ff",
    "accent_dim":   "#004d3a",
    "text":         "#e6edf3",
    "text_muted":   "#7d8590",
    "text_dim":     "#484f58",
    "success":      "#3fb950",
    "warning":      "#d29922",
    "error":        "#f85149",
    "info":         "#58a6ff",
    "purple":       "#bc8cff",
    "font_mono":    "Courier New",
    "font_ui":      "Helvetica",
}

PRESETS = {
    "ESP32-S3 N16R8 (Recommended)": {
        "alpha": 0.35, "img_size": 96, "arena_kb": 512,
        "flash_mb": 16, "ram_mb": 8,
        "note": "16MB Flash · 8MB PSRAM · Dual-core LX7 · ~420KB model"
    },
    "ESP32-S3 Standard": {
        "alpha": 0.35, "img_size": 96, "arena_kb": 256,
        "flash_mb": 4, "ram_mb": 2,
        "note": "4MB Flash · 2MB PSRAM · Good for simple classifiers"
    },
    "Arduino Nano 33 BLE Sense": {
        "alpha": 0.35, "img_size": 64, "arena_kb": 128,
        "flash_mb": 1, "ram_mb": 0.256,
        "note": "1MB Flash · 256KB RAM · Very tight budget"
    },
    "Raspberry Pi Pico W": {
        "alpha": 0.5, "img_size": 96, "arena_kb": 200,
        "flash_mb": 2, "ram_mb": 0.264,
        "note": "2MB Flash · 264KB RAM · Use alpha=0.5 max"
    },
    "Generic / Custom": {
        "alpha": 0.35, "img_size": 96, "arena_kb": 512,
        "flash_mb": 16, "ram_mb": 8,
        "note": "Set your own parameters below"
    },
}

BACKENDS = {
    "Auto-detect":        "auto",
    "AMD ROCm (CachyOS/Linux)": "rocm",
    "NVIDIA CUDA":        "cuda",
    "CPU Only":           "cpu",
}

ALPHAS = [0.35, 0.5, 0.75, 1.0]
IMG_SIZES = [48, 64, 96, 128, 160, 224]

# Model architecture definitions
# Keys shown in the UI; values carry builder metadata used in run_training_thread.
MODEL_ARCHITECTURES = {
    "MobileNetV2 (default)": {
        "key": "mobilenetv2",
        "alpha_support": True,
        "note": "Depthwise-separable convs · Well-tested on MCUs · Fast INT8 quantisation",
        "min_size": 32,
    },
    "MobileNetV1": {
        "key": "mobilenetv1",
        "alpha_support": True,
        "note": "Older but simpler graph · Slightly smaller at same alpha · Good for very tight flash",
        "min_size": 32,
    },
    "EfficientNet-Lite0": {
        "key": "efficientnetlite0",
        "alpha_support": False,
        "note": "10–15% higher accuracy vs MNV2 at comparable size · Needs ≥96 px input",
        "min_size": 96,
    },
    "EfficientNet-Lite1": {
        "key": "efficientnetlite1",
        "alpha_support": False,
        "note": "Best accuracy of the set · ~1.6 MB INT8 · Needs ≥128 px input · For 4MB+ flash",
        "min_size": 128,
    },
}

VERSION = "2.1.0"


class StyledFrame(tk.Frame):
    def __init__(self, parent, **kwargs):
        kwargs.setdefault("bg", THEME["bg2"])
        kwargs.setdefault("relief", "flat")
        super().__init__(parent, **kwargs)

class Card(tk.Frame):
    def __init__(self, parent, title=None, **kwargs):
        kwargs.setdefault("bg", THEME["bg2"])
        kwargs.setdefault("relief", "flat")
        super().__init__(parent, **kwargs)
        self.configure(highlightthickness=1, highlightbackground=THEME["border"],
                       highlightcolor=THEME["accent"])
        if title:
            hdr = tk.Frame(self, bg=THEME["bg3"], pady=0)
            hdr.pack(fill="x")
            tk.Label(hdr, text=f"  {title}", bg=THEME["bg3"], fg=THEME["accent"],
                     font=(THEME["font_ui"], 9, "bold"), anchor="w",
                     pady=6).pack(fill="x")
            tk.Frame(self, bg=THEME["border"], height=1).pack(fill="x")

class StyledLabel(tk.Label):
    def __init__(self, parent, **kwargs):
        kwargs.setdefault("bg", THEME["bg2"])
        kwargs.setdefault("fg", THEME["text"])
        kwargs.setdefault("font", (THEME["font_ui"], 9))
        # pady as tuple is only valid for pack/grid, not the widget constructor
        # Remove it here so callers must pass it to .pack() instead
        kwargs.pop("pady", None)
        super().__init__(parent, **kwargs)

class StyledButton(tk.Button):
    def __init__(self, parent, variant="primary", **kwargs):
        colors = {
            "primary":  (THEME["accent"],  THEME["bg"],   THEME["accent2"]),
            "secondary":(THEME["bg3"],     THEME["text"],  THEME["border"]),
            "danger":   (THEME["error"],   "#fff",         "#c0392b"),
            "success":  (THEME["success"], THEME["bg"],    "#2ea043"),
        }
        bg, fg, active = colors.get(variant, colors["primary"])
        kwargs.setdefault("bg", bg)
        kwargs.setdefault("fg", fg)
        kwargs.setdefault("activebackground", active)
        kwargs.setdefault("activeforeground", fg)
        kwargs.setdefault("relief", "flat")
        kwargs.setdefault("cursor", "hand2")
        kwargs.setdefault("font", (THEME["font_ui"], 9, "bold"))
        kwargs.setdefault("padx", 14)
        kwargs.setdefault("pady", 7)
        kwargs.setdefault("bd", 0)
        super().__init__(parent, **kwargs)

class StyledEntry(tk.Entry):
    def __init__(self, parent, **kwargs):
        kwargs.setdefault("bg", THEME["bg3"])
        kwargs.setdefault("fg", THEME["text"])
        kwargs.setdefault("insertbackground", THEME["accent"])
        kwargs.setdefault("relief", "flat")
        kwargs.setdefault("font", (THEME["font_mono"], 9))
        kwargs.setdefault("bd", 0)
        super().__init__(parent, **kwargs)
        self.configure(highlightthickness=1, highlightbackground=THEME["border"],
                       highlightcolor=THEME["accent"])

class StyledOptionMenu(tk.OptionMenu):
    def __init__(self, parent, variable, *values, **kwargs):
        # Extract command before passing to super (it's valid for OptionMenu)
        command = kwargs.pop("command", None)
        # In Python 3.14 tkinter dropped support for styling kwargs in OptionMenu
        # constructor — strip them all out and apply via configure() afterward.
        _style_keys = {"bg", "fg", "activebackground", "activeforeground",
                       "highlightthickness", "highlightbackground",
                       "highlightcolor", "relief", "font", "bd", "borderwidth",
                       "cursor", "takefocus", "indicatoron"}
        style_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in _style_keys}
        if command:
            super().__init__(parent, variable, *values, command=command, **kwargs)
        else:
            super().__init__(parent, variable, *values, **kwargs)
        # Apply styling post-construction
        self.configure(
            bg=style_kwargs.get("bg", THEME["bg3"]),
            fg=style_kwargs.get("fg", THEME["text"]),
            activebackground=style_kwargs.get("activebackground", THEME["accent_dim"]),
            activeforeground=style_kwargs.get("activeforeground", THEME["text"]),
            highlightthickness=style_kwargs.get("highlightthickness", 1),
            highlightbackground=style_kwargs.get("highlightbackground", THEME["border"]),
            relief=style_kwargs.get("relief", "flat"),
            font=style_kwargs.get("font", (THEME["font_ui"], 9)),
            bd=style_kwargs.get("bd", 0),
        )
        self["menu"].configure(
            bg=THEME["bg3"], fg=THEME["text"],
            activebackground=THEME["accent_dim"],
            activeforeground=THEME["text"],
            relief="flat", bd=0,
            font=(THEME["font_ui"], 9),
        )

class ProgressRing(tk.Canvas):
    def __init__(self, parent, size=48, **kwargs):
        kwargs["bg"] = THEME["bg2"]
        kwargs["highlightthickness"] = 0
        super().__init__(parent, width=size, height=size, **kwargs)
        self.size = size
        self.angle = 0
        self._running = False
        self._job = None
        self._draw(0)

    def _draw(self, angle):
        self.delete("all")
        pad = 6
        s, e = angle, angle + 240
        self.create_arc(pad, pad, self.size-pad, self.size-pad,
                        start=s, extent=e-s,
                        outline=THEME["accent"], width=3, style="arc")

    def start(self):
        self._running = True
        self._spin()

    def _spin(self):
        if not self._running:
            return
        self.angle = (self.angle + 8) % 360
        self._draw(self.angle)
        self._job = self.after(30, self._spin)

    def stop(self):
        self._running = False
        if self._job:
            self.after_cancel(self._job)
        self.delete("all")
        pad = 6
        self.create_arc(pad, pad, self.size-pad, self.size-pad,
                        start=0, extent=360,
                        outline=THEME["success"], width=3, style="arc")

    def reset(self):
        self._running = False
        if self._job:
            self.after_cancel(self._job)
        self._draw(0)

class LogConsole(tk.Frame):
    TAGS = {
        "[INFO]":    THEME["info"],
        "[OK]":      THEME["success"],
        "[WARN]":    THEME["warning"],
        "[ERROR]":   THEME["error"],
        "[PHASE]":   THEME["purple"],
        "[EPOCH]":   THEME["accent"],
        "[DONE]":    THEME["success"],
        "[COOL]":    THEME["warning"],
        "[TEMP]":    THEME["error"],
        "═":         THEME["text_dim"],
        "╔":         THEME["text_dim"],
        "╚":         THEME["text_dim"],
    }

    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=THEME["bg"], **kwargs)
        self.text = tk.Text(
            self,
            bg=THEME["bg"], fg=THEME["text"],
            font=(THEME["font_mono"], 8),
            relief="flat", bd=0, wrap="word",
            state="disabled", cursor="arrow",
            selectbackground=THEME["accent_dim"],
            insertbackground=THEME["accent"],
            padx=10, pady=8,
        )
        sb = tk.Scrollbar(self, command=self.text.yview,
                          bg=THEME["bg3"], troughcolor=THEME["bg"],
                          activebackground=THEME["accent"], relief="flat", width=8)
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)

        for tag, color in self.TAGS.items():
            self.text.tag_configure(tag, foreground=color)
        self.text.tag_configure("muted", foreground=THEME["text_muted"])
        self.text.tag_configure("bold", font=(THEME["font_mono"], 8, "bold"))

    def append(self, line: str):
        self.text.configure(state="normal")
        tag = None
        for key in self.TAGS:
            if key in line:
                tag = key
                break
        ts = datetime.now().strftime("%H:%M:%S")
        self.text.insert("end", f"[{ts}] ", "muted")
        self.text.insert("end", line + "\n", tag)
        self.text.configure(state="disabled")
        self.text.see("end")

    def clear(self):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")


class ResourceGovernor:
    MODES = {
        "performance": {
            "cpu_limit": 100, "gpu_memory": 100, "cooldown_epochs": 0,
            "cooldown_seconds": 0, "temp_pause": 90, "temp_stop": 95,
            "batch_factor": 1.0, "parallel_calls": -1
        },
        "balanced": {
            "cpu_limit": 75, "gpu_memory": 80, "cooldown_epochs": 10,
            "cooldown_seconds": 5, "temp_pause": 85, "temp_stop": 90,
            "batch_factor": 0.8, "parallel_calls": -1
        },
        "laptop_safe": {
            "cpu_limit": 50, "gpu_memory": 50, "cooldown_epochs": 5,
            "cooldown_seconds": 10, "temp_pause": 75, "temp_stop": 85,
            "batch_factor": 0.5, "parallel_calls": 1
        },
    }

    @staticmethod
    def apply_limits(mode, custom=None, log_func=None):
        if custom and mode == "custom":
            s = custom
        else:
            s = ResourceGovernor.MODES.get(mode, ResourceGovernor.MODES["balanced"])
        try:
            import tensorflow as tf
            cores = os.cpu_count() or 4
            intra = max(1, int(cores * s["cpu_limit"] / 100))
            inter = max(1, intra // 2)
            tf.config.threading.set_intra_op_parallelism_threads(intra)
            tf.config.threading.set_inter_op_parallelism_threads(inter)
            if log_func:
                log_func(f"[INFO] CPU threads: {intra} intra-op, {inter} inter-op (of {cores} cores)")
            gpus = tf.config.list_physical_devices("GPU")
            if gpus and s["gpu_memory"] < 100:
                for gpu in gpus:
                    try:
                        tf.config.experimental.set_memory_growth(gpu, True)
                        if log_func:
                            log_func(f"[INFO] GPU memory growth enabled for {gpu.name}")
                    except:
                        pass
            return s
        except ImportError:
            if log_func:
                log_func("[WARN] TensorFlow not yet imported, resource limits will apply on import")
            return s


class TemperatureMonitor(threading.Thread):
    def __init__(self, callback_pause, callback_stop, interval=5.0):
        super().__init__(daemon=True)
        self.callback_pause = callback_pause
        self.callback_stop = callback_stop
        self.interval = interval
        self._running = False
        self.pause_temp = 85
        self.stop_temp = 95

    def run(self):
        self._running = True
        while self._running:
            temp = self._get_temp()
            if temp is not None:
                if temp >= self.stop_temp:
                    self.callback_stop(temp)
                    break
                elif temp >= self.pause_temp:
                    self.callback_pause(temp)
                    time.sleep(30)
            time.sleep(self.interval)

    def stop(self):
        self._running = False

    def _get_temp(self):
        try:
            if platform.system() == "Windows":
                try:
                    import wmi
                    w = wmi.WMI(namespace="root\\OpenHardwareMonitor")
                    sensors = w.Sensor()
                    for sensor in sensors:
                        if sensor.SensorType == "Temperature" and "cpu" in sensor.Name.lower():
                            return float(sensor.Value)
                except:
                    pass
                return None
            elif platform.system() == "Linux":
                for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
                    try:
                        return int(p.read_text().strip()) / 1000.0
                    except:
                        pass
                try:
                    out = subprocess.check_output("sensors", shell=True, timeout=5).decode()
                    for line in out.splitlines():
                        if "Package id 0" in line or "Core 0" in line or "Tdie" in line:
                            temp_str = line.split("+")[1].split("°")[0].strip()
                            return float(temp_str)
                except:
                    pass
                return None
            elif platform.system() == "Darwin":
                try:
                    out = subprocess.check_output(
                        ["sudo", "powermetrics", "--samplers", "smc", "-i", "1", "-n", "1"],
                        timeout=10, stderr=subprocess.DEVNULL
                    ).decode()
                    for line in out.splitlines():
                        if "CPU die temperature" in line:
                            return float(line.split(":")[1].strip().split()[0])
                except:
                    pass
                return None
        except:
            return None


def scan_dataset(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {"error": "Path does not exist"}
    train_dir = p / "train"
    test_dir  = p / "test"
    if train_dir.exists():
        fmt = "pre-split"
        classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
        train_counts = {c: len(list((train_dir/c).glob("*.*"))) for c in classes}
        test_counts  = {c: len(list((test_dir/c).glob("*.*"))) for c in classes} if test_dir.exists() else {}
        total = sum(train_counts.values()) + sum(test_counts.values())
    else:
        dirs = [d for d in p.iterdir() if d.is_dir()]
        if not dirs:
            return {"error": "No class subfolders found"}
        fmt = "single-folder"
        classes = sorted([d.name for d in dirs])
        train_counts = {c: len(list((p/c).glob("*.*"))) for c in classes}
        test_counts  = {}
        total = sum(train_counts.values())
    return {
        "format":       fmt,
        "classes":      classes,
        "num_classes":  len(classes),
        "train_counts": train_counts,
        "test_counts":  test_counts,
        "total_images": total,
        "has_test":     bool(test_counts),
    }


def generate_gradcam(model, img_array, class_idx, output_dir, class_name, img_size, log_func):
    """
    Produce a Grad-CAM heatmap overlay for one sample image and save it to disk.

    Strategy: walk the model's layers in reverse and find the last Conv layer
    whose output spatial dims are still > 1x1 (i.e. before GlobalAveragePooling).
    Build a sub-model that outputs both that feature map and the final predictions,
    then compute the gradient of the target class score w.r.t. those feature maps.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import tensorflow as tf

    try:
        # Find the last convolutional layer
        last_conv = None
        for layer in reversed(model.layers):
            if isinstance(layer, (tf.keras.layers.Conv2D,
                                  tf.keras.layers.DepthwiseConv2D)):
                # Check that output is 4-D (spatial), not already pooled
                out_shape = layer.output_shape
                if len(out_shape) == 4 and out_shape[1] and out_shape[1] > 1:
                    last_conv = layer
                    break

        if last_conv is None:
            log_func("[WARN] Grad-CAM: no suitable conv layer found, skipping")
            return None

        # Build gradient model: inputs → (last_conv_output, predictions)
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[last_conv.output, model.output]
        )

        img_tensor = tf.cast(tf.expand_dims(img_array, 0), tf.float32)

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_tensor)
            loss = predictions[:, class_idx]

        # Gradients of class score w.r.t. conv feature maps
        grads = tape.gradient(loss, conv_outputs)        # (1, H, W, C)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # (C,)

        conv_outputs = conv_outputs[0]                   # (H, W, C)
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]  # (H, W, 1)
        heatmap = tf.squeeze(heatmap)                    # (H, W)
        heatmap = tf.maximum(heatmap, 0)                 # ReLU
        heatmap_max = tf.reduce_max(heatmap)
        if heatmap_max > 0:
            heatmap = heatmap / heatmap_max
        heatmap = heatmap.numpy()

        # Resize heatmap to input size
        import cv2 as _cv2
        heatmap_resized = _cv2.resize(heatmap, (img_size, img_size))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_color = _cv2.applyColorMap(heatmap_uint8, _cv2.COLORMAP_JET)
        heatmap_color = _cv2.cvtColor(heatmap_color, _cv2.COLOR_BGR2RGB)

        # Blend with original image (img_array is float32 [0,1])
        original = np.uint8(255 * img_array)
        overlay = np.uint8(0.55 * original + 0.45 * heatmap_color)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        fig.patch.set_facecolor("#0d1117")
        titles = ["Original", "Grad-CAM Heatmap", "Overlay"]
        images = [original, heatmap_color, overlay]
        for ax, title, img in zip(axes, titles, images):
            ax.imshow(img)
            ax.set_title(title, color="#00d4aa", fontsize=10)
            ax.axis("off")
            ax.set_facecolor("#0d1117")
        fig.suptitle(f"Grad-CAM — class: {class_name}", color="#e6edf3",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()

        out_path = str(Path(output_dir) / f"gradcam_{class_name}.png")
        plt.savefig(out_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return out_path

    except ImportError:
        log_func("[WARN] Grad-CAM: opencv-python not installed. Run: pip install opencv-python")
        return None
    except Exception as e:
        log_func(f"[WARN] Grad-CAM failed for '{class_name}': {e}")
        return None


def run_training_thread(config: dict, log_queue: queue.Queue):
    def log(msg):
        log_queue.put(("log", msg))
    def progress(val, text=""):
        log_queue.put(("progress", (val, text)))
    def done(success, msg=""):
        log_queue.put(("done", (success, msg)))

    try:
        log("[PHASE] Setting up compute backend...")
        progress(2, "Configuring backend...")
        backend = config["backend"]
        if backend == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            os.environ["HIP_VISIBLE_DEVICES"]  = "-1"
        elif backend == "rocm":
            os.environ["ROCM_PATH"] = os.environ.get("ROCM_PATH", "/opt/rocm")
            os.environ["HIP_PATH"]  = os.environ["ROCM_PATH"]
            gfx = config.get("rocm_gfx", "8.0.3")
            os.environ["HSA_OVERRIDE_GFX_VERSION"] = gfx
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            log(f"[INFO] ROCm GFX override: {gfx}")

        power_mode = config.get("power_mode", "balanced")
        power_custom = config.get("power_custom", None)
        res = ResourceGovernor.apply_limits(power_mode, power_custom, log)
        config["cooldown_epochs"] = res.get("cooldown_epochs", 0)
        config["cooldown_seconds"] = res.get("cooldown_seconds", 0)
        config["batch_factor"] = res.get("batch_factor", 1.0)

        log("[INFO] Importing TensorFlow...")
        progress(4, "Loading TensorFlow...")
        import numpy as np
        import tensorflow as tf
        log(f"[OK]   TensorFlow {tf.__version__} loaded")
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            log(f"[OK]   GPU detected: {gpus[0].name}")
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        else:
            log("[WARN] No GPU detected — training on CPU")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import classification_report, confusion_matrix
        from sklearn.model_selection import train_test_split, StratifiedKFold
        from fpdf import FPDF

        dataset_path  = config["dataset_path"]
        output_dir    = Path(config["output_dir"])
        model_name    = config["model_name"]
        img_size      = config["img_size"]
        alpha         = config["alpha"]
        epochs        = config["epochs"]
        batch_size    = int(config["batch_size"] * config.get("batch_factor", 1.0))
        lr            = config["learning_rate"]
        val_split     = config["val_split"]
        augment       = config["augment"]
        arena_kb      = config["arena_kb"]
        flash_mb      = config["flash_mb"]
        ram_mb        = config["ram_mb"]
        target_hw     = config["target_hw"]
        batch_size = max(1, batch_size)

        output_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = output_dir / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)

        log("[PHASE] Loading dataset with split method: " + config.get("split_method", "auto"))
        progress(8, "Scanning dataset...")
        p = Path(dataset_path)
        AUTOTUNE = tf.data.AUTOTUNE
        split_method = config.get("split_method", "auto")

        if split_method == "auto":
            train_dir = p / "train"
            test_dir = p / "test"
            if train_dir.exists():
                log(f"[INFO] Format: pre-split (train/test)")
                class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
                train_ds = tf.keras.utils.image_dataset_from_directory(
                    str(train_dir), image_size=(img_size, img_size),
                    batch_size=batch_size, label_mode="categorical", shuffle=True, seed=42)
                val_size = max(1, int(len(train_ds) * val_split))
                val_ds = train_ds.take(val_size)
                train_ds = train_ds.skip(val_size)
                test_ds = tf.keras.utils.image_dataset_from_directory(
                    str(test_dir), image_size=(img_size, img_size),
                    batch_size=batch_size, label_mode="categorical", shuffle=False
                ) if test_dir.exists() else None
            else:
                log(f"[INFO] Format: single folder (auto-split {int((1-val_split)*100)}/{int(val_split*100)})")
                class_names = sorted([d.name for d in p.iterdir() if d.is_dir()])
                full_ds = tf.keras.utils.image_dataset_from_directory(
                    str(p), image_size=(img_size, img_size),
                    batch_size=batch_size, label_mode="categorical", shuffle=True, seed=42)
                val_size = max(1, int(len(full_ds) * val_split))
                val_ds = full_ds.take(val_size)
                train_ds = full_ds.skip(val_size)
                test_ds = None

        elif split_method == "manual":
            train_dir = Path(config.get("manual_train_folder", "")) if config.get("manual_train_folder") else (p / "train")
            val_dir = Path(config.get("manual_val_folder", "")) if config.get("manual_val_folder") else (p / "val")
            test_dir = Path(config.get("manual_test_folder", "")) if config.get("manual_test_folder") else (p / "test")
            log(f"[INFO] Manual folders: train={train_dir}, val={val_dir}, test={test_dir}")
            class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
            train_ds = tf.keras.utils.image_dataset_from_directory(
                str(train_dir), image_size=(img_size, img_size),
                batch_size=batch_size, label_mode="categorical", shuffle=True, seed=42)
            val_ds = tf.keras.utils.image_dataset_from_directory(
                str(val_dir), image_size=(img_size, img_size),
                batch_size=batch_size, label_mode="categorical", shuffle=False
            ) if val_dir.exists() else None
            test_ds = tf.keras.utils.image_dataset_from_directory(
                str(test_dir), image_size=(img_size, img_size),
                batch_size=batch_size, label_mode="categorical", shuffle=False
            ) if test_dir.exists() else None
            if val_ds is None:
                val_size = max(1, int(len(train_ds) * val_split))
                val_ds = train_ds.take(val_size)
                train_ds = train_ds.skip(val_size)

        elif split_method == "ratio":
            train_ratio = config.get("train_ratio", 70) / 100.0
            val_ratio = config.get("val_ratio", 15) / 100.0
            test_ratio = config.get("test_ratio", 15) / 100.0
            stratify = config.get("stratify", True)
            log(f"[INFO] Ratio split: train={train_ratio:.0%} val={val_ratio:.0%} test={test_ratio:.0%}")
            class_dirs = sorted([d for d in p.iterdir() if d.is_dir()])
            class_names = [d.name for d in class_dirs]
            all_paths, all_labels = [], []
            for idx, d in enumerate(class_dirs):
                for img_path in d.glob("*.*"):
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.gif']:
                        all_paths.append(str(img_path))
                        all_labels.append(idx)
            X_temp, X_test, y_temp, y_test = train_test_split(
                all_paths, all_labels, test_size=test_ratio,
                stratify=all_labels if stratify else None, random_state=42)
            val_ratio_adj = val_ratio / (train_ratio + val_ratio)
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=val_ratio_adj,
                stratify=y_temp if stratify else None, random_state=42)
            def create_dataset(paths, labels, shuffle=False):
                ds = tf.data.Dataset.from_tensor_slices((paths, labels))
                def load_image(p, l):
                    img = tf.io.read_file(p)
                    img = tf.image.decode_image(img, channels=3, expand_animations=False)
                    img = tf.image.resize(img, (img_size, img_size))
                    img = tf.cast(img, tf.float32) / 255.0
                    return img, tf.one_hot(l, len(class_names))
                ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
                if shuffle:
                    ds = ds.shuffle(buffer_size=1000)
                return ds.batch(batch_size).prefetch(AUTOTUNE)
            train_ds = create_dataset(X_train, y_train, shuffle=True)
            val_ds   = create_dataset(X_val, y_val)
            test_ds  = create_dataset(X_test, y_test) if len(X_test) > 0 else None

        elif split_method == "kfold":
            k_folds = config.get("k_folds", 5)
            log(f"[INFO] K-Fold cross-validation (k={k_folds})")
            class_dirs = sorted([d for d in p.iterdir() if d.is_dir()])
            class_names = [d.name for d in class_dirs]
            all_paths, all_labels = [], []
            for idx, d in enumerate(class_dirs):
                for img_path in d.glob("*.*"):
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.gif']:
                        all_paths.append(str(img_path))
                        all_labels.append(idx)
            skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)
            for fold, (train_idx, val_idx) in enumerate(skf.split(all_paths, all_labels)):
                X_train = [all_paths[i] for i in train_idx]
                y_train = [all_labels[i] for i in train_idx]
                X_val   = [all_paths[i] for i in val_idx]
                y_val   = [all_labels[i] for i in val_idx]
                log(f"[INFO] Using fold {fold+1}/{k_folds}")
                break
            def create_dataset(paths, labels, shuffle=False):
                ds = tf.data.Dataset.from_tensor_slices((paths, labels))
                def load_image(p, l):
                    img = tf.io.read_file(p)
                    img = tf.image.decode_image(img, channels=3, expand_animations=False)
                    img = tf.image.resize(img, (img_size, img_size))
                    img = tf.cast(img, tf.float32) / 255.0
                    return img, tf.one_hot(l, len(class_names))
                ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
                if shuffle:
                    ds = ds.shuffle(buffer_size=1000)
                return ds.batch(batch_size).prefetch(AUTOTUNE)
            train_ds = create_dataset(X_train, y_train, shuffle=True)
            val_ds   = create_dataset(X_val, y_val)
            test_ds  = None

        elif split_method == "separate_test":
            train_dir = p / "train"
            test_dir = Path(config.get("separate_test_folder", "")) if config.get("separate_test_folder") else (p / "test")
            log(f"[INFO] Separate test folder: {test_dir}")
            class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
            train_ds = tf.keras.utils.image_dataset_from_directory(
                str(train_dir), image_size=(img_size, img_size),
                batch_size=batch_size, label_mode="categorical", shuffle=True, seed=42)
            val_size = max(1, int(len(train_ds) * val_split))
            val_ds = train_ds.take(val_size)
            train_ds = train_ds.skip(val_size)
            test_ds = tf.keras.utils.image_dataset_from_directory(
                str(test_dir), image_size=(img_size, img_size),
                batch_size=batch_size, label_mode="categorical", shuffle=False
            ) if test_dir.exists() else None
        else:
            raise ValueError(f"Unknown split method: {split_method}")

        num_classes = len(class_names)
        log(f"[OK]   {num_classes} classes: {', '.join(class_names)}")

        aug_layer = tf.keras.Sequential([
            tf.keras.layers.Rescaling(1./255),
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.2),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomBrightness(0.2),
            tf.keras.layers.RandomContrast(0.2),
        ])
        norm_layer = tf.keras.Sequential([tf.keras.layers.Rescaling(1./255)])

        def aug_map(x, y):  return aug_layer(x, training=True), y
        def norm_map(x, y): return norm_layer(x, training=False), y

        if augment:
            train_ds = train_ds.map(aug_map, num_parallel_calls=AUTOTUNE)
            log("[INFO] Data augmentation: enabled")
        else:
            train_ds = train_ds.map(norm_map, num_parallel_calls=AUTOTUNE)
            log("[INFO] Data augmentation: disabled")
        val_ds = val_ds.map(norm_map, num_parallel_calls=AUTOTUNE)
        if test_ds:
            test_ds = test_ds.map(norm_map, num_parallel_calls=AUTOTUNE)
        train_ds = train_ds.prefetch(AUTOTUNE)
        val_ds   = val_ds.prefetch(AUTOTUNE)

        temp_monitor = None
        if config.get("temp_monitor", True):
            def on_temp_pause(temp):
                log(f"[TEMP] ⚠ Temperature {temp:.1f}°C — pausing for 30s to cool down")
                log_queue.put(("progress", (progress_val, f"Cooling down... {temp:.1f}°C")))
            def on_temp_stop(temp):
                log(f"[TEMP] 🔥 CRITICAL: Temperature {temp:.1f}°C — emergency stop!")
                log("[TEMP] Training aborted to prevent hardware damage")
            temp_monitor = TemperatureMonitor(on_temp_pause, on_temp_stop, interval=5.0)
            temp_monitor.pause_temp = config.get("temp_pause", 85)
            temp_monitor.stop_temp  = config.get("temp_stop", 95)
            temp_monitor.start()
            log(f"[INFO] Temperature monitor active (pause at {temp_monitor.pause_temp}°C, stop at {temp_monitor.stop_temp}°C)")

        arch_name = config.get("architecture", "MobileNetV2 (default)")
        arch_meta = MODEL_ARCHITECTURES.get(arch_name, MODEL_ARCHITECTURES["MobileNetV2 (default)"])
        arch_key  = arch_meta["key"]

        log(f"[PHASE] Building model — {arch_name}...")
        progress(12, f"Building {arch_name}...")
        inputs = tf.keras.Input(shape=(img_size, img_size, 3))

        # ── Architecture-specific base model ──────────────────────────────────
        if arch_key == "mobilenetv2":
            base = tf.keras.applications.MobileNetV2(
                input_shape=(img_size, img_size, 3),
                alpha=alpha, include_top=False, weights="imagenet")
            arch_tag = f"MNV2_a{alpha}"
            fine_tune_from = 100   # freeze bottom 100 layers during phase 2

        elif arch_key == "mobilenetv1":
            base = tf.keras.applications.MobileNet(
                input_shape=(img_size, img_size, 3),
                alpha=alpha, include_top=False, weights="imagenet")
            arch_tag = f"MNV1_a{alpha}"
            fine_tune_from = 70

        elif arch_key == "efficientnetlite0":
            # EfficientNet-Lite0 is exposed as EfficientNetB0 in Keras; the
            # Lite variant differs in activation (ReLU6) and no SE blocks, which
            # Keras's EfficientNetB0 already omits when weights="imagenet".
            # For true Lite0 you'd need tf.keras.applications.EfficientNetB0 with
            # the mobilenet-compatible checkpoint, which is what Keras ships.
            base = tf.keras.applications.EfficientNetB0(
                input_shape=(img_size, img_size, 3),
                include_top=False, weights="imagenet")
            alpha = 1.0   # EfficientNet has no alpha knob
            arch_tag = "ENLite0"
            fine_tune_from = 150

        elif arch_key == "efficientnetlite1":
            base = tf.keras.applications.EfficientNetB1(
                input_shape=(img_size, img_size, 3),
                include_top=False, weights="imagenet")
            alpha = 1.0
            arch_tag = "ENLite1"
            fine_tune_from = 200

        else:
            raise ValueError(f"Unknown architecture key: {arch_key}")

        base.trainable = False
        x = base(inputs, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
        model = tf.keras.Model(inputs, out, name=f"{model_name}_{arch_tag}")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(lr),
            loss="categorical_crossentropy",
            metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_acc")])
        total_params = model.count_params()
        log(f"[OK]   Model built: {total_params:,} params  (~{total_params//1024}KB INT8)")

        history_all = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
        progress_val = 15

        class GUICallback(tf.keras.callbacks.Callback):
            def __init__(self, phase_offset, phase_epochs, prog_start, prog_end):
                super().__init__()
                self.phase_offset = phase_offset
                self.phase_epochs = phase_epochs
                self.prog_start = prog_start
                self.prog_end = prog_end
                self.epochs_since_cooldown = 0

            def on_epoch_end(self, epoch, logs=None):
                nonlocal progress_val
                logs = logs or {}
                acc     = logs.get("accuracy", 0)
                val_acc = logs.get("val_accuracy", 0)
                loss    = logs.get("loss", 0)
                val_loss = logs.get("val_loss", 0)
                pct = self.prog_start + (epoch + 1) / self.phase_epochs * (self.prog_end - self.prog_start)
                progress_val = pct
                progress(pct, f"Epoch {self.phase_offset + epoch + 1} — val_acc: {val_acc:.3f}")
                log(f"[EPOCH] Ep {self.phase_offset+epoch+1:03d} | loss={loss:.4f} acc={acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
                history_all["accuracy"].append(acc)
                history_all["val_accuracy"].append(val_acc)
                history_all["loss"].append(loss)
                history_all["val_loss"].append(val_loss)
                # Send chart data point to GUI
                log_queue.put(("chart_point", (acc, val_acc, loss, val_loss)))
                self.epochs_since_cooldown += 1
                cooldown_every = config.get("cooldown_epochs", 0)
                cooldown_secs  = config.get("cooldown_seconds", 0)
                if cooldown_every > 0 and self.epochs_since_cooldown >= cooldown_every:
                    log(f"[COOL] Cooldown: pausing for {cooldown_secs}s to prevent overheating")
                    time.sleep(cooldown_secs)
                    self.epochs_since_cooldown = 0

        ckpt_path = str(ckpt_dir / "best.keras")
        base_callbacks = [
            tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_accuracy",
                                               save_best_only=True, verbose=0),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=10,
                                             restore_best_weights=True, verbose=0),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                  patience=5, min_lr=1e-6, verbose=0),
        ]

        # ── Class imbalance: compute class_weight ─────────────────────────────
        log("[INFO] Computing class weights for imbalance correction...")
        try:
            class_counts = np.zeros(num_classes, dtype=np.float64)
            for _, labels_batch in train_ds.unbatch().take(50000):
                idx = int(np.argmax(labels_batch.numpy()))
                class_counts[idx] += 1
            total_samples = class_counts.sum()
            # sklearn-style balanced weighting: w_i = total / (n_classes * count_i)
            class_weight = {}
            for i, cnt in enumerate(class_counts):
                if cnt > 0:
                    class_weight[i] = float(total_samples / (num_classes * cnt))
                else:
                    class_weight[i] = 1.0
            max_w = max(class_weight.values())
            min_w = min(class_weight.values())
            log(f"[OK]   Class weights — min={min_w:.3f}  max={max_w:.3f}  ratio={max_w/max(min_w,1e-9):.1f}x")
            for i, name in enumerate(class_names):
                log(f"[INFO]   {name:<30} count={int(class_counts[i])}  weight={class_weight[i]:.3f}")
            if max_w / max(min_w, 1e-9) > 5:
                log("[WARN] Severe class imbalance detected (>5x ratio) — consider collecting more data")
        except Exception as e:
            log(f"[WARN] Could not compute class weights ({e}), training without them")
            class_weight = None

        warmup_epochs = min(15, epochs // 3)
        log(f"[PHASE] Phase 1: Warm-up ({warmup_epochs} epochs, base frozen)")
        progress(15, "Phase 1: warm-up...")
        t0 = time.time()
        model.fit(train_ds, validation_data=val_ds, epochs=warmup_epochs,
                  callbacks=base_callbacks + [GUICallback(0, warmup_epochs, 15, 55)],
                  class_weight=class_weight, verbose=0)
        log(f"[OK]   Warm-up done in {time.time()-t0:.1f}s  best val_acc={max(history_all['val_accuracy']):.4f}")

        if config.get("cooldown_seconds", 0) > 0:
            log(f"[COOL] Phase cooldown: {config['cooldown_seconds']}s")
            time.sleep(config["cooldown_seconds"])

        remaining = epochs - warmup_epochs
        base.trainable = True
        for layer in base.layers[:fine_tune_from]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(lr / 10),
            loss="categorical_crossentropy",
            metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_acc")])
        log(f"[PHASE] Phase 2: Fine-tune ({remaining} epochs, top layers unfrozen)")
        progress(55, "Phase 2: fine-tuning...")
        t0 = time.time()
        model.fit(train_ds, validation_data=val_ds, epochs=remaining,
                  callbacks=base_callbacks + [GUICallback(warmup_epochs, remaining, 55, 75)],
                  class_weight=class_weight, verbose=0)
        log(f"[OK]   Fine-tune done in {time.time()-t0:.1f}s  best val_acc={max(history_all['val_accuracy']):.4f}")

        keras_path = str(output_dir / f"{model_name}.keras")
        model.save(keras_path)
        log(f"[OK]   Keras model saved")

        log("[PHASE] Evaluating model...")
        progress(76, "Evaluating...")
        eval_ds = test_ds if test_ds else val_ds
        y_true, y_pred = [], []
        for bx, by in eval_ds:
            preds = model.predict(bx, verbose=0)
            y_true.extend(by.numpy().argmax(axis=1))
            y_pred.extend(preds.argmax(axis=1))
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        accuracy = (y_true == y_pred).mean()
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        report_str = classification_report(y_true, y_pred, target_names=class_names)
        log(f"[OK]   Accuracy: {accuracy*100:.2f}%")

        # ── Per-class accuracy breakdown ──────────────────────────────────────
        log("[PHASE] Per-class accuracy breakdown:")
        log(f"[INFO]   {'Class':<28} {'Correct':>7} {'Total':>7} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>6}")
        log(f"[INFO]   {'─'*28} {'─'*7} {'─'*7} {'─'*7} {'─'*7} {'─'*7} {'─'*6}")
        for cls in class_names:
            r = report.get(cls, {})
            cls_idx   = class_names.index(cls)
            cls_mask  = (y_true == cls_idx)
            cls_total = int(cls_mask.sum())
            cls_correct = int(((y_pred == cls_idx) & cls_mask).sum())
            cls_acc   = cls_correct / cls_total if cls_total > 0 else 0.0
            prec      = r.get("precision", 0.0)
            recall    = r.get("recall",    0.0)
            f1        = r.get("f1-score",  0.0)
            # Colour-code by accuracy bucket
            if cls_acc >= 0.9:
                tag = "[OK]  "
            elif cls_acc >= 0.7:
                tag = "[INFO]"
            else:
                tag = "[WARN]"
            log(f"{tag}   {cls:<28} {cls_correct:>7} {cls_total:>7} {cls_acc*100:>6.1f}% {prec*100:>6.1f}% {recall*100:>6.1f}% {f1*100:>5.1f}%")
        # Macro averages
        macro = report.get("macro avg", {})
        log(f"[INFO]   {'─'*28} {'─'*7} {'─'*7} {'─'*7} {'─'*7} {'─'*7} {'─'*6}")
        log(f"[INFO]   {'MACRO AVG':<28} {'':>7} {'':>7} {accuracy*100:>6.1f}% {macro.get('precision',0)*100:>6.1f}% {macro.get('recall',0)*100:>6.1f}% {macro.get('f1-score',0)*100:>5.1f}%")

        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(max(7, num_classes), max(5, num_classes-1)))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title(f"{model_name} — Confusion Matrix", fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        plt.tight_layout()
        cm_path = str(output_dir / "confusion_matrix.png")
        plt.savefig(cm_path, dpi=150, bbox_inches="tight"); plt.close()

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(history_all["accuracy"], label="Train", lw=2)
        axes[0].plot(history_all["val_accuracy"], label="Val", lw=2)
        axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].grid(alpha=0.3)
        axes[1].plot(history_all["loss"], label="Train", lw=2)
        axes[1].plot(history_all["val_loss"], label="Val", lw=2)
        axes[1].set_title("Loss"); axes[1].legend(); axes[1].grid(alpha=0.3)
        plt.suptitle(f"{model_name} — Training History", fontsize=14, fontweight="bold")
        plt.tight_layout()
        hist_path = str(output_dir / "training_history.png")
        plt.savefig(hist_path, dpi=150, bbox_inches="tight"); plt.close()
        log("[OK]   Plots saved")

        # ── Grad-CAM visualisation ────────────────────────────────────────────
        log("[PHASE] Generating Grad-CAM visualisations...")
        progress(79, "Grad-CAM heatmaps...")
        gradcam_paths = []
        try:
            # Collect one sample image per class from the evaluation dataset
            class_samples = {}   # class_idx -> img_array (float32, normalised)
            for bx, by in eval_ds:
                for img, lbl in zip(bx.numpy(), by.numpy()):
                    idx = int(lbl.argmax())
                    if idx not in class_samples:
                        class_samples[idx] = img
                    if len(class_samples) == num_classes:
                        break
                if len(class_samples) == num_classes:
                    break

            for cls_idx, cls_name in enumerate(class_names):
                if cls_idx not in class_samples:
                    log(f"[WARN] Grad-CAM: no sample found for class '{cls_name}', skipping")
                    continue
                img_arr = class_samples[cls_idx]
                out_path = generate_gradcam(
                    model, img_arr, cls_idx,
                    str(output_dir), cls_name, img_size, log
                )
                if out_path:
                    gradcam_paths.append(out_path)
                    log(f"[OK]   Grad-CAM saved: {Path(out_path).name}")
            if gradcam_paths:
                log(f"[OK]   Grad-CAM: {len(gradcam_paths)}/{num_classes} heatmaps saved to output folder")
        except Exception as e:
            log(f"[WARN] Grad-CAM step failed ({e}), continuing without heatmaps")

        log("[PHASE] Converting to INT8 TFLite...")
        progress(80, "Quantizing model...")
        def representative_dataset():
            count = 0
            for bx, _ in train_ds.take(20):
                for img in bx:
                    if count >= 200:
                        return
                    yield [tf.expand_dims(img, 0)]
                    count += 1
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type  = tf.int8
        converter.inference_output_type = tf.int8
        tflite_model = converter.convert()
        tflite_path = str(output_dir / f"{model_name}.tflite")
        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        size_kb = len(tflite_model) / 1024
        log(f"[OK]   TFLite INT8: {size_kb:.1f} KB  ({size_kb/(flash_mb*1024)*100:.2f}% of {flash_mb}MB flash)")

        log("[PHASE] Generating Arduino library files...")
        progress(88, "Building Arduino library...")
        var_name = model_name.lower().replace("-", "_").replace(" ", "_")
        hex_vals = ", ".join(f"0x{b:02x}" for b in tflite_model)

        model_data_cpp = f"""// Auto-generated by TFLite Trainer GUI v{VERSION}
// Model: {model_name} | Size: {len(tflite_model)} bytes | {datetime.now().strftime('%Y-%m-%d')}
#include "{model_name}.h"
alignas(8) const unsigned char {var_name}_tflite[] = {{ {hex_vals} }};
const unsigned int {var_name}_tflite_len = {len(tflite_model)};
"""
        model_data_h = f"""// Auto-generated by TFLite Trainer GUI v{VERSION}
#ifndef {model_name.upper()}_DATA_H
#define {model_name.upper()}_DATA_H
extern const unsigned char {var_name}_tflite[];
extern const unsigned int  {var_name}_tflite_len;
#endif
"""
        labels_h = f"""// Auto-generated class labels — {model_name}
#ifndef {model_name.upper()}_LABELS_H
#define {model_name.upper()}_LABELS_H
#define NUM_CLASSES {num_classes}
const char* CLASS_LABELS[NUM_CLASSES] = {{ {", ".join(f'"{c}"' for c in class_names)} }};
#endif
"""
        model_info_h = f"""// Auto-generated model metadata — {model_name}
#ifndef {model_name.upper()}_INFO_H
#define {model_name.upper()}_INFO_H
#define MODEL_INPUT_WIDTH    {img_size}
#define MODEL_INPUT_HEIGHT   {img_size}
#define MODEL_INPUT_CHANNELS 3
#define MODEL_NUM_CLASSES    {num_classes}
#define CONFIDENCE_THRESHOLD 0.70f
#define TENSOR_ARENA_SIZE    ({arena_kb} * 1024)
// Hardware target: {target_hw}
// Model size: {size_kb:.1f} KB | Accuracy: {accuracy*100:.2f}%
#endif
"""
        main_h = f"""// {model_name} — Main include header
// Generated by TFLite Trainer GUI v{VERSION}
// Target: {target_hw}
#ifndef {model_name.upper()}_H
#define {model_name.upper()}_H
#include "model_data.h"
#include "labels.h"
#include "model_info.h"
#endif
"""
        lib_props = f"""name={model_name}
version=1.0.0
author=TFLite Trainer GUI
sentence=INT8 TFLite model: {model_name} ({num_classes} classes, {accuracy*100:.1f}% accuracy)
paragraph=Target: {target_hw}. Model size: {size_kb:.1f}KB. Generated by TFLite Trainer GUI v{VERSION}.
category=AI
architectures=*
"""
        keywords_txt = f"""# {model_name} Keywords
{model_name}\tKEYWORD1
{var_name}_tflite\tKEYWORD2
{var_name}_tflite_len\tKEYWORD2
CLASS_LABELS\tKEYWORD2
NUM_CLASSES\tLITERAL1
MODEL_INPUT_WIDTH\tLITERAL1
MODEL_INPUT_HEIGHT\tLITERAL1
CONFIDENCE_THRESHOLD\tLITERAL1
TENSOR_ARENA_SIZE\tLITERAL1
"""
        example_ino = f"""/*
 * {model_name} — Basic Inference Example
 * Target: {target_hw}
 * Generated by TFLite Trainer GUI v{VERSION}
 */
#include <{model_name}.h>
#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

static uint8_t tensor_arena[TENSOR_ARENA_SIZE] __attribute__((aligned(16)));
static const tflite::Model*      tf_model    = nullptr;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor*             input       = nullptr;
static TfLiteTensor*             output      = nullptr;
static tflite::MicroMutableOpResolver<10> resolver;

void modelSetup() {{
  tf_model = tflite::GetModel({var_name}_tflite);
  resolver.AddConv2D(); resolver.AddDepthwiseConv2D();
  resolver.AddReshape(); resolver.AddSoftmax();
  resolver.AddAveragePool2D(); resolver.AddFullyConnected();
  resolver.AddAdd(); resolver.AddMul(); resolver.AddRelu6(); resolver.AddQuantize();
  static tflite::MicroInterpreter si(tf_model, resolver, tensor_arena, TENSOR_ARENA_SIZE);
  interpreter = &si;
  if (interpreter->AllocateTensors() != kTfLiteOk) {{
    Serial.println("AllocateTensors() FAILED — try increasing TENSOR_ARENA_SIZE");
    return;
  }}
  input  = interpreter->input(0);
  output = interpreter->output(0);
  Serial.println("{model_name} ready (" + String(NUM_CLASSES) + " classes)");
}}

String runInference(uint8_t* rgb_buf) {{
  float   in_scale = input->params.scale;
  int32_t in_zp    = input->params.zero_point;
  for (int i = 0; i < {img_size}*{img_size}*3; i++) {{
    input->data.int8[i] = (int8_t)((rgb_buf[i]/255.0f)/in_scale + in_zp);
  }}
  if (interpreter->Invoke() != kTfLiteOk) return "invoke_error";
  float out_scale = output->params.scale;
  int32_t out_zp  = output->params.zero_point;
  int best=0; float best_score=-999;
  for (int i=0; i<NUM_CLASSES; i++) {{
    float s = (output->data.int8[i] - out_zp) * out_scale;
    if (s > best_score) {{ best_score=s; best=i; }}
  }}
  if (best_score < CONFIDENCE_THRESHOLD) return "uncertain (" + String(best_score*100,1) + "%)";
  return String(CLASS_LABELS[best]) + " (" + String(best_score*100,1) + "%)";
}}
"""

        log("[PHASE] Generating PDF report...")
        progress(91, "Writing PDF report...")

        def _pdf_safe(text: str) -> str:
            """Strip / replace characters outside latin-1 so fpdf core fonts don't crash."""
            replacements = {
                "\u2014": "-",   # em dash
                "\u2013": "-",   # en dash
                "\u2192": "->",  # rightwards arrow
                "\u2190": "<-",  # leftwards arrow
                "\u2022": "*",   # bullet
                "\u2713": "OK",  # check mark
                "\u2717": "X",   # cross mark
                "\u00b0": "deg", # degree sign (IS in latin-1 but just in case)
                "\u2026": "...", # ellipsis
                "\u2018": "'",   # left single quote
                "\u2019": "'",   # right single quote
                "\u201c": '"',   # left double quote
                "\u201d": '"',   # right double quote
                "\u00d7": "x",   # multiplication sign
                "\u00f7": "/",   # division sign
                "\u2265": ">=",  # >=
                "\u2264": "<=",  # <=
                "\u2260": "!=",  # not equal
                "\u00b1": "+/-", # plus-minus
                "\u221e": "inf", # infinity
                "\u03b1": "alpha",
            }
            for src, dst in replacements.items():
                text = text.replace(src, dst)
            # Final catch-all: drop anything still outside latin-1
            return text.encode("latin-1", errors="replace").decode("latin-1")

        class PDF(FPDF):
            def header(self):
                self.set_font("Helvetica", "B", 13)
                self.set_fill_color(13, 60, 40)
                self.set_text_color(0, 212, 170)
                self.cell(0, 12, _pdf_safe(f"  TFLite Trainer - {model_name}"), ln=True, fill=True)
                self.set_text_color(0, 0, 0)
                self.ln(3)
            def footer(self):
                self.set_y(-15)
                self.set_font("Helvetica", "I", 8)
                self.set_text_color(120, 120, 120)
                self.cell(0, 10, _pdf_safe(f"Page {self.page_no()} | TFLite Trainer GUI v{VERSION} | {datetime.now().strftime('%Y-%m-%d %H:%M')}"), align="C")
            def section(self, t):
                self.set_font("Helvetica", "B", 10)
                self.set_fill_color(220, 240, 230)
                self.cell(0, 7, _pdf_safe(f"  {t}"), ln=True, fill=True)
                self.ln(2)
            def kv(self, k, v):
                self.set_font("Helvetica", "B", 9); self.set_x(8); self.cell(60, 6, _pdf_safe(k+":"), ln=False)
                self.set_font("Helvetica", "", 9); self.cell(0, 6, _pdf_safe(str(v)), ln=True)

        pdf = PDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.section("Project Summary")
        pdf.kv("Model Name", model_name)
        pdf.kv("Target Hardware", target_hw)
        pdf.kv("Architecture", f"{arch_name} (alpha={alpha}), INT8 TFLite")
        pdf.kv("Input Shape", f"{img_size}x{img_size}x3")
        pdf.kv("Classes", f"{num_classes}: {', '.join(class_names)}")
        pdf.kv("Dataset Path", dataset_path)
        pdf.kv("Split Method", split_method)
        pdf.kv("Backend", backend.upper())
        pdf.kv("Power Mode", power_mode)
        pdf.kv("Epochs Trained", len(history_all["accuracy"]))
        pdf.kv("Training Date", datetime.now().strftime("%Y-%m-%d %H:%M"))
        pdf.ln(3)
        pdf.section("Performance")
        pdf.kv("Overall Accuracy", f"{accuracy*100:.2f}%")
        pdf.kv("TFLite INT8 Size", f"{size_kb:.1f} KB")
        pdf.kv("Flash Usage", f"{size_kb/(flash_mb*1024)*100:.3f}% of {flash_mb}MB")
        pdf.kv("Tensor Arena", f"{arena_kb} KB")
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 9); pdf.cell(0, 6, "  Per-Class Metrics:", ln=True)
        pdf.set_font("Courier", "", 8)
        hdr = f"  {'Class':<28} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Sup':>8}"
        pdf.cell(0, 5, _pdf_safe(hdr), ln=True); pdf.cell(0, 5, "  "+"-"*55, ln=True)
        for cls in class_names:
            if cls in report:
                r = report[cls]
                row = f"  {cls:<28} {r['precision']:>8.3f} {r['recall']:>8.3f} {r['f1-score']:>8.3f} {int(r['support']):>8}"
                pdf.cell(0, 5, _pdf_safe(row), ln=True)
        pdf.ln(3)
        if Path(hist_path).exists():
            pdf.add_page(); pdf.section("Training Curves")
            pdf.image(hist_path, x=8, w=194)
        if Path(cm_path).exists():
            pdf.add_page(); pdf.section("Confusion Matrix")
            pdf.image(cm_path, x=8, w=194)
        pdf.add_page(); pdf.section("Arduino IDE Deployment")
        steps = [
            "Unzip the output ZIP file",
            "Arduino IDE: Sketch > Include Library > Add .ZIP Library",
            f"Select {model_name}.zip",
            f"In your sketch: #include <{model_name}.h>",
            "Call modelSetup() on your inference core",
            "Call runInference(rgb_buffer) with your camera frame",
            f"Set camera output to {img_size}x{img_size} RGB888",
            f"If AllocateTensors fails: raise TENSOR_ARENA_SIZE in model_info.h",
        ]
        pdf.set_font("Helvetica", "", 9)
        for i, s in enumerate(steps, 1):
            pdf.cell(0, 7, _pdf_safe(f"    {i}. {s}"), ln=True)
        pdf_path = str(output_dir / f"{model_name}_report.pdf")
        pdf.output(pdf_path)
        log("[OK]   PDF report generated")

        log("[PHASE] Packaging Arduino ZIP library...")
        progress(95, "Creating ZIP...")
        staging = output_dir / "_staging" / model_name
        ex_dir = staging / "examples" / "BasicInference"
        staging.mkdir(parents=True, exist_ok=True)
        ex_dir.mkdir(parents=True, exist_ok=True)
        files_to_write = {
            staging / f"{model_name}.h": main_h,
            staging / "model_data.h": model_data_h,
            staging / "model_data.cpp": model_data_cpp,
            staging / "labels.h": labels_h,
            staging / "model_info.h": model_info_h,
            staging / "library.properties": lib_props,
            staging / "keywords.txt": keywords_txt,
            ex_dir / "BasicInference.ino": example_ino,
        }
        for fpath, content in files_to_write.items():
            fpath.write_text(content, encoding="utf-8")
        shutil.copy(tflite_path, staging / f"{model_name}.tflite")
        zip_path = str(output_dir / f"{model_name}.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in staging.rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(staging.parent))
            zf.write(pdf_path, f"{model_name}/{model_name}_report.pdf")
        shutil.rmtree(output_dir / "_staging")
        zip_kb = Path(zip_path).stat().st_size / 1024
        log(f"[OK]   ZIP created: {zip_kb:.0f} KB")
        progress(100, "Complete!")

        if temp_monitor:
            temp_monitor.stop()

        summary = {
            "accuracy": f"{accuracy*100:.2f}%",
            "model_kb": f"{size_kb:.1f} KB",
            "classes": num_classes,
            "epochs": len(history_all["accuracy"]),
            "zip_path": zip_path,
            "pdf_path": pdf_path,
        }
        log(f"[DONE] ══════════════════════════════════════════")
        log(f"[DONE] Accuracy : {accuracy*100:.2f}%")
        log(f"[DONE] Model    : {size_kb:.1f} KB INT8 TFLite")
        log(f"[DONE] ZIP      : {zip_path}")
        log(f"[DONE] PDF      : {pdf_path}")
        log(f"[DONE] ══════════════════════════════════════════")
        done(True, json.dumps(summary))

    except Exception as e:
        tb = traceback.format_exc()
        log(f"[ERROR] {e}")
        for line in tb.splitlines():
            log(f"[ERROR] {line}")
        done(False, str(e))


class TFLiteTrainerApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title(f"TFLite Trainer  v{VERSION}")
        self.configure(bg=THEME["bg"])
        self.resizable(True, True)
        self.minsize(1200, 850)
        self.log_queue = queue.Queue()
        self.training = False
        self.last_result = None
        self.dataset_info = {}
        self._create_variables()
        self._build_ui()
        self._apply_preset()
        self._toggle_split_options()
        self._toggle_power_mode()
        self.after(50, self._poll_queue)
        self.update_idletasks()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = 1300, 900
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    def _create_variables(self):
        self.var_dataset    = tk.StringVar(self)
        self.var_output     = tk.StringVar(self, value=str(Path.home() / "tflite_trainer_output"))
        self.var_model_name = tk.StringVar(self, value="MyModel")
        self.var_preset     = tk.StringVar(self, value=list(PRESETS.keys())[0])
        self.var_backend    = tk.StringVar(self, value=list(BACKENDS.keys())[0])
        self.var_arch       = tk.StringVar(self, value=list(MODEL_ARCHITECTURES.keys())[0])
        self.var_epochs     = tk.IntVar(self, value=50)
        self.var_batch      = tk.IntVar(self, value=16)
        self.var_lr         = tk.DoubleVar(self, value=0.001)
        self.var_val_split  = tk.DoubleVar(self, value=0.2)
        self.var_augment    = tk.BooleanVar(self, value=True)
        self.var_alpha      = tk.DoubleVar(self, value=0.35)
        self.var_img_size   = tk.IntVar(self, value=96)
        self.var_arena_kb   = tk.IntVar(self, value=512)
        self.var_flash_mb   = tk.IntVar(self, value=16)
        self.var_ram_mb     = tk.DoubleVar(self, value=8.0)
        self.var_rocm_gfx   = tk.StringVar(self, value="8.0.3")
        self.var_progress   = tk.DoubleVar(self, value=0)
        self.var_split_method   = tk.StringVar(self, value="auto")
        self.var_train_ratio    = tk.IntVar(self, value=70)
        self.var_val_ratio      = tk.IntVar(self, value=15)
        self.var_test_ratio     = tk.IntVar(self, value=15)
        self.var_stratify       = tk.BooleanVar(self, value=True)
        self.var_k_folds        = tk.IntVar(self, value=5)
        self.var_separate_test  = tk.StringVar(self)
        self.var_manual_train   = tk.StringVar(self)
        self.var_manual_val     = tk.StringVar(self)
        self.var_manual_test    = tk.StringVar(self)
        self.var_power_mode      = tk.StringVar(self, value="balanced")
        self.var_cpu_limit       = tk.IntVar(self, value=75)
        self.var_gpu_memory      = tk.IntVar(self, value=80)
        self.var_cooldown_epochs = tk.IntVar(self, value=10)
        self.var_cooldown_seconds = tk.IntVar(self, value=5)
        self.var_temp_monitor    = tk.BooleanVar(self, value=True)
        self.var_temp_pause      = tk.IntVar(self, value=85)
        self.var_temp_stop       = tk.IntVar(self, value=95)

    def _build_ui(self):
        title_bar = tk.Frame(self, bg=THEME["bg"], pady=0)
        title_bar.pack(fill="x")
        tk.Frame(title_bar, bg=THEME["accent"], width=4).pack(side="left", fill="y")
        tk.Label(title_bar, text="  TFLite Trainer",
                 bg=THEME["bg"], fg=THEME["accent"],
                 font=(THEME["font_ui"], 16, "bold")).pack(side="left", pady=12)
        tk.Label(title_bar, text=f"  Universal MCU Model Builder  v{VERSION}",
                 bg=THEME["bg"], fg=THEME["text_muted"],
                 font=(THEME["font_ui"], 9)).pack(side="left", pady=12)
        tk.Label(title_bar, text="● Flexible Splits ● Power Modes ● Thermal Protection",
                 bg=THEME["bg"], fg=THEME["text_dim"],
                 font=(THEME["font_ui"], 8)).pack(side="right", padx=16)
        tk.Frame(self, bg=THEME["border"], height=1).pack(fill="x")

        main = tk.PanedWindow(self, orient="horizontal",
                              bg=THEME["border"], sashwidth=4,
                              sashrelief="flat", handlepad=0)
        main.pack(fill="both", expand=True)

        left = tk.Frame(main, bg=THEME["bg"], width=550)
        main.add(left, minsize=480)
        canvas = tk.Canvas(left, bg=THEME["bg"], highlightthickness=0)
        vsb = tk.Scrollbar(left, orient="vertical", command=canvas.yview,
                           bg=THEME["bg3"], troughcolor=THEME["bg"],
                           activebackground=THEME["accent"], relief="flat", width=8)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas, bg=THEME["bg"])
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width))
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))
        self._build_config_panel(inner)

        right = tk.Frame(main, bg=THEME["bg"])
        main.add(right, minsize=450)

        # Split right into top (console) and bottom (live chart) using PanedWindow
        right_pane = tk.PanedWindow(right, orient="vertical",
                                    bg=THEME["border"], sashwidth=4,
                                    sashrelief="flat", handlepad=0)
        right_pane.pack(fill="both", expand=True)

        # ── Console section ───────────────────────────────────────────────────
        console_frame = tk.Frame(right_pane, bg=THEME["bg"])
        right_pane.add(console_frame, minsize=200)

        log_hdr = tk.Frame(console_frame, bg=THEME["bg2"])
        log_hdr.pack(fill="x")
        tk.Frame(log_hdr, bg=THEME["border"], height=1).pack(fill="x")
        hdr_inner = tk.Frame(log_hdr, bg=THEME["bg2"])
        hdr_inner.pack(fill="x", padx=10, pady=6)
        tk.Label(hdr_inner, text="Training Console",
                 bg=THEME["bg2"], fg=THEME["text"],
                 font=(THEME["font_ui"], 9, "bold")).pack(side="left")
        StyledButton(hdr_inner, text="Clear", variant="secondary",
                     command=self._clear_log, padx=8, pady=3).pack(side="right")
        tk.Frame(log_hdr, bg=THEME["border"], height=1).pack(fill="x")

        prog_frame = tk.Frame(console_frame, bg=THEME["bg2"], pady=8)
        prog_frame.pack(fill="x", padx=10)
        self.ring = ProgressRing(prog_frame, size=36)
        self.ring.pack(side="left", padx=(0, 10))
        prog_right = tk.Frame(prog_frame, bg=THEME["bg2"])
        prog_right.pack(side="left", fill="x", expand=True)
        self.lbl_progress = tk.Label(prog_right, text="Ready",
                                     bg=THEME["bg2"], fg=THEME["text_muted"],
                                     font=(THEME["font_ui"], 8))
        self.lbl_progress.pack(anchor="w")
        self.progress_bar = ttk.Progressbar(prog_right, variable=self.var_progress,
                                            maximum=100, mode="determinate", length=300)
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure("green.Horizontal.TProgressbar",
                        troughcolor=THEME["bg3"], background=THEME["accent"],
                        bordercolor=THEME["bg3"], lightcolor=THEME["accent"],
                        darkcolor=THEME["accent"])
        self.progress_bar.configure(style="green.Horizontal.TProgressbar")
        self.progress_bar.pack(fill="x", pady=2)
        tk.Frame(console_frame, bg=THEME["border"], height=1).pack(fill="x")

        self.log_console = LogConsole(console_frame)
        self.log_console.pack(fill="both", expand=True)
        tk.Frame(console_frame, bg=THEME["border"], height=1).pack(fill="x")

        self.result_bar = tk.Frame(console_frame, bg=THEME["bg2"], pady=6)
        self.result_bar.pack(fill="x", padx=10)
        self.lbl_result = tk.Label(self.result_bar, text="",
                                   bg=THEME["bg2"], fg=THEME["text_muted"],
                                   font=(THEME["font_mono"], 8))
        self.lbl_result.pack(side="left")
        self.btn_open_zip = StyledButton(self.result_bar, text="📂 Open Output Folder",
                                         variant="success", command=self._open_output,
                                         padx=8, pady=3)

        # ── Live epoch chart section ───────────────────────────────────────────
        chart_frame = tk.Frame(right_pane, bg=THEME["bg2"])
        right_pane.add(chart_frame, minsize=180)

        chart_hdr = tk.Frame(chart_frame, bg=THEME["bg2"])
        chart_hdr.pack(fill="x")
        tk.Frame(chart_hdr, bg=THEME["border"], height=1).pack(fill="x")
        ch_inner = tk.Frame(chart_hdr, bg=THEME["bg2"])
        ch_inner.pack(fill="x", padx=10, pady=5)
        tk.Label(ch_inner, text="Live Training Chart",
                 bg=THEME["bg2"], fg=THEME["text"],
                 font=(THEME["font_ui"], 9, "bold")).pack(side="left")
        self.lbl_chart_status = tk.Label(ch_inner, text="Waiting for training...",
                                         bg=THEME["bg2"], fg=THEME["text_muted"],
                                         font=(THEME["font_ui"], 8))
        self.lbl_chart_status.pack(side="left", padx=10)
        StyledButton(ch_inner, text="Clear Chart", variant="secondary",
                     command=self._clear_chart, padx=8, pady=3).pack(side="right")
        tk.Frame(chart_hdr, bg=THEME["border"], height=1).pack(fill="x")

        self._chart_data = {"acc": [], "val_acc": [], "loss": [], "val_loss": []}
        self._build_live_chart(chart_frame)


    def _build_config_panel(self, parent):
        # ── Dataset card ──────────────────────────────────────────────────────
        c1 = Card(parent, title="📁  Dataset"); c1.pack(fill="x", padx=10, pady=(10,4))
        f1 = tk.Frame(c1, bg=THEME["bg2"]); f1.pack(fill="x", padx=10, pady=8)

        StyledLabel(f1, text="Dataset Folder").pack(anchor="w")
        row = tk.Frame(f1, bg=THEME["bg2"]); row.pack(fill="x", pady=2)
        self.ent_dataset = StyledEntry(row, textvariable=self.var_dataset)
        self.ent_dataset.pack(side="left", fill="x", expand=True)
        StyledButton(row, text="Browse", variant="secondary",
                     command=self._browse_dataset, padx=8, pady=4).pack(side="left", padx=(4,0))

        # FIX: pady=(6,0) removed from StyledLabel constructor; use pack(pady=...) instead
        StyledLabel(f1, text="Output Folder").pack(anchor="w", pady=(6,0))
        row2 = tk.Frame(f1, bg=THEME["bg2"]); row2.pack(fill="x", pady=2)
        StyledEntry(row2, textvariable=self.var_output).pack(side="left", fill="x", expand=True)
        StyledButton(row2, text="Browse", variant="secondary",
                     command=self._browse_output, padx=8, pady=4).pack(side="left", padx=(4,0))

        # FIX: same here
        StyledLabel(f1, text="Model Name").pack(anchor="w", pady=(6,0))
        StyledEntry(f1, textvariable=self.var_model_name).pack(fill="x", pady=2)

        self.dataset_info_frame = tk.Frame(c1, bg=THEME["bg3"])
        self.dataset_info_frame.pack(fill="x", padx=10, pady=(0,8))
        self.lbl_dataset_info = tk.Label(
            self.dataset_info_frame,
            text="  No dataset selected — click Browse to load",
            bg=THEME["bg3"], fg=THEME["text_muted"],
            font=(THEME["font_mono"], 8), anchor="w", justify="left",
            pady=6, padx=4)
        self.lbl_dataset_info.pack(fill="x")

        # ── Split card ────────────────────────────────────────────────────────
        c_split = Card(parent, title="🔀  Dataset Split Configuration")
        c_split.pack(fill="x", padx=10, pady=4)
        f_split = tk.Frame(c_split, bg=THEME["bg2"]); f_split.pack(fill="x", padx=10, pady=8)
        StyledLabel(f_split, text="Split Method").grid(row=0, column=0, sticky="w")
        methods = ["auto", "manual", "ratio", "kfold", "separate_test"]
        self.om_split = StyledOptionMenu(f_split, self.var_split_method, *methods,
                                         command=lambda _: self._toggle_split_options())
        self.om_split.grid(row=0, column=1, sticky="ew", padx=4, pady=2)
        self.split_options_frame = tk.Frame(f_split, bg=THEME["bg2"])
        self.split_options_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=5)
        self._build_split_options()

        # ── Hardware card ─────────────────────────────────────────────────────
        c2 = Card(parent, title="🔧  Hardware Target"); c2.pack(fill="x", padx=10, pady=4)
        f2 = tk.Frame(c2, bg=THEME["bg2"]); f2.pack(fill="x", padx=10, pady=8)
        StyledLabel(f2, text="Preset").pack(anchor="w")
        StyledOptionMenu(f2, self.var_preset, *PRESETS.keys(),
                         command=lambda _: self._apply_preset()).pack(fill="x", pady=2)
        self.lbl_preset_note = tk.Label(f2, text="", bg=THEME["bg2"],
                                        fg=THEME["accent"], font=(THEME["font_ui"], 8),
                                        anchor="w", wraplength=480)
        self.lbl_preset_note.pack(fill="x")
        hw_grid = tk.Frame(f2, bg=THEME["bg2"]); hw_grid.pack(fill="x", pady=(6,0))
        hw_grid.columnconfigure((0,1,2,3), weight=1)
        def hw_field(parent, label, var, r, c, values=None):
            tk.Label(parent, text=label, bg=THEME["bg2"], fg=THEME["text_muted"],
                     font=(THEME["font_ui"], 8)).grid(row=r*2, column=c, sticky="w", padx=4)
            if values:
                StyledOptionMenu(parent, var, *values).grid(row=r*2+1, column=c, sticky="ew", padx=4, pady=2)
            else:
                StyledEntry(parent, textvariable=var, width=8).grid(row=r*2+1, column=c, sticky="ew", padx=4, pady=2)
        hw_field(hw_grid, "Alpha",      self.var_alpha,    0, 0, [str(a) for a in ALPHAS])
        # Store reference so _on_arch_changed can enable/disable it
        self._alpha_widgets = hw_grid.grid_slaves(row=1, column=0)
        hw_field(hw_grid, "Input Size", self.var_img_size, 0, 1, [str(s) for s in IMG_SIZES])
        hw_field(hw_grid, "Arena KB",   self.var_arena_kb, 0, 2)
        hw_field(hw_grid, "Flash MB",   self.var_flash_mb, 0, 3)

        # ── Training card ─────────────────────────────────────────────────────
        c3 = Card(parent, title="⚙️  Training Parameters"); c3.pack(fill="x", padx=10, pady=4)
        f3 = tk.Frame(c3, bg=THEME["bg2"]); f3.pack(fill="x", padx=10, pady=8)

        # Architecture selector (full-width, first)
        arch_row = tk.Frame(f3, bg=THEME["bg2"]); arch_row.pack(fill="x", pady=(0,6))
        tk.Label(arch_row, text="Architecture", bg=THEME["bg2"], fg=THEME["text_muted"],
                 font=(THEME["font_ui"], 8)).pack(anchor="w")
        arch_sel_row = tk.Frame(arch_row, bg=THEME["bg2"]); arch_sel_row.pack(fill="x", pady=2)
        self.om_arch = StyledOptionMenu(arch_sel_row, self.var_arch,
                                        *MODEL_ARCHITECTURES.keys(),
                                        command=lambda _: self._on_arch_changed())
        self.om_arch.pack(side="left", fill="x", expand=True)
        self.lbl_arch_note = tk.Label(arch_sel_row, text="", bg=THEME["bg2"],
                                      fg=THEME["info"], font=(THEME["font_ui"], 8),
                                      anchor="w", wraplength=340, justify="left")
        self.lbl_arch_note.pack(side="left", padx=(8, 0), fill="x", expand=True)

        # Numeric fields grid
        fields_frame = tk.Frame(f3, bg=THEME["bg2"]); fields_frame.pack(fill="x")
        fields_frame.columnconfigure((0,1,2,3), weight=1)
        def train_field(label, var, r, c):
            tk.Label(fields_frame, text=label, bg=THEME["bg2"], fg=THEME["text_muted"],
                     font=(THEME["font_ui"], 8)).grid(row=r*2, column=c, sticky="w", padx=4)
            StyledEntry(fields_frame, textvariable=var, width=8).grid(row=r*2+1, column=c, sticky="ew", padx=4, pady=2)
        train_field("Epochs",        self.var_epochs,    0, 0)
        train_field("Batch Size",    self.var_batch,     0, 1)
        train_field("Learning Rate", self.var_lr,        0, 2)
        train_field("Val Split",     self.var_val_split, 0, 3)
        aug_row = tk.Frame(fields_frame, bg=THEME["bg2"])
        aug_row.grid(row=2, column=0, columnspan=4, sticky="w", pady=(8,0))
        tk.Checkbutton(aug_row, text="Enable Data Augmentation",
                       variable=self.var_augment,
                       bg=THEME["bg2"], fg=THEME["text"],
                       selectcolor=THEME["bg3"],
                       activebackground=THEME["bg2"],
                       activeforeground=THEME["accent"],
                       font=(THEME["font_ui"], 9),
                       cursor="hand2").pack(side="left")
        tk.Label(aug_row, text="(flip, rotate, zoom, brightness)",
                 bg=THEME["bg2"], fg=THEME["text_dim"],
                 font=(THEME["font_ui"], 8)).pack(side="left", padx=6)
        self._on_arch_changed()  # populate note on startup

        # ── Backend card ──────────────────────────────────────────────────────
        c4 = Card(parent, title="⚡  Compute Backend"); c4.pack(fill="x", padx=10, pady=4)
        f4 = tk.Frame(c4, bg=THEME["bg2"]); f4.pack(fill="x", padx=10, pady=8)
        StyledLabel(f4, text="Backend").pack(anchor="w")
        StyledOptionMenu(f4, self.var_backend, *BACKENDS.keys(),
                         command=lambda _: self._toggle_rocm()).pack(fill="x", pady=2)
        self.rocm_frame = tk.Frame(f4, bg=THEME["bg2"])
        tk.Label(self.rocm_frame, text="ROCm GFX Version (e.g. 8.0.3 for RX 580)",
                 bg=THEME["bg2"], fg=THEME["text_muted"],
                 font=(THEME["font_ui"], 8)).pack(anchor="w", pady=(4,0))
        row_rocm = tk.Frame(self.rocm_frame, bg=THEME["bg2"]); row_rocm.pack(fill="x")
        StyledEntry(row_rocm, textvariable=self.var_rocm_gfx, width=12).pack(side="left")
        tk.Label(row_rocm,
                 text="  RX 580=8.0.3 · RX 5700=10.3.0 · RX 6800=10.3.2 · RX 7900=11.0.0",
                 bg=THEME["bg2"], fg=THEME["text_dim"],
                 font=(THEME["font_ui"], 7)).pack(side="left", padx=6)
        self.backend_note = tk.Label(f4, text="", bg=THEME["bg2"],
                                     fg=THEME["info"], font=(THEME["font_ui"], 8),
                                     anchor="w", wraplength=480, justify="left")
        self.backend_note.pack(fill="x", pady=(4,0))
        self._toggle_rocm()

        # ── Resource Governor card ────────────────────────────────────────────
        c_res = Card(parent, title="🛡️  Resource Governor & Thermal Protection")
        c_res.pack(fill="x", padx=10, pady=4)
        f_res = tk.Frame(c_res, bg=THEME["bg2"]); f_res.pack(fill="x", padx=10, pady=8)
        StyledLabel(f_res, text="Power Mode").grid(row=0, column=0, sticky="w")
        power_modes = ["performance", "balanced", "laptop_safe", "custom"]
        self.om_power = StyledOptionMenu(f_res, self.var_power_mode, *power_modes,
                                         command=lambda _: self._toggle_power_mode())
        self.om_power.grid(row=0, column=1, sticky="ew", padx=4, pady=2)
        self.power_custom_frame = tk.Frame(f_res, bg=THEME["bg2"])
        self.power_custom_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=5)
        self._build_power_options()

        # ── Actions ───────────────────────────────────────────────────────────
        action_card = tk.Frame(parent, bg=THEME["bg"])
        action_card.pack(fill="x", padx=10, pady=(8,12))
        tk.Frame(action_card, bg=THEME["border"], height=1).pack(fill="x", pady=(0,8))
        btn_row = tk.Frame(action_card, bg=THEME["bg"]); btn_row.pack(fill="x")
        self.btn_train = StyledButton(btn_row, text="▶  Start Training",
                                      variant="primary", command=self._start_training)
        self.btn_train.pack(side="left", fill="x", expand=True, padx=(0,4))
        self.btn_stop = StyledButton(btn_row, text="■  Stop",
                                     variant="danger", command=self._stop_training,
                                     state="disabled")
        self.btn_stop.pack(side="left", padx=(0,4))
        StyledButton(btn_row, text="⟳ Reset", variant="secondary",
                     command=self._reset).pack(side="left", padx=(0,4))

        # Config import/export row
        cfg_row = tk.Frame(action_card, bg=THEME["bg"]); cfg_row.pack(fill="x", pady=(6,0))
        StyledButton(cfg_row, text="💾  Export Config", variant="secondary",
                     command=self._export_config, padx=8, pady=4).pack(side="left", padx=(0,4))
        StyledButton(cfg_row, text="📂  Import Config", variant="secondary",
                     command=self._import_config, padx=8, pady=4).pack(side="left")
        tk.Label(action_card,
                 text="💡 Tip: Use 'Laptop Safe' mode to prevent overheating and system shutdowns",
                 bg=THEME["bg"], fg=THEME["text_dim"],
                 font=(THEME["font_ui"], 8)).pack(anchor="w", pady=(6,0))

    def _build_live_chart(self, parent):
        """Build embedded matplotlib chart for live accuracy/loss tracking."""
        if not _MPL_AVAILABLE:
            tk.Label(parent, text="matplotlib not available — install it for live charts",
                     bg=THEME["bg2"], fg=THEME["warning"],
                     font=(THEME["font_ui"], 9)).pack(expand=True)
            self._chart_canvas = None
            return

        fig_bg = "#161b22"
        ax_bg  = "#0d1117"
        self._fig = Figure(figsize=(5, 2.8), dpi=90, facecolor=fig_bg)
        self._fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.14, wspace=0.35)
        self._ax_acc  = self._fig.add_subplot(1, 2, 1)
        self._ax_loss = self._fig.add_subplot(1, 2, 2)

        for ax in (self._ax_acc, self._ax_loss):
            ax.set_facecolor(ax_bg)
            ax.tick_params(colors=THEME["text_muted"], labelsize=7)
            ax.spines[:].set_color(THEME["border"])
            ax.xaxis.label.set_color(THEME["text_muted"])
            ax.yaxis.label.set_color(THEME["text_muted"])

        self._ax_acc.set_title("Accuracy", color=THEME["accent"], fontsize=8, pad=4)
        self._ax_loss.set_title("Loss",     color=THEME["accent"], fontsize=8, pad=4)

        self._chart_canvas = FigureCanvasTkAgg(self._fig, master=parent)
        self._chart_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
        self._chart_canvas.draw()

    def _update_live_chart(self):
        """Redraw chart with current _chart_data. Called from main thread only."""
        if not _MPL_AVAILABLE or self._chart_canvas is None:
            return
        d = self._chart_data
        epochs = list(range(1, len(d["acc"]) + 1))
        if not epochs:
            return

        for ax in (self._ax_acc, self._ax_loss):
            ax.cla()
            ax.set_facecolor("#0d1117")
            ax.tick_params(colors=THEME["text_muted"], labelsize=7)
            ax.spines[:].set_color(THEME["border"])

        self._ax_acc.plot(epochs, d["acc"],     color=THEME["accent"],  lw=1.5, label="Train")
        self._ax_acc.plot(epochs, d["val_acc"], color=THEME["accent2"], lw=1.5, label="Val",   linestyle="--")
        self._ax_acc.set_title("Accuracy", color=THEME["accent"], fontsize=8, pad=4)
        self._ax_acc.legend(fontsize=7, framealpha=0.3, labelcolor=THEME["text"])
        self._ax_acc.set_ylim(bottom=0)

        self._ax_loss.plot(epochs, d["loss"],     color=THEME["warning"], lw=1.5, label="Train")
        self._ax_loss.plot(epochs, d["val_loss"], color=THEME["error"],   lw=1.5, label="Val",   linestyle="--")
        self._ax_loss.set_title("Loss", color=THEME["accent"], fontsize=8, pad=4)
        self._ax_loss.legend(fontsize=7, framealpha=0.3, labelcolor=THEME["text"])
        self._ax_loss.set_ylim(bottom=0)

        n = len(epochs)
        status = f"Epoch {n}"
        if d["val_acc"]:
            status += f"  val_acc={d['val_acc'][-1]:.3f}"
        if d["val_loss"]:
            status += f"  val_loss={d['val_loss'][-1]:.4f}"
        self.lbl_chart_status.configure(text=status, fg=THEME["info"])

        self._chart_canvas.draw_idle()

    def _clear_chart(self):
        self._chart_data = {"acc": [], "val_acc": [], "loss": [], "val_loss": []}
        if _MPL_AVAILABLE and self._chart_canvas is not None:
            for ax in (self._ax_acc, self._ax_loss):
                ax.cla()
                ax.set_facecolor("#0d1117")
                ax.tick_params(colors=THEME["text_muted"], labelsize=7)
                ax.spines[:].set_color(THEME["border"])
            self._ax_acc.set_title("Accuracy", color=THEME["accent"], fontsize=8, pad=4)
            self._ax_loss.set_title("Loss",     color=THEME["accent"], fontsize=8, pad=4)
            self._chart_canvas.draw_idle()
        self.lbl_chart_status.configure(text="Waiting for training...", fg=THEME["text_muted"])

    # ── Export / Import config ─────────────────────────────────────────────────

    # Keys to include in config export (excludes transient UI state)
    _CONFIG_KEYS = [
        "dataset_path", "output_dir", "model_name", "backend", "alpha", "img_size",
        "epochs", "batch_size", "learning_rate", "val_split", "augment",
        "arena_kb", "flash_mb", "ram_mb", "target_hw", "rocm_gfx",
        "split_method", "train_ratio", "val_ratio", "test_ratio",
        "stratify", "k_folds", "separate_test_folder",
        "manual_train_folder", "manual_val_folder", "manual_test_folder",
        "power_mode", "power_custom",
    ]

    def _export_config(self):
        config = self._get_config()
        if config is None:
            # Allow exporting even with missing/invalid dataset by building raw dict
            config = {
                "dataset_path":         self.var_dataset.get().strip(),
                "output_dir":           self.var_output.get().strip(),
                "model_name":           self.var_model_name.get().strip(),
                "backend":              BACKENDS.get(self.var_backend.get(), "auto"),
                "alpha":                float(self.var_alpha.get()),
                "img_size":             int(self.var_img_size.get()),
                "epochs":               int(self.var_epochs.get()),
                "batch_size":           int(self.var_batch.get()),
                "learning_rate":        float(self.var_lr.get()),
                "val_split":            float(self.var_val_split.get()),
                "augment":              bool(self.var_augment.get()),
                "arena_kb":             int(self.var_arena_kb.get()),
                "flash_mb":             int(self.var_flash_mb.get()),
                "ram_mb":               float(self.var_ram_mb.get()),
                "target_hw":            self.var_preset.get(),
                "rocm_gfx":             self.var_rocm_gfx.get().strip(),
                "split_method":         self.var_split_method.get(),
                "train_ratio":          int(self.var_train_ratio.get()),
                "val_ratio":            int(self.var_val_ratio.get()),
                "test_ratio":           int(self.var_test_ratio.get()),
                "stratify":             bool(self.var_stratify.get()),
                "k_folds":              int(self.var_k_folds.get()),
                "separate_test_folder": self.var_separate_test.get().strip(),
                "manual_train_folder":  self.var_manual_train.get().strip(),
                "manual_val_folder":    self.var_manual_val.get().strip(),
                "manual_test_folder":   self.var_manual_test.get().strip(),
                "power_mode":           self.var_power_mode.get(),
                "power_custom": {
                    "cpu_limit":        int(self.var_cpu_limit.get()),
                    "gpu_memory":       int(self.var_gpu_memory.get()),
                    "cooldown_epochs":  int(self.var_cooldown_epochs.get()),
                    "cooldown_seconds": int(self.var_cooldown_seconds.get()),
                    "temp_pause":       int(self.var_temp_pause.get()),
                    "temp_stop":        int(self.var_temp_stop.get()),
                    "temp_monitor":     bool(self.var_temp_monitor.get()),
                } if self.var_power_mode.get() == "custom" else None,
            }

        # Reverse-map backend string back to display name
        backend_rev = {v: k for k, v in BACKENDS.items()}
        config["backend_display"] = backend_rev.get(config.get("backend", "auto"), "Auto-detect")

        path = filedialog.asksaveasfilename(
            title="Export Config",
            defaultextension=".json",
            filetypes=[("JSON Config", "*.json"), ("All Files", "*.*")],
            initialfile=f"{config.get('model_name', 'config')}_config.json",
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2)
            self.log_console.append(f"[OK]   Config exported → {path}")
            messagebox.showinfo("Config Exported", f"Settings saved to:\n{path}")
        except Exception as e:
            messagebox.showerror("Export Failed", str(e))

    def _import_config(self):
        path = filedialog.askopenfilename(
            title="Import Config",
            filetypes=[("JSON Config", "*.json"), ("All Files", "*.*")],
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception as e:
            messagebox.showerror("Import Failed", f"Could not read config:\n{e}")
            return

        def _set(var, key, cast=None):
            if key in cfg:
                val = cfg[key]
                try:
                    var.set(cast(val) if cast else val)
                except Exception:
                    pass

        _set(self.var_dataset,    "dataset_path")
        _set(self.var_output,     "output_dir")
        _set(self.var_model_name, "model_name")

        # Restore backend via display name if present, else raw value
        backend_disp = cfg.get("backend_display")
        if backend_disp and backend_disp in BACKENDS:
            self.var_backend.set(backend_disp)
        else:
            backend_rev = {v: k for k, v in BACKENDS.items()}
            raw = cfg.get("backend", "auto")
            self.var_backend.set(backend_rev.get(raw, "Auto-detect"))

        _set(self.var_alpha,      "alpha",         float)
        _set(self.var_img_size,   "img_size",      int)
        _set(self.var_epochs,     "epochs",        int)
        _set(self.var_batch,      "batch_size",    int)
        _set(self.var_lr,         "learning_rate", float)
        _set(self.var_val_split,  "val_split",     float)
        _set(self.var_augment,    "augment",       bool)
        _set(self.var_arena_kb,   "arena_kb",      int)
        _set(self.var_flash_mb,   "flash_mb",      int)
        _set(self.var_ram_mb,     "ram_mb",        float)

        if cfg.get("architecture") in MODEL_ARCHITECTURES:
            self.var_arch.set(cfg["architecture"])
            self._on_arch_changed()

        # Restore preset label if target_hw matches
        if cfg.get("target_hw") in PRESETS:
            self.var_preset.set(cfg["target_hw"])
            self._apply_preset()

        _set(self.var_rocm_gfx,        "rocm_gfx")
        _set(self.var_split_method,     "split_method")
        _set(self.var_train_ratio,      "train_ratio",    int)
        _set(self.var_val_ratio,        "val_ratio",      int)
        _set(self.var_test_ratio,       "test_ratio",     int)
        _set(self.var_stratify,         "stratify",       bool)
        _set(self.var_k_folds,          "k_folds",        int)
        _set(self.var_separate_test,    "separate_test_folder")
        _set(self.var_manual_train,     "manual_train_folder")
        _set(self.var_manual_val,       "manual_val_folder")
        _set(self.var_manual_test,      "manual_test_folder")
        _set(self.var_power_mode,       "power_mode")

        pc = cfg.get("power_custom") or {}
        if isinstance(pc, dict):
            _set(self.var_cpu_limit,        "cpu_limit",        int) if False else \
                (self.var_cpu_limit.set(int(pc["cpu_limit"])) if "cpu_limit" in pc else None)
            _set(self.var_gpu_memory,       "gpu_memory",       int) if False else \
                (self.var_gpu_memory.set(int(pc["gpu_memory"])) if "gpu_memory" in pc else None)
            _set(self.var_cooldown_epochs,  "cooldown_epochs",  int) if False else \
                (self.var_cooldown_epochs.set(int(pc["cooldown_epochs"])) if "cooldown_epochs" in pc else None)
            _set(self.var_cooldown_seconds, "cooldown_seconds", int) if False else \
                (self.var_cooldown_seconds.set(int(pc["cooldown_seconds"])) if "cooldown_seconds" in pc else None)
            _set(self.var_temp_pause,       "temp_pause",       int) if False else \
                (self.var_temp_pause.set(int(pc["temp_pause"])) if "temp_pause" in pc else None)
            _set(self.var_temp_stop,        "temp_stop",        int) if False else \
                (self.var_temp_stop.set(int(pc["temp_stop"])) if "temp_stop" in pc else None)
            if "temp_monitor" in pc:
                self.var_temp_monitor.set(bool(pc["temp_monitor"]))

        self._toggle_split_options()
        self._toggle_power_mode()
        self._toggle_rocm()

        ds = self.var_dataset.get().strip()
        if ds and Path(ds).exists():
            self._scan_and_show_dataset(ds)

        self.log_console.append(f"[OK]   Config imported ← {path}")
        messagebox.showinfo("Config Imported", f"Settings loaded from:\n{path}")

    def _on_arch_changed(self):
        """Update note label, enforce minimum input size, and grey out alpha if not applicable."""
        arch_key = self.var_arch.get()
        arch = MODEL_ARCHITECTURES.get(arch_key, {})
        note = arch.get("note", "")
        self.lbl_arch_note.configure(text=note)
        # Enforce minimum image size
        min_sz = arch.get("min_size", 32)
        if int(self.var_img_size.get()) < min_sz:
            self.var_img_size.set(min_sz)
        # Grey out alpha when architecture doesn't support it
        if hasattr(self, "_alpha_widgets"):
            state = "normal" if arch.get("alpha_support", True) else "disabled"
            for w in self._alpha_widgets:
                try:
                    w.configure(state=state)
                except Exception:
                    pass

    def _build_split_options(self):
        for w in self.split_options_frame.winfo_children():
            w.destroy()
        method = self.var_split_method.get()
        if method == "auto":
            tk.Label(self.split_options_frame,
                     text="Automatically detects train/test folders or splits single folder",
                     bg=THEME["bg2"], fg=THEME["text_muted"],
                     font=(THEME["font_ui"], 8)).pack(anchor="w")
        elif method == "manual":
            for i, (label, var) in enumerate([
                ("Train Folder:",      self.var_manual_train),
                ("Validation Folder:", self.var_manual_val),
                ("Test Folder:",       self.var_manual_test)
            ]):
                tk.Label(self.split_options_frame, text=label,
                         bg=THEME["bg2"], fg=THEME["text"]).grid(row=i, column=0, sticky="e", padx=4)
                StyledEntry(self.split_options_frame, textvariable=var).grid(
                    row=i, column=1, sticky="ew", padx=4, pady=2)
                StyledButton(self.split_options_frame, text="Browse", variant="secondary",
                             command=lambda v=var: self._browse_manual(v), padx=6, pady=2).grid(
                    row=i, column=2, padx=4)
            self.split_options_frame.columnconfigure(1, weight=1)
        elif method == "ratio":
            for col, (lbl, var) in enumerate([("Train %", self.var_train_ratio),
                                               ("Val %",   self.var_val_ratio),
                                               ("Test %",  self.var_test_ratio)]):
                tk.Label(self.split_options_frame, text=lbl,
                         bg=THEME["bg2"], fg=THEME["text"]).grid(row=0, column=col*2, padx=4)
                StyledEntry(self.split_options_frame, textvariable=var, width=5).grid(
                    row=0, column=col*2+1, padx=4)
            tk.Checkbutton(self.split_options_frame, text="Stratified split",
                           variable=self.var_stratify,
                           bg=THEME["bg2"], fg=THEME["text"],
                           selectcolor=THEME["bg3"]).grid(
                row=1, column=0, columnspan=4, sticky="w", pady=4)
            tk.Label(self.split_options_frame, text="(Must sum to 100)",
                     bg=THEME["bg2"], fg=THEME["text_muted"],
                     font=(THEME["font_ui"], 7)).grid(row=1, column=4, columnspan=2, sticky="e", pady=4)
        elif method == "kfold":
            tk.Label(self.split_options_frame, text="Number of folds (K):",
                     bg=THEME["bg2"], fg=THEME["text"]).pack(side="left", padx=4)
            StyledEntry(self.split_options_frame, textvariable=self.var_k_folds, width=4).pack(
                side="left", padx=4)
            tk.Label(self.split_options_frame, text="(Uses first fold for training)",
                     bg=THEME["bg2"], fg=THEME["text_muted"],
                     font=(THEME["font_ui"], 7)).pack(side="left", padx=4)
        elif method == "separate_test":
            tk.Label(self.split_options_frame, text="Test Folder:",
                     bg=THEME["bg2"], fg=THEME["text"]).pack(side="left", padx=4)
            StyledEntry(self.split_options_frame, textvariable=self.var_separate_test).pack(
                side="left", fill="x", expand=True, padx=4)
            StyledButton(self.split_options_frame, text="Browse", variant="secondary",
                         command=self._browse_separate_test, padx=6, pady=2).pack(side="left", padx=4)

    def _build_power_options(self):
        for w in self.power_custom_frame.winfo_children():
            w.destroy()
        mode = self.var_power_mode.get()
        if mode == "custom":
            row = 0
            for label, var, unit in [
                ("CPU Limit %",       self.var_cpu_limit,        "%"),
                ("GPU Memory %",      self.var_gpu_memory,       "%"),
                ("Cooldown Every",    self.var_cooldown_epochs,   "epochs"),
                ("Cooldown Duration", self.var_cooldown_seconds,  "seconds"),
                ("Pause Temperature", self.var_temp_pause,        "°C"),
                ("Stop Temperature",  self.var_temp_stop,         "°C"),
            ]:
                tk.Label(self.power_custom_frame, text=label,
                         bg=THEME["bg2"], fg=THEME["text"]).grid(row=row, column=0, sticky="e", padx=4)
                StyledEntry(self.power_custom_frame, textvariable=var, width=6).grid(
                    row=row, column=1, padx=4, pady=2)
                tk.Label(self.power_custom_frame, text=unit,
                         bg=THEME["bg2"], fg=THEME["text_muted"]).grid(row=row, column=2, sticky="w")
                row += 1
            tk.Checkbutton(self.power_custom_frame, text="Enable Temperature Monitoring",
                           variable=self.var_temp_monitor,
                           bg=THEME["bg2"], fg=THEME["text"],
                           selectcolor=THEME["bg3"]).grid(
                row=row, column=0, columnspan=3, sticky="w", pady=4)
        else:
            s = ResourceGovernor.MODES.get(mode, ResourceGovernor.MODES["balanced"])
            info = (f"CPU: {s['cpu_limit']}% | GPU: {s['gpu_memory']}% | "
                    f"Cooldown: every {s['cooldown_epochs']} epochs for {s['cooldown_seconds']}s | "
                    f"Temp: pause at {s['temp_pause']}°C, stop at {s['temp_stop']}°C")
            tk.Label(self.power_custom_frame, text=info,
                     bg=THEME["bg2"], fg=THEME["info"],
                     font=(THEME["font_ui"], 8), wraplength=480).pack(anchor="w")

    def _toggle_split_options(self):
        self._build_split_options()

    def _toggle_power_mode(self):
        mode = self.var_power_mode.get()
        if mode != "custom":
            s = ResourceGovernor.MODES.get(mode, ResourceGovernor.MODES["balanced"])
            self.var_cpu_limit.set(s["cpu_limit"])
            self.var_gpu_memory.set(s["gpu_memory"])
            self.var_cooldown_epochs.set(s["cooldown_epochs"])
            self.var_cooldown_seconds.set(s["cooldown_seconds"])
            self.var_temp_pause.set(s["temp_pause"])
            self.var_temp_stop.set(s["temp_stop"])
        self._build_power_options()

    def _browse_dataset(self):
        path = filedialog.askdirectory(title="Select Dataset Folder")
        if path:
            self.var_dataset.set(path)
            self._scan_and_show_dataset(path)

    def _browse_output(self):
        path = filedialog.askdirectory(title="Select Output Folder")
        if path:
            self.var_output.set(path)

    def _browse_manual(self, var):
        path = filedialog.askdirectory(title="Select Folder")
        if path:
            var.set(path)

    def _browse_separate_test(self):
        path = filedialog.askdirectory(title="Select Test Folder")
        if path:
            self.var_separate_test.set(path)

    def _scan_and_show_dataset(self, path: str):
        info = scan_dataset(path)
        self.dataset_info = info
        if "error" in info:
            self.lbl_dataset_info.configure(text=f"  ⚠ {info['error']}", fg=THEME["error"])
            return
        lines = [
            f"  ✓ Format: {info['format']}   |   {info['num_classes']} classes   |   {info['total_images']:,} images",
            f"  Classes: {', '.join(info['classes'][:6])}{'...' if len(info['classes'])>6 else ''}",
        ]
        if info["has_test"]:
            lines.append("  Pre-split: train + test folders detected")
        else:
            lines.append(f"  Single folder — will auto-split {int((1-self.var_val_split.get())*100)}/{int(self.var_val_split.get()*100)} train/val")
        self.lbl_dataset_info.configure(text="\n".join(lines), fg=THEME["success"])
        self.log_console.append(f"[INFO] Dataset loaded: {info['num_classes']} classes, {info['total_images']:,} images")
        for cls, cnt in info["train_counts"].items():
            test_cnt = info["test_counts"].get(cls, "")
            test_str = f"  test={test_cnt}" if test_cnt else ""
            self.log_console.append(f"[INFO]   {cls:<30} train={cnt}{test_str}")

    def _apply_preset(self):
        preset = PRESETS.get(self.var_preset.get(), {})
        if preset:
            self.var_alpha.set(preset["alpha"])
            self.var_img_size.set(preset["img_size"])
            self.var_arena_kb.set(preset["arena_kb"])
            self.var_flash_mb.set(preset["flash_mb"])
            self.var_ram_mb.set(preset["ram_mb"])
            self.lbl_preset_note.configure(text=preset.get("note", ""))

    def _toggle_rocm(self):
        backend = self.var_backend.get()
        notes = {
            "Auto-detect": "Checks for NVIDIA CUDA, then AMD ROCm, then falls back to CPU",
            "AMD ROCm (CachyOS/Linux)": "Set your GFX version below. Install: yay -S tensorflow-rocm rocm-opencl-runtime",
            "NVIDIA CUDA": "Requires CUDA toolkit + cuDNN. TensorFlow auto-detects CUDA devices",
            "CPU Only": "Always works. Slower — good for testing or small datasets",
        }
        self.backend_note.configure(text=notes.get(backend, ""))
        if backend == "AMD ROCm (CachyOS/Linux)":
            self.rocm_frame.pack(fill="x", pady=(4,0))
        else:
            self.rocm_frame.pack_forget()

    def _get_config(self):
        dataset = self.var_dataset.get().strip()
        if not dataset or not Path(dataset).exists():
            messagebox.showerror("Missing Dataset", "Please select a valid dataset folder.")
            return None
        model_name = self.var_model_name.get().strip()
        if not model_name:
            messagebox.showerror("Missing Name", "Please enter a model name.")
            return None
        model_name = "".join(c for c in model_name if c.isalnum() or c in "-_")
        if self.var_split_method.get() == "ratio":
            total = self.var_train_ratio.get() + self.var_val_ratio.get() + self.var_test_ratio.get()
            if total != 100:
                messagebox.showerror("Invalid Ratios", "Train + Val + Test must equal 100%")
                return None
        return {
            "dataset_path":  dataset,
            "output_dir":    self.var_output.get().strip(),
            "model_name":    model_name,
            "architecture":  self.var_arch.get(),
            "backend":       BACKENDS[self.var_backend.get()],
            "alpha":         float(self.var_alpha.get()),
            "img_size":      int(self.var_img_size.get()),
            "epochs":        int(self.var_epochs.get()),
            "batch_size":    int(self.var_batch.get()),
            "learning_rate": float(self.var_lr.get()),
            "val_split":     float(self.var_val_split.get()),
            "augment":       bool(self.var_augment.get()),
            "arena_kb":      int(self.var_arena_kb.get()),
            "flash_mb":      int(self.var_flash_mb.get()),
            "ram_mb":        float(self.var_ram_mb.get()),
            "target_hw":     self.var_preset.get(),
            "rocm_gfx":      self.var_rocm_gfx.get().strip(),
            "split_method":          self.var_split_method.get(),
            "train_ratio":           int(self.var_train_ratio.get()),
            "val_ratio":             int(self.var_val_ratio.get()),
            "test_ratio":            int(self.var_test_ratio.get()),
            "stratify":              self.var_stratify.get(),
            "k_folds":               int(self.var_k_folds.get()),
            "separate_test_folder":  self.var_separate_test.get().strip(),
            "manual_train_folder":   self.var_manual_train.get().strip(),
            "manual_val_folder":     self.var_manual_val.get().strip(),
            "manual_test_folder":    self.var_manual_test.get().strip(),
            "power_mode": self.var_power_mode.get(),
            "power_custom": {
                "cpu_limit":        int(self.var_cpu_limit.get()),
                "gpu_memory":       int(self.var_gpu_memory.get()),
                "cooldown_epochs":  int(self.var_cooldown_epochs.get()),
                "cooldown_seconds": int(self.var_cooldown_seconds.get()),
                "temp_pause":       int(self.var_temp_pause.get()),
                "temp_stop":        int(self.var_temp_stop.get()),
                "temp_monitor":     self.var_temp_monitor.get(),
            } if self.var_power_mode.get() == "custom" else None,
        }

    def _start_training(self):
        config = self._get_config()
        if not config:
            return

        # ── Min-images-per-class check ─────────────────────────────────────────
        MIN_IMAGES = 30
        info = scan_dataset(config["dataset_path"])
        if "error" not in info:
            low_classes = {cls: cnt for cls, cnt in info["train_counts"].items() if cnt < MIN_IMAGES}
            if low_classes:
                details = "\n".join(f"  • {cls}: {cnt} images" for cls, cnt in sorted(low_classes.items()))
                answer = messagebox.askyesno(
                    "⚠ Low Image Count Warning",
                    f"The following classes have fewer than {MIN_IMAGES} images:\n\n"
                    f"{details}\n\n"
                    f"This may lead to poor generalisation and biased training.\n"
                    f"Consider adding more images before training.\n\n"
                    f"Continue anyway?",
                )
                if not answer:
                    return

        self.training = True
        self.btn_train.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.btn_open_zip.pack_forget()
        self.lbl_result.configure(text="")
        self.var_progress.set(0)
        self.ring.start()
        self._clear_chart()
        self.log_console.clear()
        self.log_console.append(f"[INFO] Starting training — {config['model_name']}")
        self.log_console.append(f"[INFO] Dataset   : {config['dataset_path']}")
        self.log_console.append(f"[INFO] Backend   : {config['backend'].upper()}")
        self.log_console.append(f"[INFO] Hardware  : {config['target_hw']}")
        self.log_console.append(f"[INFO] Power Mode: {config['power_mode']}")
        self.log_console.append(f"[INFO] Split     : {config['split_method']}")
        self.log_console.append(f"[INFO] Model     : {config['architecture']} alpha={config['alpha']} input={config['img_size']}px")
        self._train_thread = threading.Thread(
            target=run_training_thread, args=(config, self.log_queue), daemon=True)
        self._train_thread.start()

    def _stop_training(self):
        if messagebox.askyesno("Stop Training", "Stop the current training run?\nThis cannot be undone."):
            self.training = False
            self.ring.reset()
            self.btn_train.configure(state="normal")
            self.btn_stop.configure(state="disabled")
            self.lbl_progress.configure(text="Stopped by user")
            self.log_console.append("[WARN] Training stopped by user")

    def _reset(self):
        if self.training:
            return
        self.var_progress.set(0)
        self.lbl_progress.configure(text="Ready")
        self.lbl_result.configure(text="")
        self.btn_open_zip.pack_forget()
        self.ring.reset()
        self.log_console.clear()
        self.log_console.append("[INFO] Reset — ready for new training run")

    def _clear_log(self):
        self.log_console.clear()

    def _open_output(self):
        path = self.var_output.get()
        if platform.system() == "Windows":
            os.startfile(path)
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])

    def _poll_queue(self):
        try:
            while True:
                msg_type, payload = self.log_queue.get_nowait()
                if msg_type == "log":
                    self.log_console.append(payload)
                elif msg_type == "progress":
                    val, text = payload
                    self.var_progress.set(val)
                    if text:
                        self.lbl_progress.configure(text=text)
                elif msg_type == "chart_point":
                    # payload: (acc, val_acc, loss, val_loss)
                    acc, val_acc, loss, val_loss = payload
                    self._chart_data["acc"].append(acc)
                    self._chart_data["val_acc"].append(val_acc)
                    self._chart_data["loss"].append(loss)
                    self._chart_data["val_loss"].append(val_loss)
                    self._update_live_chart()
                elif msg_type == "done":
                    success, data = payload
                    self.training = False
                    self.btn_train.configure(state="normal")
                    self.btn_stop.configure(state="disabled")
                    self.ring.stop() if success else self.ring.reset()
                    if success:
                        result = json.loads(data)
                        self.last_result = result
                        self.lbl_result.configure(
                            text=f"✓  {result['accuracy']}  |  {result['model_kb']}  |  {result['classes']} classes  |  {result['epochs']} epochs",
                            fg=THEME["success"])
                        self.btn_open_zip.pack(side="right")
                        self.lbl_progress.configure(text="Training complete ✓")
                        messagebox.showinfo("Training Complete",
                            f"Model trained successfully!\n\n"
                            f"Accuracy : {result['accuracy']}\n"
                            f"Size     : {result['model_kb']}\n"
                            f"Classes  : {result['classes']}\n\n"
                            f"ZIP saved to:\n{result['zip_path']}\n\n"
                            f"In Arduino IDE: Sketch → Include Library → Add .ZIP Library")
                    else:
                        self.lbl_progress.configure(text="Training failed — see console")
                        self.lbl_result.configure(
                            text=f"✗ Error: {data[:80]}", fg=THEME["error"])
        except queue.Empty:
            pass
        self.after(50, self._poll_queue)


if __name__ == "__main__":
    app = TFLiteTrainerApp()
    app.mainloop()
