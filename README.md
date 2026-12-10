# IoT-Based Intelligent Crop Disease Early Warning System Using Edge AI

A working implementation of the system described in the paper: a
simulated IoT sensing layer, an edge AI disease-detection layer, a
multi-modal fusion engine, and an early-warning/alerting system with a
live web dashboard.

It runs in **DEMO_MODE** out of the box — no camera, no sensors, no
trained model needed. You'll see simulated sensor readings, mock (but
realistic) disease predictions, real fusion math, and real alerts
flowing through the whole pipeline. When you have a dataset, you can
switch to real training + inference with one config change.

```
crop-disease-warning-system/
├── config.py              # all thresholds/weights/settings in one place
├── main.py                # runs the full sense -> infer -> fuse -> alert loop
├── requirements.txt
├── sensors/
│   └── sensor_simulator.py   # Sensing Layer (simulated DHT22, soil, leaf wetness)
├── edge_ai/
│   ├── model.py            # MobileNetV3-Small model definition
│   ├── train.py            # training + INT8 quantization -> .tflite
│   └── infer.py            # real + demo inference
├── fusion/
│   └── fusion_engine.py    # R_total = w_v * P_disease + w_e * F_env
├── alerts/
│   └── alert_manager.py    # prioritization, message generation, delivery
├── dashboard/
│   ├── app.py               # Flask app
│   └── templates/index.html # live dashboard UI
└── logs/                    # CSV logs (created automatically when you run it)
```

---

## Part 1 — Setting up VS Code (first time)

1. **Install VS Code**: download from https://code.visualstudio.com and install it.
2. **Install Python**: download from https://python.org/downloads (3.10+ recommended).
   During install on Windows, tick **"Add python.exe to PATH"**.
3. Open VS Code, go to the **Extensions** icon on the left sidebar (four squares),
   search for **"Python"** (by Microsoft), and click **Install**.

## Part 2 — Open the project

1. Unzip/copy the `crop-disease-warning-system` folder somewhere on your computer.
2. In VS Code: **File → Open Folder…** and select `crop-disease-warning-system`.
3. Open a terminal inside VS Code: **Terminal → New Terminal** (or `` Ctrl+` ``).
   This terminal opens already inside your project folder — that's what you want.

## Part 3 — Create a virtual environment

A virtual environment keeps this project's Python packages separate from
everything else on your computer. In the VS Code terminal:

```bash
python -m venv venv
```

Activate it:

- **Windows (PowerShell):** `venv\Scripts\Activate.ps1`
- **Windows (cmd.exe):** `venv\Scripts\activate.bat`
- **macOS / Linux:** `source venv/bin/activate`

You'll know it worked because your terminal prompt now starts with `(venv)`.

> If VS Code pops up a message like *"Select a Python Interpreter"*, choose
> the one inside `venv` (VS Code usually detects and offers it automatically —
> press `Ctrl+Shift+P`, type "Python: Select Interpreter", and pick the
> `venv` one if it isn't already selected).

## Part 4 — Install dependencies

For the demo (no training, no real model) you only need Flask:

```bash
pip install Flask
```

If you want the full stack including real model training later, install everything:

```bash
pip install -r requirements.txt
```

(TensorFlow is a big download — it's fine to skip it until you're ready
to train on a real dataset.)

## Part 5 — Run the demo

Open **two terminals** in VS Code (click the `+` icon in the terminal panel
to split/add a second one).

**Terminal 1 — run the sensing/inference/alert loop:**
```bash
python main.py
```
You'll see sensor readings and predictions print every few seconds, and
full alert boxes print whenever the fused risk score crosses a threshold.
Press `Ctrl+C` to stop it.

**Terminal 2 — run the live dashboard:**
```bash
python dashboard/app.py
```
Then open **http://127.0.0.1:5000** in your browser. It auto-refreshes
every 3 seconds and shows sensor readings, the current risk score, a
live chart, and the alert feed — leave `main.py` running in Terminal 1
so there's data flowing in.

That's it — the full pipeline from the paper (Sensing → Edge AI →
Fusion → Early Warning → Dashboard) is running on your machine.

---

## Switching to real training + inference

1. Get a labeled leaf-image dataset, e.g. PlantVillage on Kaggle:
   https://www.kaggle.com/datasets/emmarex/plantdisease
2. Arrange it as:
   ```
   data/train/healthy/*.jpg
   data/train/early_blight/*.jpg
   data/val/healthy/*.jpg
   data/val/early_blight/*.jpg
   ...
   ```
   (folder names = class names; must match `DISEASE_CLASSES` in `config.py`,
   or just update that list to match your folders).
3. Install the full requirements: `pip install -r requirements.txt`
4. Train and export a quantized edge model:
   ```bash
   python edge_ai/train.py --data_dir data --epochs 20
   ```
   This produces `models/crop_disease_model.tflite`.
5. In `config.py`, set `DEMO_MODE = False`. `main.py` will now load your
   real model. To feed it real images instead of the sample folder, point
   `run_cycle()` calls at actual captured images (e.g. from a webcam or
   Raspberry Pi camera module).

---

## Where each part of the paper maps to code

| Paper section | Code |
|---|---|
| III-A-1 Sensing Layer | `sensors/sensor_simulator.py` |
| III-A-2 Edge Intelligence Layer (preprocessing, inference, decision logic) | `edge_ai/infer.py`, `main.py` |
| III-A-3 Communication Layer | `alerts/alert_manager.py` (channel stubs), `dashboard/app.py` |
| III-A-4 Application Layer | `dashboard/` |
| III-B Edge AI Model Design (MobileNetV3-Small, pruning/quantization) | `edge_ai/model.py`, `edge_ai/train.py` |
| III-C Multi-Modal Data Fusion (R_total formula) | `fusion/fusion_engine.py` |
| III-D Early Warning Mechanism (prioritization, messages, delivery) | `alerts/alert_manager.py` |

## Customizing

All of the paper's tunable numbers (fusion weights `w_v`/`w_e`, alert
thresholds, disease-favorable environmental ranges, disease classes) live
in one place: **`config.py`**. Change a number there and every module
picks it up automatically.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/dhivyalakshmi188/crop-disease-warning-system.git
cd crop-disease-warning-system
```

### 2. Create a Python Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows PowerShell:**
```powershell
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

For the lightweight dashboard and demo pipeline:

```bash
pip install Flask==3.0.3
```

For the full AI inference environment:

```bash
pip install -r requirements.txt
```

### 4. Run the Application

Start the main project pipeline:

```bash
python main.py
```

In a separate terminal, activate the virtual environment and start the Flask dashboard:

```bash
python dashboard/app.py
```

### 5. Open the Dashboard

Visit the following address in your browser:

```text
http://127.0.0.1:5000
```

**Note:** The project supports a software-based demonstration using simulated IoT sensor readings. Physical IoT hardware is not required for the demonstration.

## System Architecture

```mermaid
flowchart TD
    A["Simulated IoT Sensors<br/>Temperature, Humidity, Soil"]
    B["Edge AI<br/>OpenCV + MobileNetV3-Small"]
    C["Data Fusion Engine<br/>Visual and Environmental Risk"]
    D["Early Warning System<br/>Risk Assessment and Alerts"]
    E["Flask Web Dashboard<br/>Monitoring and Visualisation"]

    A --> C
    B --> C
    C --> D
    D --> E
```
## Project Screenshots

### 1. Main Dashboard
![Crop Disease Early Warning System Dashboard](screenshots/dashboard.png)

### 2. Disease Prediction
![Disease Prediction Result](screenshots/disease-prediction.png)

### 3. Risk Alert
![Crop Disease Risk Alert](screenshots/risk-alert.png)

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Computer Vision | OpenCV |
| AI / Deep Learning | TensorFlow, TensorFlow Lite |
| AI Model | MobileNetV3-Small |
| Backend | Flask |
| Database | SQLite |
| Frontend | HTML, CSS, JavaScript |
| Sensor Simulation | Python, CSV |
| Data Processing | NumPy, Pandas |
| Development Environment | Visual Studio Code |
| Version Control | Git and GitHub |

## Key Features

- Crop leaf image processing using computer vision.
- AI-based crop disease prediction.
- TensorFlow Lite model for lightweight inference.
- Simulated IoT environmental sensor monitoring.
- Combined visual and environmental risk assessment.
- Early warning alerts for potential crop disease risks.
- Web-based monitoring dashboard.
- SQLite-based data storage.
- PDF and CSV report generation.

## AI Model and Training Methodology

### 1. Model Architecture

The system uses MobileNetV3-Small as its proposed lightweight convolutional neural network architecture for crop disease classification.

The model is initialized with ImageNet-pretrained weights and adapted through transfer learning for crop disease recognition.

The classification architecture consists of:

- Input image dimensions: 224 × 224 × 3.
- MobileNetV3-Small feature extraction backbone.
- Global Average Pooling.
- Dropout layer (0.2).
- Dense classification layer with Softmax activation.

### 2. Image Processing

Input images are converted to RGB format and resized to 224 × 224 pixels before inference.

The MobileNetV3 preprocessing function is incorporated into the model architecture to prepare image inputs for feature extraction.

### 3. Model Training

The training pipeline supports labeled crop leaf image datasets organized into training and validation directories.

Training augmentation includes:

- Random rotation.
- Width and height shifting.
- Horizontal flipping.
- Random zoom.
- Brightness variation.

The model uses the Adam optimizer and categorical cross-entropy loss with label smoothing.

Early stopping and learning-rate reduction callbacks are included to support training management.

### 4. TensorFlow Lite Deployment

The training pipeline exports the trained Keras model into TensorFlow Lite format.

The TensorFlow Lite model is loaded by the inference module to support lightweight model execution.

### 5. Disease Prediction

The inference module produces:

- Predicted disease class.
- Prediction confidence.
- Inference latency in milliseconds.

The highest-scoring output class is selected as the predicted disease category.

### 6. Demonstration Mode

The project includes a demonstration mode that does not require a trained model or camera.

In this mode, disease predictions are generated using weighted randomized selection. These predictions are intended to demonstrate the complete software pipeline and are not actual AI model predictions.

The real inference mode uses the trained TensorFlow Lite model.