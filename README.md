# IoT-Based Intelligent Crop Disease Early Warning System Using Edge AI

A software-simulated crop disease early warning system that combines computer vision, MobileNetV3-Small deep learning, simulated IoT sensor readings, multi-modal risk fusion, and automated alerts.

The system supports two operating modes:

- **Demo mode:** Uses simulated environmental readings and demonstration predictions to show the complete application workflow.
- **Real inference mode:** Uses a trained MobileNetV3-Small TensorFlow Lite model to classify crop leaf images and calculate disease risk using environmental sensor simulations.

The project currently supports four crop disease classes:

1. Pepper Bell Bacterial Spot
2. Pepper Bell Healthy
3. Potato Early Blight
4. Potato Late Blight

The application includes a Flask monitoring dashboard, SQLite database, alert management, and PDF/CSV report generation.

**Note:** Environmental readings are simulated. The current implementation does not connect to physical IoT hardware.

```
crop-disease-warning-system/
├── alerts/
│   └── alert_manager.py          # Alert prioritization and notification generation
├── dashboard/
│   ├── app.py                    # Flask web application and API endpoints
│   └── templates/
│       └── index.html            # Interactive crop monitoring dashboard
├── data/                         # Dataset and sample crop leaf images
├── edge_ai/
│   ├── model.py                  # MobileNetV3-Small model architecture
│   ├── train.py                  # Model training and TensorFlow Lite export
│   └── infer.py                  # Crop disease prediction using the trained model
├── evaluation/
│   ├── classification_report.txt # Model performance metrics
│   └── confusion_matrix.png      # Visual representation of classification results
├── fusion/
│   └── fusion_engine.py          # Combines visual and environmental risk scores
├── logs/                         # CSV logs and SQLite database (generated at runtime)
├── models/
│   ├── crop_disease_model.keras  # Trained Keras model
│   ├── crop_disease_model.tflite # Float32 TensorFlow Lite model
│   └── class_names.json          # Supported disease class labels
├── reports/
│   ├── csv_exporter.py           # Exports monitoring and alert records to CSV
│   └── report_generator.py       # Generates PDF system reports
├── sensors/
│   └── sensor_simulator.py       # Simulates environmental sensor readings
├── database.py                   # SQLite database creation and data management
├── evaluation_report.py          # Evaluates the trained model on validation data
├── config.py                     # Central configuration, thresholds and risk weights
├── main.py                       # Runs the complete disease warning pipeline
└── requirements.txt              # Python project dependencies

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

Install all required project dependencies:

```bash
pip install -r requirements.txt
```

## Part 5 — Run the demo

Open **two terminals** in VS Code (click the `+` icon in the terminal panel to open a second terminal).

### Terminal 1 — Run the sensing, inference, and alert loop

Run the following command:

```bash
python main.py
```

This starts the crop disease monitoring pipeline. You will see simulated sensor readings, disease predictions, risk scores, and alerts printed in the terminal.

Keep Terminal 1 running.

---

### Terminal 2 — Run the Flask web dashboard

Open a second terminal in VS Code and run:

```bash
python dashboard/app.py
```

Once the Flask server starts, open the following address in your browser:

http://127.0.0.1:5000

The dashboard displays sensor readings, disease risk scores, monitoring charts, and alert history.

Keep both terminals running while using the application.

To stop the application, press `Ctrl + C` in each terminal.

The complete software pipeline — Sensing → Edge AI → Data Fusion → Early Warning → Dashboard — is now running.

---

## Training and Real Model Inference

The project includes a trained MobileNetV3-Small model that supports four classes:

1. Pepper Bell Bacterial Spot
2. Pepper Bell Healthy
3. Potato Early Blight
4. Potato Late Blight

The trained model is available in:

- `models/crop_disease_model.keras`
- `models/crop_disease_model.tflite`

To train the model again using your own dataset:

1. Organize the dataset into training and validation folders. Each class must have its own subfolder, using the exact class names defined in `config.py`.
2. Install dependencies using `pip install -r requirements.txt`.
3. Run the training script:

   ```bash
   python edge_ai/train.py --data_dir data --epochs 20

## Where each part of the paper maps to code

| Paper section | Code |
|---|---|
| III-A-1 Sensing Layer | `sensors/sensor_simulator.py` |
| III-A-2 Edge Intelligence Layer (preprocessing, inference, decision logic) | `edge_ai/infer.py`, `main.py` |
| III-A-3 Communication Layer | `alerts/alert_manager.py` (channel stubs), `dashboard/app.py` |
| III-A-4 Application Layer | `dashboard/` |
| III-B Edge AI Model Design (MobileNetV3-Small, transfer learning and TensorFlow Lite export) | `edge_ai/model.py`, `edge_ai/train.py` |
| III-C Multi-Modal Data Fusion (R_total formula) | `fusion/fusion_engine.py` |
| III-D Early Warning Mechanism (prioritization, messages, delivery) | `alerts/alert_manager.py` |

## Customizing

All of the paper's tunable numbers (fusion weights `w_v`/`w_e`, alert
thresholds, disease-favorable environmental ranges, disease classes) live
in one place: **`config.py`**. Change a number there and every module
picks it up automatically.


## System Architecture

```mermaid
flowchart TD
    A["Simulated IoT Sensors<br/>Temperature, Humidity, Soil Moisture, Leaf Wetness"]
    B["Edge AI<br/>OpenCV + MobileNetV3-Small"]
    C["Data Fusion Engine<br/>Visual and Environmental Risk"]
    D["Early Warning System<br/>Risk Assessment and Alerts"]
    E["Flask Web Dashboard<br/>Live Monitoring"]
    F["SQLite Database<br/>System Logs and Alert History"]
    G["PDF and CSV Reports<br/>Monitoring and Alert Records"]

    A --> C
    B --> C
    C --> D
    D --> E
    D --> F
    E --> F
    F --> G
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

## Model Evaluation Results

The trained MobileNetV3-Small model was evaluated using a held-out validation dataset containing 736 crop leaf images across four classes.

### Overall Performance

| Metric | Result |
|---|---:|
| Validation Images | 736 |
| Correct Predictions | 733 |
| Incorrect Predictions | 3 |
| Validation Accuracy | **99.59%** |

### Class-wise Performance

| Disease Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Pepper Bell Bacterial Spot | 98.52% | 100.00% | 99.26% |
| Pepper Bell Healthy | 100.00% | 99.32% | 99.66% |
| Potato Early Blight | 100.00% | 100.00% | 100.00% |
| Potato Late Blight | 100.00% | 97.50% | 98.73% |

### Evaluation Files

- `evaluation/classification_report.txt` – Detailed classification metrics.
- `evaluation/confusion_matrix.png` – Confusion matrix visualization.

**Note:** These results represent performance on the available validation dataset. They do not guarantee the same accuracy under real-world agricultural field conditions.