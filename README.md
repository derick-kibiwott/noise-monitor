<div align="center">

# 🔊 Smart Urban Noise Monitor

**AI-powered urban sound classification, loudness estimation, and zone-aware noise pollution enforcement.**

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗_Transformers-FFD21E?style=for-the-badge&logoColor=black)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)
![Status](https://img.shields.io/badge/status-active-brightgreen?style=for-the-badge)

_Upload a clip or record live. Get the sound source, the dB(A) level, and a compliance verdict in seconds._

</div>

---

## Features

|     | Feature                      | Description                                                                     |
| --- | ---------------------------- | ------------------------------------------------------------------------------- |
| 🎙️  | **Flexible Audio Input**     | Upload a file or record straight from your microphone                           |
| ✂️  | **Smart Clipping**           | Automatically trims audio to a max of **5.0 s**, resampled to **16 kHz mono**   |
| 📏  | **Loudness Estimation**      | RMS energy → dBFS → calibrated **dB(A)** (clamped 30–120)                       |
| 🧠  | **AI Source Classification** | Audio Spectrogram Transformer (AST) grouping 527 labels into 6 urban categories |
| 🏙️  | **Zone-Aware Rules**         | Compliance checks against tiered limits for each type of zone                   |
| 📝  | **Live Logging**             | Every reading saved to `noise_logs.csv`; latest 10 shown in the dashboard       |

---

## How It Works

```
 ┌──────────────┐   ┌────────────────┐   ┌───────────────────┐   ┌──────────────────┐
 │  Upload or   │ → │  Trim to 5 s   │ → │  RMS → dBFS       │ → │  AST classifier  │
 │  Microphone  │   │  16 kHz mono   │   │  + 79.2 offset    │   │  (6 categories)  │
 └──────────────┘   └────────────────┘   └───────────────────┘   └────────┬─────────┘
                                                                          ↓
                                         ┌───────────────────┐   ┌──────────────────┐
                                         │  noise_logs.csv   │ ← │  Zone compliance │
                                         │  + Gradio table   │   │  check           │
                                         └───────────────────┘   └──────────────────┘
```

### 🔉 Loudness Calibration

```
dB(A) = dBFS + 79.2        # clamped to the range [30, 120]
```

### 🏷️ Sound Categories

- 🚗 Traffic & Vehicles
- 🚨 Emergency Siren / Alarm
- 🏗️ Construction / Heavy Machinery
- 👥 Human Activity / Crowd
- 🐦 Animal & Nature
- 🌆 General Ambient Noise

---

## 🏙️ Zone Noise Limits

Evaluated under `"Clear"` weather conditions.

| Zone                 |    Limit     | Extra Rules                                         |
| -------------------- | :----------: | --------------------------------------------------- |
| 🏫 School Zone       | **55 dB(A)** | Immediate flag for construction machinery or sirens |
| 🏠 Residential       | **55 dB(A)** | Immediate flag for construction machinery or sirens |
| 🛍️ Market / CBD      | **65 dB(A)** | –                                                   |
| 🛣️ Highway / Traffic | **75 dB(A)** | –                                                   |
| 🏭 Industrial Area   | **85 dB(A)** | –                                                   |

---

## 📁 Project Structure

```
noise-monitor/
├── app.py              # Gradio dashboard + acoustic analysis engine
├── setup_project.py    # One-command setup (deps + model directory)
├── setup_model.py      # Exports pretrained AST weights locally
├── requirements.txt    # Python dependencies
├── dataset/            # Sample clips for testing / future fine-tuning
├── .gitignore
└── README.md
```

> `models/`, `venv/`, `temp_5s_clip.wav`, and `noise_logs.csv` are git-ignored to keep the repo lightweight.

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/derick-kibiwott/noise-monitor.git
cd noise-monitor
```

### 2. Create the virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

```bash
venv\Scripts\activate
```

### 4. Run the setup script

Installs dependencies and builds the local model directory (`./models/urban-noise-ast-v1`):

```bash
python setup_project.py
```

<details>
<summary><b>Prefer manual setup?</b></summary>

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
python setup_model.py
```

</details>

### 3. Launch the dashboard

```bash
python app.py
```

Then open the local URL printed in your terminal (usually `http://127.0.0.1:7860`).

---

## 📦 Requirements

`transformers` · `torch` · `librosa` · `numpy` · `gradio` · `soundfile` · `pandas`

---

## 🗺️ Roadmap

- [x] Upload and microphone input
- [x] dB(A) estimation with calibration offset
- [x] 6-category urban source classification
- [x] Zone-aware compliance checks
- [x] CSV logging and live table
- [ ] Fine-tune the model on custom clips in `dataset/`
- [ ] Live chart of logged dB(A) spikes in the dashboard
- [ ] Weather-aware thresholds (currently fixed to `"Clear"`)

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/amazing-idea`
3. Commit your changes: `git commit -m "Add amazing idea"`
4. Push the branch: `git push origin feature/amazing-idea`
5. Open a Pull Request

---

## 📄 License

Distributed under the MIT License. Add a `LICENSE` file to make it official.

---
