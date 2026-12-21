# 🕷 Spider-Sense AI

**Neural Threat Intelligence Console & Adversarial ML Security Workbench**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1.3-000000?style=flat-square&logo=flask&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-15%2F15%20Passing-10B981?style=flat-square)
![Defense](https://img.shields.io/badge/PGD--8%20%40%20%CE%B5%3D0.35-0.0%25%20%E2%86%92%2094.7%25-59629E?style=flat-square)

**Spider-Sense AI** is an interactive **Red-Team vs. Blue-Team Adversarial Machine Learning platform** built with Flask, TensorFlow/Keras, and the **WebWeave Acrylic HUD** (`#A15555` × `#59629E`). It turns handwritten digit classification into a live neural threat intelligence console—allowing users to inspect prediction margins, launch white-box and black-box adversarial attacks (*Villains*), and defend models in real time with **Web Shield** (Adversarial Training + Feature Squeezing + Anomaly Detection).

---

## 📊 Quantitative Robustness Benchmarks

Measured via [`evaluate.py`](evaluate.py) (`--dataset mnist --samples 300`) comparing the unshielded **Baseline CNN** (`spider_sense_model.keras`) against **Feature Squeezing**, the **Adversarially Trained Hardened CNN** (`spider_sense_shielded.keras`), and **Full Web Shield** (Hardened CNN + Feature Squeezing):

### 1. Model Robustness Matrix (MNIST Test Set, `n = 300`)

| Attack Scenario | $\varepsilon$ | Baseline CNN | Feature Squeezing | Shield Catch Rate | Hardened CNN | **Full Web Shield** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Clean (No Attack)** | `-` | `99.3%` | `98.7%` | `2.7%` *(FP)* | `99.0%` | **`96.7%`** |
| **Green Goblin (FGSM)** | `0.15` | `83.7%` | `96.0%` | `100.0%` | `98.3%` | **`98.0%`** |
| **Doc Ock (PGD-8)** | `0.15` | `62.3%` | `95.7%` | `100.0%` | `98.0%` | **`98.7%`** |
| **Electro (Noise)** | `0.15` | `100.0%` | `99.3%` | `100.0%` | `98.7%` | **`99.0%`** |
| **Green Goblin (FGSM)** | `0.25` | `53.0%` | `92.7%` | `100.0%` | `96.0%` | **`97.3%`** |
| **Doc Ock (PGD-8)** | `0.25` | `7.7%` | `92.3%` | `100.0%` | `96.0%` | **`97.3%`** |
| **Electro (Noise)** | `0.25` | `99.3%` | `99.0%` | `100.0%` | `99.0%` | **`99.0%`** |
| **Green Goblin (FGSM)** | `0.35` | `31.3%` | `84.3%` | `100.0%` | `93.0%` | **`95.0%`** |
| **Doc Ock (PGD-8)** | `0.35` | **`0.0%`** | `80.7%` | `100.0%` | `89.7%` | **`94.7%`** |
| **Electro (Noise)** | `0.35` | `99.0%` | `98.7%` | `100.0%` | `96.7%` | **`90.3%`** |

> **Key Takeaway:** Under an iterative **Doc Ock PGD-8 ($\varepsilon = 0.35$)** attack, the baseline CNN collapses from `99.3%` to **`0.0%`**. Arming **Full Web Shield** restores accuracy to **`94.7%`** while achieving a **`100.0%` anomaly catch rate** across FGSM, PGD-8, and random noise stress tests (with only `2.7%` false-positive flag rate on clean inputs).

### 2. Adversarial Training Convergence ([`train.py`](train.py))

Trained on `60,000` MNIST training images (`6 epochs`, 50% clean + 50% mixed-$\varepsilon$ PGD-3 adversarial batches with $\varepsilon \in [0.05, 0.35]$) and evaluated on all `10,000` held-out MNIST test images (`135.03s` on CPU):

- **Epoch 1 → Epoch 6 Clean Train Accuracy:** `93.64%` → `98.74%`
- **Epoch 1 → Epoch 6 Adversarial Train Accuracy:** `65.45%` → **`91.86%`**
- **Held-Out 10K MNIST Clean Accuracy:** **`98.43%`**
- **Held-Out 10K MNIST FGSM ($\varepsilon = 0.25$) Accuracy:** **`93.11%`**

### 3. Flask API Health & Latency Scorecard

| Endpoint / Security Check | Status | Latency (CPU) |
| --- | --- | ---: |
| `GET /` + HTTP Security Headers (`nosniff`, `DENY`, `no-store`) | `200 (OK)` | `--` |
| `POST /predict` (`shield=True`) | `200` | `298.0 ms` |
| `POST /attack` (`fgsm`, `shield=True`) | `200` | `316.6 ms` |
| `POST /attack` (`pgd`, `8 steps`, `shield=True`) | `200` | `345.7 ms` |
| `POST /attack` (`targeted`, `8 steps`, `shield=True`) | `200` | `305.3 ms` |
| `POST /attack` (`noise`, `shield=True`) | `200` | `179.1 ms` |
| Malformed Payload & Bounds Rejection | `3/3 -> 400` | `--` |

---

## 🏗 System Architecture

```text
HTML5 Neural Scanner (280x280 Canvas + Ink Coverage Gate)
        │  base64 PNG
        ▼
In-Memory Preprocessor (20x20 Bounding-Box Crop -> 28x28 Centered Tensor)
        │
        ├──► POST /predict ──► Baseline CNN (spider_sense_model.keras)
        │                             │ (if Web Shield ACTIVE)
        │                             ▼
        │                      Web Shield Dual Defense
        │                      ├─ Haze Stripping + 3x3 Median Filter
        │                      ├─ L1 Divergence Anomaly Detector
        │                      └─ Hardened CNN (spider_sense_shielded.keras)
        │
        └──► POST /attack  ──► Multi-Villain Arsenal
                               ├─ Green Goblin (FGSM, 1-step)
                               ├─ Doc Ock (Iterative L∞ PGD, 2-20 steps)
                               ├─ Mysterio (Targeted PGD, digit 0-9)
                               └─ Electro (Gaussian + Impulse Noise)
                                      │
                                      ▼
                               Oracle Report + 3/4-Panel Visual Diff + Operation Archive
```

---

## ✨ Core Features

- **Project Pulse (Live Telemetry Bar):** Real-time severity cards for `Threat Level`, `Threat Score`, `Web Shield` (`STANDBY` / `ACTIVE`), and `Current Villain`.
- **Project Neural Scanner:** Responsive `280×280` canvas (mouse + touch) with coordinate scaling, live `Ink Coverage` & `Observation Quality` gating, alignment reticle ticks, and scan-sweep animation.
- **Multi-Villain Attack Arsenal (`/attack`):**
  - **Green Goblin (`fgsm`)**: Single-step $L_\infty$ gradient sign perturbation (`tf.GradientTape`).
  - **Doc Ock (`pgd`)**: Multi-step iterative $L_\infty$ Projected Gradient Descent (`steps = 2–20`) with random start jitter.
  - **Mysterio (`targeted`)**: Targeted iterative PGD minimizing loss toward a chosen `target_digit` (`0–9`) with hijack tracking.
  - **Electro (`noise`)**: Non-gradient Gaussian + sparse impulse black-box noise stress test.
- **Web Shield Defense Engine (Phase 1 + Phase 2):**
  - Combines **Feature Squeezing** (background perturbation haze suppression + `3×3` median spatial smoothing), **L1 Probability Divergence** anomaly detection, and **PGD-Hardened CNN weights** (`spider_sense_shielded.keras`).
  - Displays side-by-side **4-panel visual diff** (`Clean 28×28`, `Perturbation Heatmap`, `Adversarial`, `Web Shield Restored`) and confidence trajectory bars.
- **WebWeave Acrylic HUD (`#A15555` × `#59629E`):** Dual-tone frosted acrylic glassmorphism with geometric web lattice, tactile micro-grain overlay, monochrome vector HUD icons, inline SVG favicon, and custom icon specs in [docs/ICON_DESIGN_GUIDE.md](docs/ICON_DESIGN_GUIDE.md).
- **AppSec Hardening:** In-memory image processing (`io.BytesIO`), `2 MB` request limit (`413` JSON handler), `4M`-pixel PIL decompression-bomb guard, strict base64 data-URL validation, sliding-window per-IP rate limiting, HTTP security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Cache-Control: no-store`), and XSS-safe DOM updates (`textContent`).

---

## 📁 Project Structure

```text
Spider-Sense AI/
├── app.py                        # Flask server, preprocessing, multi-villain /attack & Web Shield
├── train.py                      # Reproducible baseline & PGD-3 adversarial training pipeline
├── evaluate.py                   # Terminal 3-way robustness scorecard & API latency/health CLI
├── spider_sense_model.keras      # Baseline 28x28x1 CNN digit classifier (~225K params)
├── spider_sense_shielded.keras   # Adversarially hardened Web Shield CNN (98.43% clean / 93.11% FGSM)
├── requirements.txt              # Pinned Python dependencies
├── templates/
│   └── index.html                # WebWeave Acrylic Threat Intelligence Console
├── static/
│   ├── script.js                 # Canvas capture, HUD telemetry, Pulse, Oracle & Archive
│   ├── style.css                 # #A15555 x #59629E frosted acrylic HUD styles
│   └── images/
│       └── icons/                # Drop-in directory for custom SVG HUD icons
├── docs/
│   └── ICON_DESIGN_GUIDE.md      # SVG viewBox, stroke & color specs for custom icons
├── uploads/                      # Reserved for future real-world image upload workflows
└── tests/
    └── test_app.py               # 15 automated unit tests (security, attacks, shield, train/eval)
```

---

## 🚀 Local Setup & Usage

### 1. Environment Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Web Console

```powershell
# Standard production-safe run (debug off by default, binds 127.0.0.1:5000)
.\venv\Scripts\python.exe app.py

# Optional local development debug mode
$env:FLASK_DEBUG="1"
.\venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000` in your browser.

### 3. Train & Benchmark via CLI

```powershell
# Re-train adversarially hardened Web Shield model on MNIST
.\venv\Scripts\python.exe train.py --mode shielded --epochs 6 --pgd-steps 3

# Run 3-way robustness & API latency scorecard in terminal
.\venv\Scripts\python.exe evaluate.py --dataset mnist --samples 300

# Run automated unit test suite (15/15 tests)
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 🗺 Roadmap

- [x] **Web Shield Defense (Phase 1):** Feature squeezing, background haze suppression & L1 divergence anomaly detector.
- [x] **Multi-Villain Attack Suite:** Green Goblin (FGSM), Doc Ock (Iterative PGD), Mysterio (Targeted PGD), and Electro (Noise Stress).
- [x] **Web Shield Defense (Phase 2) & CLI Eval:** Adversarially hardened CNN (`train.py`) + terminal robustness scorecard (`evaluate.py`).
- [ ] **Real-World Image Upload Mode:** Extend beyond `28×28` canvas digits to uploaded real-world vision benchmarks (`uploads/`).
- [ ] **Exportable Threat Reports:** Downloadable JSON/Markdown session reports from Operation Archive.
