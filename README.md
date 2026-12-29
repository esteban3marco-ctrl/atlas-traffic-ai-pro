<p align="center">
  <img src="https://img.shields.io/badge/tests-304-brightgreen" alt="Tests">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/YOLOv8-ultralytics-00FFFF?logo=yolo" alt="YOLO">
  <img src="https://img.shields.io/badge/LSTM-TensorFlow-FF6F00?logo=tensorflow" alt="LSTM">
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv" alt="OpenCV">
  <img src="https://img.shields.io/badge/SUMO-TraCI-green" alt="SUMO">
  <img src="https://img.shields.io/badge/ONNX-Runtime-005CED" alt="ONNX">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
</p>

# ATLAS Traffic AI Pro

### AI-powered smart city traffic management integrating 5 ML models

ATLAS (Adaptive Traffic Light Automation System) is a prototype for intelligent traffic control that combines computer vision, deep reinforcement learning, and multi-agent coordination. The agents are trained in the SUMO traffic simulator.

**So far ATLAS has only been tested in simulation, not at a real junction.**

### Simulation benchmark

One simulated signalised junction in SUMO, eight scenarios. The number is what a driver suffers: **mean waiting time per vehicle, in seconds**, as written by SUMO itself (`tripinfo`), including vehicles that had not finished when the hour ended. Lower is better. Mean ± standard deviation over 5 seeds the model never saw, one simulated hour each, with 5 % sensor noise.

| Method | simple | simple_hora_punta | noche | hora_punta | simple_emergencias | complejo | avenida | cruce_t |
|---|---|---|---|---|---|---|---|---|
| ATLAS (Dueling Double DQN) | **4.3 ± 0.1** | **4.3 ± 0.1** | **3.8 ± 0.2** | **24.9 ± 0.2** | 4.2 ± 0.1 | 5.4 ± 0.1 | **4.0 ± 0.1** | **5.1 ± 0.2** |
| Max pressure | 4.6 ± 0.2 | 4.4 ± 0.1 | 4.7 ± 0.1 | 29.6 ± 0.4 | 4.4 ± 0.1 | 5.4 ± 0.1 | 4.3 ± 0.1 | 5.2 ± 0.1 |
| Webster (fixed plan from counted flows) | 4.6 ± 0.1 | 4.8 ± 0.0 | 4.6 ± 0.1 | 27.4 ± 0.2 | **4.1 ± 0.1** | **5.3 ± 0.1** | 4.0 ± 0.0 | 5.2 ± 0.3 |
| Actuated | 5.3 ± 0.1 | 4.7 ± 0.1 | 7.4 ± 0.4 | 36.6 ± 0.8 | 5.7 ± 0.0 | 5.7 ± 0.1 | 4.4 ± 0.1 | 5.5 ± 0.1 |
| Fixed time, 42 s greens | 12.1 ± 0.2 | 12.0 ± 0.1 | 13.0 ± 0.3 | 43.1 ± 0.1 | 11.0 ± 0.2 | 15.5 ± 0.6 | 13.8 ± 0.9 | 12.0 ± 0.1 |
| Network's own fixed program | 11.5 ± 0.2 | 11.5 ± 0.1 | 12.2 ± 0.1 | 42.0 ± 0.1 | 10.6 ± 0.0 | 14.1 ± 0.2 | 13.8 ± 0.5 | 11.2 ± 0.2 |

How to read it:

- Against fixed timing, every adaptive method cuts the wait to roughly a third while the junction is not saturated. That part is easy and is not special to ATLAS.
- Against the classic adaptive methods, ATLAS is level with them when traffic is light (differences of 0.1 to 0.3 s are inside the noise) and ahead when the junction is saturated (`hora_punta`: 24.9 s against 27.4 s for Webster and 29.6 s for max pressure) or nearly empty (`noche`).
- In the scenarios with emergency vehicles, ATLAS holds them at a red for fewer decision steps than any other method.

What these numbers are not:

- They are simulation, on one junction, with regular arrivals. Nothing here has run at a real junction.
- This table is one junction on its own. Several junctions feeding each other are measured separately, in the next section.
- The model was picked from two training runs by its result on separate validation seeds; the table uses different seeds.

Every method goes through the same environment: same seeds, same 3 s yellow and 1 s all-red, same 10 s minimum green, a decision every 5 s, and the same noisy readings. Reproduce it with:

```bash
python benchmark.py --scenarios simple hora_punta --checkpoint ATLAS=checkpoints_v2/atlas_v2.pt
```

Raw results: [`benchmarks/`](benchmarks). Training code: [`train.py`](train.py). Training log: [`checkpoints_v2/training_log.txt`](checkpoints_v2/training_log.txt).

<!-- several-junctions:start -->
### Several junctions

The same measure (mean waiting time per vehicle, seconds, 5 unseen seeds, one simulated hour, 5 % sensor noise) on networks where the signals feed each other: two junctions in a row (`doble`), an arterial of four (`arteria4`) and a 3x3 grid (`malla3x3`), each at normal and peak demand.

| Method | doble | arteria4 | arteria4_punta | malla3x3 | malla3x3_punta |
|---|---|---|---|---|---|
| ATLAS, coordinated (sees its neighbours) | 4.7 ± 0.1 | 8.1 ± 0.3 | 9.7 ± 0.2 | **11.9 ± 0.9** | **11.8 ± 0.7** |
| ATLAS, single-junction model at every signal | 7.7 ± 0.4 | 11.6 ± 0.2 | 19.9 ± 0.4 | 16.9 ± 0.5 | 17.7 ± 0.1 |
| Max pressure | 7.1 ± 0.4 | 11.8 ± 0.2 | 24.5 ± 0.5 | 17.2 ± 0.7 | 20.1 ± 0.7 |
| Webster (fixed plan from counted flows) | 10.3 ± 0.1 | 16.3 ± 0.1 | 18.3 ± 0.2 | 21.4 ± 0.1 | 20.0 ± 0.1 |
| Actuated | 8.0 ± 0.2 | 12.8 ± 0.3 | 19.0 ± 0.2 | 16.0 ± 0.3 | 18.4 ± 0.4 |
| Green wave (coordinated fixed time) | **4.7 ± 0.1** | **8.1 ± 0.1** | **8.4 ± 0.1** | 17.5 ± 0.1 | 18.2 ± 0.2 |
| Network's own fixed program | 14.7 ± 0.1 | 29.8 ± 0.2 | 35.7 ± 0.2 | 26.5 ± 0.1 | 34.4 ± 0.2 |

How to read it:

- **Copying the single-junction model to every signal is not coordination.** It does about as well as actuated control or max pressure, and all three lose clearly to a plain green wave on the arterial. A signal that only looks at its own junction keeps breaking up the platoons its neighbour sends.
- **The coordinated model** is one network shared by all signals. Each signal sees its own junction plus 20 numbers about its neighbours (is the junction upstream feeding me now, how long is its queue, how much room is left on the street my traffic leaves by), and is charged for part of its neighbours' delay. On the grid it cuts the wait by about a quarter to a third against the best classic method (11.9 s against 16.0 s, and 11.8 s against 17.7 s at peak).
- **On the arterial it only draws with the green wave, and loses at peak.** At normal demand the two are level (8.1 s each); at peak the green wave is still ahead (8.4 s against 9.7 s). A fixed plan with the right offsets is very hard to beat on one straight street with steady traffic. The coordinated model does beat every method that adapts junction by junction.
- In every network, the unseen one below included, the coordinated model holds emergency vehicles at a red for fewer steps than any other method.

**A network it has never seen.** The coordinated model was trained on the network shapes above (with other seeds and other traffic volumes). To see what it had really learned, it was also run on a 2x4 grid with 300 m between signals that took no part in training (3 seeds):

| Method | malla2x4 |
|---|---|
| ATLAS, coordinated (sees its neighbours) | 14.2 ± 0.2 |
| ATLAS, single-junction model at every signal | **12.5 ± 0.3** |
| Max pressure | 13.9 ± 0.3 |
| Webster (fixed plan from counted flows) | 15.0 ± 0.1 |
| Actuated | 16.0 ± 0.1 |
| Green wave (coordinated fixed time) | 13.1 ± 0.1 |
| Network's own fixed program | 36.2 ± 0.1 |

There it is the worst of the adaptive methods, behind max pressure, the green wave and the plain single-junction model. More training on the three known shapes made it better on them and slightly worse here. So what it learned is tied to the distances and shapes it was trained on. Before using it on a real street network it would have to be trained on that network, or on many more shapes than three.

Limits: simulation only; up to nine signals; steady demand within each hour. The older QMIX code in `multi_interseccion.py` is not part of this benchmark and remains unmeasured.

```bash
python scripts/make_network_scenarios.py      # builds arteria4 and malla3x3 (needs netconvert)
python benchmark_network.py --single "ATLAS de un cruce=checkpoints_v2/atlas_v2.pt" \
    --coordinated "ATLAS coordinado=checkpoints_v2/atlas_red.pt"
```

Raw results: [`benchmarks/several_junctions.json`](benchmarks/several_junctions.json) and [`benchmarks/unseen_network.json`](benchmarks/unseen_network.json). Training code: [`train_network.py`](train_network.py).

<!-- several-junctions:end -->

<details>
<summary>The earlier benchmark (February 2026) and why it was replaced</summary>

The first version of this README showed a table of internal scores in which ATLAS scored -60 and max pressure -242. That table was measured on the score the agent had been trained on, and the environment had faults that favoured it: the junction's built-in 42 s program kept running underneath every controller, the baselines kept their own count of the phase and drifted away from the real signal, only one of the two lanes per approach was read, and 747 of the 1200 training episodes had failed without notice. With those faults fixed and the wait measured directly, the honest picture is the table above. The old files are kept in [`checkpoints_extended/`](checkpoints_extended) for reference.

</details>

---

## 5 ML Models Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        ATLAS TRAFFIC AI PRO                                │
│              5 Interconnected ML Models Architecture                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌──────────────┐     ┌──────────────┐     ┌──────────────────────┐       │
│   │  MODEL 1     │     │  MODEL 2     │     │  MODEL 3             │       │
│   │  YOLOv8      │     │  OCR Engine  │     │  LSTM Predictor      │       │
│   │  Detection   │     │  License     │     │  Traffic Forecast    │       │
│   │              │     │  Plates      │     │                      │       │
│   │ • Vehicles   │     │              │     │ • 15/30/60 min       │       │
│   │ • Pedestrians│     │ • Read plates│     │   ahead prediction   │       │
│   │ • Cyclists   │     │ • Track IDs  │     │ • Congestion pattern │       │
│   │ • Emergency  │     │ • Enforce    │     │ • Seasonal trends    │       │
│   │   vehicles   │     │   violations │     │ • Event detection    │       │
│   └──────┬───────┘     └──────┬───────┘     └──────────┬───────────┘       │
│          │                    │                         │                   │
│          ▼                    ▼                         ▼                   │
│   ┌──────────────────────────────────────────────────────────────┐         │
│   │                    SENSOR FUSION LAYER                       │         │
│   │        Queue lengths • Speeds • Occupancy • Wait times       │         │
│   │                   26-dimensional state vector                │         │
│   └──────────────────────────┬───────────────────────────────────┘         │
│                              │                                             │
│                              ▼                                             │
│   ┌──────────────────────────────────────────────────────────────┐         │
│   │                  MODEL 4: AUTOENCODER                        │         │
│   │              Night Surveillance & Anomaly Detection          │         │
│   │                                                              │         │
│   │  • Low-light image enhancement    • Z-score anomaly flags    │         │
│   │  • Reconstruction error scoring   • Statistical baselines    │         │
│   │  • Ghost vehicle filtering        • Incident alerts          │         │
│   └──────────────────────────┬───────────────────────────────────┘         │
│                              │                                             │
│                              ▼                                             │
│   ┌──────────────────────────────────────────────────────────────┐         │
│   │            MODEL 5: DEEP REINFORCEMENT LEARNING              │         │
│   │          Dueling Double DQN (D3QN) + PPO + QMIX              │         │
│   │                                                              │         │
│   │  ┌─────────────┐  ┌──────────────┐  ┌───────────────────┐   │         │
│   │  │  D3QN Agent  │  │  PPO Agent   │  │ QMIX Coordinator  │   │         │
│   │  │             │  │              │  │                   │   │         │
│   │  │ Dueling     │  │ Actor-Critic │  │ 50-500+           │   │         │
│   │  │ streams     │  │ GAE          │  │ intersections     │   │         │
│   │  │ Prioritized │  │ Entropy reg. │  │ IGM condition     │   │         │
│   │  │ replay      │  │ Clip ratio   │  │ Hyper-networks    │   │         │
│   │  │ N-step      │  │              │  │                   │   │         │
│   │  │ returns     │  │              │  │ Decentralized     │   │         │
│   │  │ Noisy nets  │  │              │  │ execution         │   │         │
│   │  └──────┬──────┘  └──────┬───────┘  └────────┬──────────┘   │         │
│   │         └────────────────┴───────────────────┘               │         │
│   │                          │                                   │         │
│   └──────────────────────────┼───────────────────────────────────┘         │
│                              │                                             │
│                              ▼                                             │
│   ┌──────────────────────────────────────────────────────────────┐         │
│   │                 OPERATIONS LAYER                             │         │
│   │                                                              │         │
│   │  Safety Watchdog ─► Controller Interface ─► NTCIP/Modbus    │         │
│   │  XAI Engine      ─► Dashboard (FastAPI)  ─► WebSocket UI    │         │
│   │  MUSE Metacog.   ─► Audit Logs (JSONL)   ─► Compliance      │         │
│   └──────────────────────────────────────────────────────────────┘         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Module Architecture

```
atlas-traffic-ai-pro/
├── atlas/                          # Core production module
│   ├── agents.py                   # D3QN + PPO agents
│   ├── networks.py                 # NoisyLinear, Transformer, C51, WorldModel
│   ├── config.py                   # YAML-serializable configuration system
│   ├── rewards.py                  # Multi-objective reward (6 components)
│   ├── sumo_env.py                 # Gymnasium environment (SUMO/TraCI), one or several signals
│   ├── observation.py              # The 26 numbers the model expects, in one place
│   ├── trainer.py                  # Training pipeline + TensorBoard
│   ├── replay_buffer.py           # PER + N-step + SumTree
│   ├── baselines.py               # Fixed time / Webster / Actuated / Max pressure
│   ├── cli.py                     # CLI: train | evaluate | deploy
│   ├── dashboard/                 # Real-time web dashboard
│   │   └── app.py                 # FastAPI + WebSocket server
│   ├── production/                # Deployment infrastructure
│   │   ├── inference_engine.py    # Real-time AI decision loop
│   │   ├── xai_engine.py         # Explainability (attention + saliency)
│   │   ├── controller_interface.py # NTCIP / Modbus / REST / GPIO
│   │   ├── camera_pipeline.py    # YOLO vision → traffic metrics
│   │   └── safety_watchdog.py    # Independent safety monitor
│   └── tests/                    # Test suite (304 tests)
│
├── multi_interseccion.py          # QMIX multi-agent coordinator (prototype, not benchmarked)
│
├── simulations/                   # 12 SUMO traffic scenarios
│   ├── simple/                   # Basic single intersection
│   ├── complejo/                 # Complex multi-intersection network
│   ├── emergencias/              # Emergency vehicle priority
│   ├── hora_punta/               # Peak hour stress test
│   ├── noche/                    # Night-time low traffic
│   ├── avenida/                  # Avenue corridor
│   ├── cruce_t/                  # T-junction
│   ├── evento/                   # Special event scenarios
│   └── ...                       # + 4 more scenario variants
│
├── train.py                      # Training (single junction, all scenarios)
├── benchmark.py                  # Comparison measured in real waiting time
├── train_network.py              # Training of the coordinated model (several junctions)
├── benchmark_network.py          # The same comparison on networks of signals
├── main.py                       # Main entry point (all modes)
├── api_produccion.py             # Production REST API
├── dashboard_server.py           # Dashboard server
├── demo_live_sumo_web.py         # Live SUMO + web demo
└── ejecutar_entrenamiento_pro.py # Training launcher
```

---

## Key Features

- **Reward centred on real delay**: the standstill added during each step, with queue length, throughput, fairness (Jain's index) and phase stability as tie-breakers
- **Prioritized Experience Replay** with SumTree for O(log n) sampling (Schaul et al., 2016)
- **N-step returns** for improved bias-variance tradeoff
- **Noisy networks** for parameter-space exploration (Fortunato et al., 2018)
- **Coordinated control of several junctions**: one shared model that also sees its neighbours, measured against a green wave (see the benchmark). The older QMIX code is a prototype and is not benchmarked
- **MUSE metacognition engine** providing human-readable decision explanations
- **Safety watchdog** with automatic fallback to fixed timing on AI failure
- **NTCIP / Modbus / REST / GPIO** controller interfaces, not yet tested on real hardware
- **Edge-first design** targeting < 50ms inference on Jetson Nano via ONNX Runtime
- **12 SUMO simulation scenarios** covering intersections, avenues, emergencies, and events

---

## Installation

### Prerequisites

- Python 3.10+
- [SUMO](https://sumo.dlr.de/docs/Installing/index.html) (Simulation of Urban Mobility)
- CUDA 11.8+ (optional, for GPU training)

### Setup

```bash
# Clone the repository
git clone https://github.com/esteban3marco-ctrl/atlas-traffic-ai-pro.git
cd atlas-traffic-ai-pro

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements_prod.txt

# Verify installation
python main.py --modo demo
```

### Docker (alternative)

```bash
docker build -t atlas-traffic .
docker run -p 8000:8000 atlas-traffic
```

---

## Usage

### Training

```bash
# Train the single-junction agent (the one in the benchmark above)
python train.py --episodes 330 --out checkpoints_v2/run1

# Set LIBSUMO_AS_TRACI=1 to run SUMO in-process: several times faster

# Train with CLI (advanced)
python -m atlas.cli train --episodes 1000 --scenario simple

# Train with specific configuration
python -m atlas.cli train --config config/training.yaml
```

### Running the Simulation

```bash
# Quick demo mode (no SUMO required)
python main.py --modo demo

# Live SUMO simulation with web dashboard
python demo_live_sumo_web.py

# Mode for real controllers (untested on real hardware)
python main.py --modo produccion
```

### Dashboard

```bash
# Start the web dashboard
python dashboard_server.py
# Open http://localhost:8000 in your browser
```

### API

```bash
# Start the production API
python api_produccion.py

# Query intersection status
curl http://localhost:8000/api/v1/intersections/INT_01/status

# Get AI decision explanation
curl http://localhost:8000/api/v1/intersections/INT_01/explain
```

### Evaluation

```bash
# Compare against fixed time, Webster, actuated and max pressure
python benchmark.py --scenarios complejo --checkpoint ATLAS=checkpoints_v2/atlas_v2.pt
```

---

## Technology Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| Deep Learning | PyTorch | >= 2.0.0 |
| Object Detection | YOLOv8 (Ultralytics) | Latest |
| Computer Vision | OpenCV | >= 4.x |
| Traffic Simulation | SUMO + TraCI | Latest |
| RL Environment | Gymnasium | Latest |
| Edge Inference | ONNX Runtime | >= 1.16.0 |
| REST API | FastAPI | >= 0.100.0 |
| Real-time Comms | WebSockets | >= 11.0 |
| Traffic Protocols | PySNMP (NTCIP) | 4.4.12 |
| Monitoring | Prometheus | >= 0.17.0 |
| Database | PostgreSQL (psycopg2) | >= 2.9.0 |
| Reports | ReportLab | >= 4.0.0 |
| Training Monitoring | TensorBoard | Latest |

### Training Infrastructure

The single-junction model in the benchmark was trained on a desktop CPU in under an hour (330 episodes, about 50,000 learning steps), on all eight scenarios with random traffic volume and sensor noise. The vision models were trained on Kaggle (Tesla P100).

---

## Reward Function

| Component | Weight | Description |
|-----------|--------|-------------|
| Delay | -0.25 | Mean number of vehicles standing still during the step (what adds up to waiting time) |
| Queue length | -0.10 | Vehicles halted when the step ends |
| Throughput | +0.10 | Vehicles that completed their trip during the step |
| Fairness (Jain) | -0.10 | Penalizes unequal waiting between approaches |
| Phase change | -0.30 | Penalizes switching, since every change costs yellow and all-red time |
| Emergency vehicle held | -5.00 | Applied while an emergency vehicle is stopped or facing a red |

---

## Test Suite

304 tests. The ones that need the simulator are skipped where SUMO is not installed.

They cover configuration, networks, replay buffers, agent training steps, reward computation, baselines, checkpoint loading, and the simulation environment itself: that a green is held until changed, that a change goes through yellow and all-red, that minimum green is respected, that every lane is read, and that emergency vehicles are detected.

```bash
python -m pytest atlas/tests/ -v
```

---

## Project Status

ATLAS is under active development. Current version: **v4.0**

| Feature | Status |
|---------|--------|
| D3QN Agent | Tested in simulation, single junction |
| Coordinated model (several junctions) | Tested in simulation on the networks it was trained on; worse than simpler methods on an unseen one |
| PPO Agent | Prototype |
| QMIX Multi-Agent | Prototype |
| SUMO Integration | Working in simulation |
| YOLO Detection | Prototype |
| NTCIP Controller | Prototype, untested on real hardware |
| Safety Watchdog | Prototype |
| XAI / MUSE Engine | Prototype |
| Web Dashboard | Prototype |
| Edge Deployment (ONNX) | Beta |

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  Built with PyTorch, SUMO, and reinforcement learning<br>
  Simulation only. Not tested at a real junction.
</p>
