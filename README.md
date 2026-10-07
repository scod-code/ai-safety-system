# AI Safety System — Adaptive Code Safety Harness

**COMP40771 (Computational Intelligence) coursework: ten weekly labs plus a capstone harness that assesses the risk of unknown Python scripts from how they actually behave.**

---

## Overview

The capstone builds a zero-trust evaluation pipeline: an unknown script is analysed statically (AST feature extraction), executed inside a resource-limited sandbox with canary files, monitored for CPU/memory/network/filesystem telemetry, scored against configurable severity weights, and summarised in an evidence-linked report. A local LLM (via Ollama) can add natural-language context to the risk report, results are persisted to MongoDB, and a Jenkins pipeline publishes outcomes over MQTT.

The surrounding labs cover the computational-intelligence foundations the harness draws on: continuous optimisation, evolutionary algorithms, EEG classification, reinforcement learning, security threat modelling, agentic monitoring, federated learning, MLOps/CI-CD, and zero-trust integration.

---

## Repository layout

```text
.
├── labs/                         # Labs 01–10, each with its own README and notebook
├── src/                          # Capstone harness modules (importable Python)
├── notebooks/                    # Capstone notebook and sandbox starter
├── config/                       # Risk-scoring weight configurations (default / strict)
├── docker-compose.yml            # Coursework environment: notebook, MQTT broker, orchestrator
├── mosquitto.conf                # MQTT broker configuration
├── Jenkinsfile                   # 5-stage declarative CI pipeline
└── requirements.txt
```

### The labs

| Lab | Topic |
| --- | --- |
| 01 | Module introduction |
| 02 | Continuous optimisation |
| 03 | Evolutionary algorithms |
| 04 | EEG signal classification |
| 05 | Reinforcement learning |
| 06 | Security threat modelling |
| 07 | Agentic AI — containerised monitoring with a local LLM |
| 08 | Federated learning |
| 09 | MLOps & CI/CD — Jenkins pipeline with LLM-generated test variants |
| 10 | Zero-trust integration — full five-container assessment stack |

### The capstone modules (`src/`)

| Module | Role |
| --- | --- |
| `static_analysis.py` | AST-based feature extraction for risky imports, calls, and obfuscation |
| `risk.py` | Weighted risk scoring and HIGH / MEDIUM / LOW classification against `config/` |
| `sandbox.py` | Sandboxed execution with OS resource limits and canary files |
| `telemetry.py` | Runtime telemetry: network snapshots, open files, process metrics |
| `report.py` | Evidence-linked, human-readable risk reports |
| `agents.py` | Multi-agent monitoring — filesystem, network, process, and resource agents plus orchestrator |
| `ga_probes.py` | Genetic-algorithm probe evolution for adversarial test discovery |
| `pso_config.py` | Particle-swarm search over harness configuration |
| `rl_probe.py` | Reinforcement-learning probe selection |
| `mongo_store.py` | Audit-trail persistence to MongoDB under a unique run id |
| `mqtt_publish.py` | Result broadcasting over MQTT |
| `original_art11_sim.py` | ART-11-SIM adversarial robustness simulator |

---

## CI/CD pipeline

`Jenkinsfile` defines a five-stage declarative pipeline:

1. **Checkout**
2. **Install Dependencies** (`requirements.txt`)
3. **Test All Files** — pytest run against the adversarial-simulator test suite, recorded as JUnit XML (non-blocking, so LLM-generated variant failures are reported rather than fatal)
4. **Generate Report**
5. **Publish to MQTT** — build results broadcast to the `jenkins/pipeline/results` topic on the Mosquitto broker

The pipeline was built for the module's Jenkins environment, set up in lab 09 (`labs/lab-09-mlops-cicd/`).

---

## Running the environment

The coursework stack runs inside the module's Docker environment:

```bash
docker-compose up -d   # notebook server, MQTT broker, orchestrator
```

Open the notebooks in Jupyter (port per `docker-compose.yml`) and work through `labs/lab-01-introduction` onward. The capstone is documented in `notebooks/COMP40771-CI-Capstone-Somtochukwu_Osigwe-Daniel.ipynb`, and the harness modules under `src/` are independently importable — see `src/README.md` for the per-module API summary.

Datasets and model downloads are not committed; the EEG lab data is included under `labs/lab-04-eeg-classification/data/`.

---

## Contact

**Author**: Somtochukwu C. Osigwe-Daniel  
**Email**: somtoosigwe1@gmail.com  
**LinkedIn**: [linkedin.com/in/somtoosigwedaniel](https://linkedin.com/in/somtoosigwedaniel)  
**GitHub**: [github.com/scod-code](https://github.com/scod-code)
