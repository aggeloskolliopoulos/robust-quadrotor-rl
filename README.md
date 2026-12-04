# Robust Quadrotor Control with Soft Actor-Critic

**Direct-motor deep reinforcement learning for quadrotor trajectory tracking and robustness evaluation against cascaded PID control.**

**Author:** Angelos Kolliopoulos

**Affiliation:** Electrical and Computer Engineering Undergraduate, National Technical University of Athens

**Project:** Independent Research Project · 2026

📄 **[Read the full research report (PDF)](docs/Quadrotor_SAC_Robustness_Report.pdf)**

📦 **[Download pretrained SAC models (v1.0.0)](https://github.com/aggeloskolliopoulos/robust-quadrotor-rl/releases/download/v1.0.0/sac_checkpoints_v1.zip)**

This repository documents the development, training, and evaluation of a **Soft Actor-Critic (SAC)** controller for a simulated Crazyflie 2.X quadrotor. The policy directly commands all four motors; unlike a high-level RL approach, it does **not** rely on a separate PID attitude stabilizer. Its performance is compared with `gym-pybullet-drones`' cascaded `DSLPIDControl` under nominal trajectories and multiple out-of-distribution perturbations.

## Key results

| Evaluation metric | Cascaded PID | SAC Baseline 30k |
|---|---:|---:|
| Nominal full-episode XYZ RMSE | 6.227 cm | **5.969 cm** |
| Nominal late-episode horizontal XY RMSE | 1.666 cm | **1.207 cm** |
| Nominal late-episode XYZ RMSE | **1.672 cm** | 1.839 cm |
| Nominal flight survival | **720/720** | 715/720 |
| Survival with a 15% loss of one motor (four motor positions combined) | 387/720 | **708/720** |

*Nominal metrics come from the mass-robustness evaluation at 0% mass perturbation; RMSE is computed over successful flights. “Full” covers the entire 10-second episode, while “late” covers its final 5 seconds. The 15% motor-loss result pools four distinct single-motor scenarios.*

![Nominal full and late tracking accuracy for PID and SAC](docs/figures/nominal_accuracy.png)

**Main takeaways:** SAC achieved higher horizontal tracking accuracy, lower full-episode 3D error in the reported nominal benchmark, and much higher survival under asymmetric motor-effectiveness loss. PID retained superior altitude regulation, persistent-force rejection, and tolerance to feedback/command delays. These results concern the particular trained policy, benchmark, and simulator—not universal claims about SAC or PID.

### Robustness highlights

| Perturbation | Observed outcome |
|---|---|
| Mass changes (±20%) | SAC Baseline generally maintained lower conditional late XYZ tracking RMSE under non-nominal mass |
| Moderate inertia changes (±20%) | Both controllers remained stable; SAC retained lower horizontal XY error across the tested sweep |
| Asymmetric motor-effectiveness loss | SAC achieved markedly higher episode survival, with larger tracking errors under severe loss |
| Persistent horizontal forces | PID showed smaller late-RMSE degradation |
| Transient gusts | SAC returned faster to **its own undisturbed trajectory** under the specified recovery metric |
| Gaussian measurement noise | SAC retained strong performance under the tested simplified sensor-noise model |
| Observation / command latency | SAC became unstable at one control interval (20.83 ms); PID retained near-complete survival |

![Single-motor-effectiveness loss: survival](docs/figures/motor_degradation_survival.png)

![Observation and command latency: survival](docs/figures/latency_survival.png)

For the complete protocols, confidence intervals, limitations, and per-scenario results, see the **[research report](docs/Quadrotor_SAC_Robustness_Report.pdf)**.

## Method

- **Simulator:** PyBullet via `gym-pybullet-drones`, Crazyflie 2.X (`CF2X`, `Physics.PYB`).
- **Rates:** 240 Hz physics, 48 Hz control; 10-second episodes (480 control steps).
- **SAC observation (16D):** position error (3), velocity error (3), desired velocity (3), quaternion (4), body angular velocity (3).
- **SAC action (4D):** four normalized motor commands, mapped to motor RPM.
- **Controller baseline:** `DSLPIDControl` (cascaded position/attitude PID).
- **Reference family:** 36 circular trajectories, comprising three radii (0.15, 0.30, 0.45 m), four initial phases, and three angular speeds (0.2, 0.6, 1.0 rad/s), with repeated evaluation seeds.
- **Training:** nominal-environment SAC development with reward redesign and staged hover → mixed-task → radius/phase curriculum → checkpoint selection. The selected `Baseline 30k` policy used ~405k learning-stage environment steps plus 6k replay-buffer warm-up interactions along its training lineage.

## Repository structure

```text
robust-quadrotor-rl/
├── README.md
├── pyproject.toml
├── src/quadrotor_rl/
│   ├── agents/                 # Educational/custom PyTorch SAC implementation
│   ├── envs/                   # Quadrotor tracking environments
│   ├── evaluation/             # Evaluation metrics
│   └── tasks/                  # Reference trajectories
├── scripts/                    # Training, evaluation, and analysis entry points
├── results/
│   ├── checkpoints/            # Trained policies, if available locally
│   ├── evaluation/             # Generated evaluation CSVs
│   └── research_analysis/      # Summary CSVs and plots
└── docs/
    ├── Quadrotor_SAC_Robustness_Report.pdf
    └── figures/               # Selected README figures
```

## Installation (Linux / WSL)

**Requirements:** Python **3.10+**, `git`, a working Python virtual environment, and a compatible checkout of `gym-pybullet-drones`. For exact reproduction, use the Python and dependency versions recorded in `docs/reproducibility/environment.json` once that file has been generated from the original working environment. The project was developed on Linux/WSL. A GUI is **not** required for headless evaluation.

The simulator is developed as an adjacent checkout of `gym-pybullet-drones`. One possible local layout is:

```text
projects/
├── gym-pybullet-drones/
└── robust-quadrotor-rl/
```

From the `projects/` directory:

```bash
# Clone the simulator and this project
git clone https://github.com/utiasDSL/gym-pybullet-drones.git
git clone https://github.com/aggeloskolliopoulos/robust-quadrotor-rl.git

cd robust-quadrotor-rl
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Install the simulator checkout, the local project, and analysis/RL dependencies
python -m pip install -e ../gym-pybullet-drones
python -m pip install -e .
python -m pip install -r requirements.in
```

> **Reproducibility note:** `requirements.in` lists the directly used Python libraries but deliberately does **not** invent version pins. First install the actual working environment, then run `python scripts/capture_environment.py`; this records installed package versions, the project revision and the neighboring simulator revision. See **Reproducibility and model weights** below. Until the environment metadata and weights are published, this repository is not a one-command replication package.

### Installation smoke test

Run from the repository root with the virtual environment active:

```bash
python - <<'PY'
from quadrotor_rl.envs.quadrotor_tracking_env import QuadrotorTrackingEnv

env = QuadrotorTrackingEnv(gui=False)
try:
    observation, _ = env.reset(seed=42)
    print('Observation shape:', observation.shape)
    print('Action shape:', env.action_space.shape)
finally:
    env.close()
PY
```

Expected observation and action shapes: `(16,)` and `(4,)`.

## Running evaluations

**Important:** The evaluation scripts load SAC checkpoints from paths specified inside the scripts. In particular, the mass and motor comparisons require both the Baseline 30k and Final 20k weights. If pretrained weights are not present in the expected `results/checkpoints/` directories, the evaluator will raise `FileNotFoundError`. The published plots and PDF can be inspected without the weights. When a checkpoint bundle is published on the [GitHub Releases page](https://github.com/aggeloskolliopoulos/robust-quadrotor-rl/releases), download it and extract it **from the repository root**, preserving its paths. The optional helper `scripts/prepare_checkpoint_release.py` packages the two required weights from their existing local paths; it does not upload them.

All commands below are run **from the repository root** and assume the Python environment is active.

### 1. Physical-model preflight checks

```bash
python -u scripts/eval_mass_robustness.py --check-only
python -u scripts/eval_motor_robustness.py --check-only
python -u scripts/eval_wind_robustness.py --check-only
python -u scripts/eval_latency_threshold.py --check-only
```

These commands verify the relevant scenario implementations; some require the saved SAC model files to exist even in `--check-only` mode.

### 2. Small demonstration benchmark

```bash
python -u scripts/eval_wind_robustness.py --quick --scenarios nominal constant_x10
```

`--quick` reduces the trajectory/seed grid. Output CSVs are written to `results/evaluation/` with timestamped filenames.

### 3. Full evaluations (examples)

```bash
# Mass and inertia perturbations
python -u scripts/eval_mass_robustness.py --seeds 20
python -u scripts/eval_inertia_robustness.py --seeds 5

# Motor effectiveness, persistent wind, sensor noise
python -u scripts/eval_motor_robustness.py --seeds 5
python -u scripts/eval_wind_robustness.py --seeds 10
python -u scripts/eval_sensor_latency_robustness.py --seeds 5

# Physics-substep latency (both delay types)
python -u scripts/eval_latency_threshold.py --kind both --seeds 3

# Paired gust diagnostics
python -u scripts/eval_gust_diagnostic.py --seeds 5
```

These are **example runs**, not exact reproduction commands for every published table. To reproduce a particular reported figure or confidence interval, match the relevant experiment's seed range, scenario selection, checkpoint, and archived CSV files as described in the report. The evaluation scripts contain default settings and fixed checkpoint paths; new runs may be time-consuming.

## Recreating the analysis figures

The analysis programs read archived evaluation CSVs and do **not** retrain policies or run flight simulations:

```bash
python -u scripts/research_analysis.py
python -u scripts/research_analysis_extended.py
```

Outputs are written to `results/research_analysis/`, including summary CSVs, paired bootstrap comparisons, and figures. The scripts require the appropriate full-size evaluation CSV datasets in `results/evaluation/`; quick-run CSVs alone are insufficient to recreate the paper's results.

## Training and checkpoint lineage

The principal SAC training scripts are organized as a staged pipeline:

| Stage | Script | Selected policy lineage |
|---|---|---|
| Fresh position-focused hover | `scripts/train_pos5_hover_scratch.py` | Pos5 Hover 200k |
| Hover/circle fine-tuning | `scripts/finetune_pos5_scratch_mixed.py` | Mixed 77k (75k learning-stage interactions + 2k warm-up) |
| Randomized radius/phase curriculum | `scripts/train_pos5_radius_phase_curriculum.py` | Curriculum 102k (100k + 2k warm-up) |
| Curriculum ablation | `scripts/finetune_curriculum_ablation.py` | Baseline 30k (30k + 2k warm-up) |

The source scripts preserve the checkpoint paths used in the experiments. **They are not yet a fully portable, one-command training pipeline:** rerunning from an empty directory requires selecting/creating the preceding checkpoints and updating the recorded paths where necessary. See the report for the training chronology, reward-function ablations, and checkpoint-selection methodology.

## Reproducibility and model weights

The evaluation scripts reference **two exact checkpoint files**:

```text
results/checkpoints/curriculum_ablation_baseline_seed42_20261114_145522_495268/checkpoints/sac_curriculum_ablation_030000_steps.zip
results/checkpoints/sac_long_nominal_from_baseline30k_seed42_20261120_150049_642310/checkpoints/sac_long_nominal_020000_steps.zip
```

The complete history of intermediate weights does not need to be committed to Git. For a small, traceable release:

1. In the **original working venv**, run `python scripts/capture_environment.py` and review `docs/reproducibility/environment.json`. The script records package versions and repository/simulator commit IDs, with no passwords or local absolute paths.
2. Optionally capture `python -m pip freeze > requirements-lock.local.txt` to document the exact installed dependency graph. **Review the file before publishing**: editable or VCS dependencies may contain local paths or private URLs. This local file is not automatically added to Git.
3. Run `python scripts/prepare_checkpoint_release.py` from the repository root. This checks both referenced models and writes `dist/release/sac_checkpoints_v1.zip` with their original relative paths and SHA-256 checksums. Inspect the archive before sharing.
4. Upload that checkpoint ZIP manually to a [GitHub Release](https://github.com/aggeloskolliopoulos/robust-quadrotor-rl/releases); the repository itself can contain only the source and research report. A release must exist before a direct asset download link can be published here.
5. From a fresh clone, extract the model ZIP into the repository root, install the matching dependencies, and run a quick evaluator.

**Security note:** Only share your own intended model weights. Do not upload `.venv/`, raw replay buffers, access tokens, environment files, private experiment data or the entire `results/checkpoints/` directory.

## License and attribution

Original project code is provided under the [MIT License](LICENSE). Third-party dependencies and any upstream files remain under their own respective licenses; review attribution when redistributing copied source files.

To cite this project, use the [CITATION.cff](CITATION.cff) metadata or the full [research report](docs/Quadrotor_SAC_Robustness_Report.pdf).

## Research report and citation

📄 **[Robustness Evaluation of a Direct-Motor Soft Actor-Critic Quadrotor Controller — PDF](docs/Quadrotor_SAC_Robustness_Report.pdf)**

This is an **independent undergraduate research project**; the university name indicates the author's academic affiliation and does not imply official institutional endorsement.

If you use the code or results in academic work, please cite the report and link to the repository. A formal citation file and DOI can be added if the project is archived in a citable release.

## Limitations and future work

Results are simulation-based and depend on the selected SAC checkpoint, cascaded PID implementation, perturbation models, and evaluation trajectory distribution. Most SAC training used one random seed; evaluation seeds do not replace independent training replications. The report discusses these limitations in detail.

The leading future direction is **residual SAC over cascaded PID**: train a bounded learned correction to improve trajectory accuracy while preserving the explicit inner-loop attitude stabilization of PID. Other directions include latency-aware domain randomization and hardware-in-the-loop validation.
