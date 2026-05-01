# Cozmo Interaction Dynamics

 This project studies action-conditioned prediction using Cozmo, a small consumer robot with an onboard camera and differential-drive motion. The goal is to learn a model of interaction dynamics directly from data, rather than specifying a hand-designed transition model.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/pycozmo_resources.py download
```

Connect your computer to Cozmo's Wi-Fi before running robot commands. You can see Wi-Fi details by moving Cozmo's lever up and down.

## Run

```bash
# smoke test
.venv/bin/python hello_cozmo.py

# collect data
.venv/bin/python collect_data.py --trials 80 --actions forward turn_left turn_right noop
.venv/bin/python collect_data.py --trials 30 --actions push noop --pause-every 1

# check / evaluate / train
.venv/bin/python check_dataset.py data/YOUR_SESSION_DIR
.venv/bin/python evaluate_baselines.py data/YOUR_SESSION_DIR
.venv/bin/python train_cnn.py data/YOUR_SESSION_DIR
.venv/bin/python train_uncertainty_cnn.py data/YOUR_SESSION_DIR
.venv/bin/python evaluate_object_tracking.py data/YOUR_SESSION_DIR --model data/YOUR_SESSION_DIR/uncertainty_cnn_model/model.pt
```

Outputs are saved inside each `data/YOUR_SESSION_DIR/`.