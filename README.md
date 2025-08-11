# Trained Agent using DQN RL method
Agent simulates a walkthrough of a soldier spawned at a random place who needs to efficiently reach their destination without being spotted by other soldiers on a watch. The positions of the watch towers are known in advance.

The environment is a 10x10 grid. The soldier always starts at a random position on the left side.

# DQN RL method
DQN is a value based method that uses Q-Learning method but instead of a table it utilizes deep neural network.

# DQN Training
In the repo you can find two different approaches learning the agent.
1. Custom agent - own simple implementation of DQN neural network and own testing script
2. DQN neural network and training suite by Stable Baseline

## Setup
### Virtual Environment
Create Virtual Env
```bash
uv venv
```

Activate Virtual Env
```bash
source .venv/bin/activate
```

Install Packages
```bash
uv sync
```

### Run Training
#### Custom
```bash
python custom/training.py
```

#### Stable Baseline
```bash
python sb3/training_sb3.py
```


### Inference
#### Custom
```bash
python custom/main.py
```

#### Stable Baseline
```bash
python sb3/main_sb3.py
```

## Evaluation
The SB3 model demonstrates superior performance and stability, indicating more efficient training. Nevertheless, both models occasionally fail unpredictably, producing poor results. Training on less common scenarios may improve the agent’s performance in such cases.
