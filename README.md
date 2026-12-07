# Autonomous Taxi Route Optimization with Reinforcement Learning (`Taxi-v4`)

A controlled experimental benchmark comparing **Tabular Q-Learning** against a **PyTorch Deep Q-Network (DQN)** for sequential route optimization in Farama Gymnasium's `Taxi-v4` gridworld environment.

> **Course:** ENGR 501 — Deep and Reinforcement Learning for Engineers (University of British Columbia, Okanagan)  
> **Author:** Marcus Chan  

---

## 1. Project Objective

Autonomous ride-hailing vehicles require two core capabilities: *perception* (identifying lanes and obstacles) and *sequential decision-making* (selecting actions over time to complete passenger trips safely and efficiently). This project isolates the decision-making and route-optimization problem in a reproducible urban gridworld simulator to:

1. Train an autonomous taxi agent from scratch using model-free Reinforcement Learning with zero prior knowledge of the map or traffic walls.
2. Quantify how core hyperparameters—learning rate ($\alpha$), discount factor ($\gamma$), and exploration decay ($\epsilon_{\text{decay}}$)—govern convergence speed and test-time generalization.
3. Verify policy reliability across multiple random seeds on strictly unseen pickup-and-dropoff episodes.
4. Benchmark exact **Tabular Q-Learning** against a **PyTorch Deep Q-Network (DQN)** on the same CPU hardware to evaluate the trade-off between lookup-table efficiency and neural-network scalability.

---

## 2. Environment Overview (`Taxi-v4`)

The Gymnasium `Taxi-v4` environment models a $5 \times 5$ city grid with fixed road dividers and four designated pickup/drop-off landmarks (Red, Green, Yellow, and Blue).

| Component | Specification |
| :--- | :--- |
| **Observation Space** | **500 discrete states** ($25$ taxi coordinates $\times 5$ passenger states $\times 4$ destinations) |
| **Action Space** | **6 discrete actions** (`0`: South, `1`: North, `2`: East, `3`: West, `4`: Pickup, `5`: Dropoff) |
| **Reward Structure** | `-1` per time step (encourages shortest path), `+20` for valid drop-off, `-10` for illegal pickup/drop-off |
| **Episode Cap** | `100` steps maximum per episode (`max_actions = 100`) |

![Trained Q-Learning Taxi Agent Demo](figures/taxi_agent_behavior.gif)
*Trained tabular Q-Learning agent completing an unseen test episode (Seed 42) in 13 steps with a total reward of +8 and zero illegal actions.*

---

## 3. Repository Structure

```text
├── Taxi.ipynb                       # Complete Google Colab / Jupyter notebook (all experiments & plots)
├── models/
│   ├── best_taxi_q_table.npy        # Trained (500 x 6) Tabular Q-Learning model (Seed 42)
│   └── taxi_dqn.pt                  # Trained PyTorch TaxiDQN model weights (19,846 parameters)
├── results/
│   ├── hyperparameter_results.csv   # Experiment 1: Alpha, Gamma, and Epsilon-decay sweep metrics
│   ├── seed_results.csv             # Experiment 2: 5-seed Q-Learning consistency benchmark
│   └── final_comparison.csv         # Experiment 3: Random vs. Q-Learning vs. PyTorch DQN summary
├── figures/
│   ├── learning_curves.png          # Baseline training reward & steps-to-completion curves
│   ├── hyperparameter_sweep.png     # 3-panel hyperparameter sensitivity learning curves
│   ├── seed_experiment.png          # 5-seed consistency plot (Mean ± 1 Std Dev)
│   ├── dqn_vs_qlearning.png         # Tabular Q-Learning vs. PyTorch DQN learning curves
│   └── taxi_agent_behavior.gif      # Animated rollout of the trained policy
└── README.md
