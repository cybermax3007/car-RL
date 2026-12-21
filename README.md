# Car RL

A 2D driving experiment on a circular track in Gymnasium. Each policy receives five ray distances, speed and the previous steering value. It controls steering and throttle.

| Submission | Implementation | Results |
|---|---|---|
| [Common Task](Common_Task/) | Custom environment, random baseline and hill climbing | [Learning curve](Common_Task/outputs/hill_curve.png) |
| [Task 1 · AI & ML](Task_1_AI_ML/) | PyTorch policy, manual Evolution Strategy, PPO and ES-initialized PPO | [Training comparison](Task_1_AI_ML/outputs/es_vs_ppo.png) |

The random agent crashed in all ten evaluation episodes. Hill climbing and all three neural policies completed all ten laps in their respective evaluations. PPO reached ten successful laps in fewer training steps, while ES took less elapsed time in this CPU run.

Each folder contains its own executed notebook, Python source, metrics and model weights. Both tasks use the same [environment](Common_Task/car_env.py). The [dependencies](requirements.txt) reflect the Python 3.13 Colab run.

