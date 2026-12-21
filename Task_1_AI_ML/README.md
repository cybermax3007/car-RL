# Task 1 · AI and ML

[Executed notebook](Task_1.ipynb) · [Training](task1.py) · [Shared environment](../Common_Task/car_env.py)

The network maps seven observations to steering and throttle through two 32-unit hidden layers with tanh activations. Each of 35 ES generations evaluated 12 Gaussian perturbations of the current weights on three training seeds. The highest-scoring candidate replaced the parent if its mean reward was higher. PPO used the same environment and actor dimensions. Its training budget was rounded up to a full 512-step rollout.

![Training curves](outputs/es_vs_ppo.png)

| Policy | Training steps | Mean reward | Mean lap length (steps) | Elapsed time (s) |
|---|---:|---:|---:|---:|
| Evolution Strategy | 105,362 | 120.33 | 73.9 | 29.90 |
| PPO from scratch | 105,472 | 119.98 | 77.0 | 161.86 |
| ES followed by PPO | 210,834 | 120.11 | 76.8 | 190.00 |

All three final policies completed the same ten evaluation laps without a collision. PPO from scratch first recorded ten successful laps at 8,192 training steps. ES first reached that mark at 37,938 steps, in generation 6. ES finished the full experiment in less elapsed time and had the shortest average lap.

### Initializing PPO with ES

Copying the best ES actor into PPO gave a starting reward of 120.33. After another 105,472 steps and 160.10 seconds of PPO training, the reward was 120.11. That was 0.13 points above PPO from scratch and 0.22 below ES alone. The extra training did not improve on the ES result.

The combined totals include both stages. The PPO run initialized from ES also started with lower exploration variance, so the comparison cannot isolate the effect of the weights alone. Timings include evaluation, while training step counts exclude it. These results cover one training seed and varying starting positions on one circular track.

The Colab run used Python 3.13 on CPU. Package versions are listed in [requirements.txt](../requirements.txt).
