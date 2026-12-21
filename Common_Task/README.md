# Common Task

[Executed notebook](Common_Task.ipynb) · [Environment](car_env.py) · [Training](common_task.py)

The car starts at a different point on the same road for each seed. Five rays measure the distance to the road edges. The policy uses those distances, the current speed and the previous steering value to choose steering and throttle. Forward progress earns reward, a collision costs 20 points and a completed lap earns 20 extra points.

![Car and five sensors](outputs/track.png)

| Policy | Mean reward | Mean episode length (steps) | Laps completed |
|---|---:|---:|---:|
| Random | −12.60 | 129.0 | 0/10 |
| Hill climbing | 119.74 | 82.1 | 10/10 |

The random policy crashed in all ten episodes, covering an average of 9.93% of a lap. Hill climbing kept a change to the linear controller only when it increased mean reward across three training starts. By iteration 20, the controller completed all ten evaluation laps. Its mean reward rose from 119.45 at that point to 119.74 at iteration 120.

![Hill climbing](outputs/hill_curve.png)

