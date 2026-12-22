# FlowyGrid measured results

- Profile: full; training dataset: 21,600 transitions.
- Paired seeds: 3; simulated test duration: 1800 s.
- Values below are means of actual SUMO evaluations, not invented results.
- Primary metric includes observed waiting of inserted vehicles and scheduled insertion delay, including never-inserted vehicles. It is horizon-censored, so completion rate must be read alongside it.
- Error bars in figures show sample SD across paired runs, not confidence intervals; a single-seed profile has no estimate of variability.

| Scenario | Controller | Wait+departure delay (s/vehicle) | Mean queue | Completed/hour | Completion | Replay KiB |
|---|---|---:|---:|---:|---:|---:|
| normal | Fixed time | 9.99 | 3.65 | 1391.3 | 99.4% | — |
| normal | B=256 | 5.39 | 1.73 | 1396.0 | 99.8% | 29.0 |
| normal | B=1024 | 5.39 | 1.73 | 1396.0 | 99.8% | 116.0 |
| normal | B=4096 | 5.39 | 1.73 | 1396.0 | 99.8% | 464.0 |
| normal | Batch (full) | 77.47 | 25.71 | 1262.7 | 90.5% | 2,446.9 |
| normal | Lowest displayed primary metric: B=256 / B=1024 / B=4096 | | | | | |
| rush | Fixed time | 18.03 | 7.92 | 1621.3 | 99.0% | — |
| rush | B=256 | 39.61 | 10.87 | 1532.0 | 93.6% | 29.0 |
| rush | B=1024 | 39.92 | 10.85 | 1532.0 | 93.6% | 116.0 |
| rush | B=4096 | 29.55 | 10.14 | 1570.0 | 95.9% | 464.0 |
| rush | Batch (full) | 5.89 | 2.31 | 1632.7 | 99.7% | 2,446.9 |
| rush | Lowest displayed primary metric: Batch (full) | | | | | |

## Interpretation and Limitations

The reported performance differences are descriptive. No inferential statistical tests are performed, and results from a single simulated intersection do not establish generalization to real-world traffic networks.

The batch-learning baseline is trained with access to the complete training dataset before optimization begins. In contrast, the bounded replay-buffer configurations process the same training experiences sequentially. Neither approach has access to held-out evaluation traffic during training.

All DQN configurations learn from a previously collected dataset of SUMO interactions. Therefore, this experiment evaluates learning from logged traffic experiences rather than interactive online reinforcement learning, in which an agent continuously interacts with the environment while learning.

The performance of the learned policies may depend on how well the collected dataset represents the state-action combinations encountered during evaluation. Limited representation of certain traffic states or actions may affect the policies' ability to generalize to those situations.
