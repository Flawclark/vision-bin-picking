| Run | Bins | Grasp success (95% CI) | Clearance (95% CI) | Bins emptied |
| --- | --- | --- | --- | --- |
| gt + pose_gt | 50 | 97.2% (0.943-0.986) | 80.3% (0.747-0.853) | 18 |
| gt + pose | 50 | 93.5% (0.897-0.960) | 76.7% (0.707-0.823) | 14 |
| gt + heuristic | 50 | 95.4% (0.917-0.975) | 69.0% (0.627-0.757) | 10 |
| yolo + pose | 50 | 96.3% (0.932-0.981) | 78.7% (0.733-0.837) | 15 |
| yolo + heuristic | 50 | 97.6% (0.944-0.990) | 67.0% (0.600-0.737) | 8 |

| Run | Empty gripper | Slipped | IK failed | Fails by planner | Wrong class | Left: hidden / undetected / detected / knocked out |
| --- | --- | --- | --- | --- | --- | --- |
| gt + pose_gt | 7 | 0 | 0 | fallback:2 pose:5 | 0 | 0 / 0 / 59 / 0 |
| gt + pose | 16 | 0 | 0 | fallback:3 pose:13 | 0 | 0 / 0 / 70 / 0 |
| gt + heuristic | 9 | 1 | 0 | heuristic:10 | 0 | 0 / 0 / 93 / 0 |
| yolo + pose | 9 | 0 | 0 | fallback:1 pose:8 | 3 | 0 / 2 / 62 / 0 |
| yolo + heuristic | 5 | 0 | 0 | heuristic:5 | 2 | 0 / 2 / 98 / -1 |

| Paired clearance difference (per bin) | Mean (95% CI) | Bins better / same / worse |
| --- | --- | --- |
| gt + pose minus gt + heuristic | +7.7% (+4.3% to +11.3%) | 23 / 23 / 4 |
| yolo + pose minus yolo + heuristic | +11.7% (+7.3% to +16.7%) | 24 / 24 / 2 |
| gt + pose_gt minus gt + pose | +3.7% (+0.7% to +7.0%) | 13 / 32 / 5 |
| yolo + heuristic minus gt + heuristic | -2.0% (-4.7% to +0.7%) | 4 / 38 / 8 |
| yolo + pose minus gt + pose | +2.0% (-0.7% to +4.7%) | 10 / 35 / 5 |
