# LIBERO-10 ordinary, seed 0

The December 1 fast run used adaptive 512 × 512 observations, asynchronous high-level planning and GPT-4o recovery. The executed source snapshot is commit `8c29c4a`.

[Per-task results](results.csv) use one task clock. For a successful episode the clock runs from the original trial start to the first physical step at which LIBERO reports success. For an episode that never reaches success it runs to the original trial end. These ten runs had no excluded network pauses.

The historical campus launcher explicitly passes `--completion-diagnostic` to observe the agent after a transient success. To reproduce the official stopping rule with the frozen planner and recovery code, use the same `fast-semantic-route-v1/run_trial.py` arguments recorded by `launch_campus_recovery.py` and omit `--completion-diagnostic` from the arguments after `--`.

Each archived joint and gripper command was replayed from the original initial state in the simulator with official termination enabled. Joint positions, end-effector position and orientation, and finger positions matched the archive at every replayed step. Decisions were held fixed, with no new model calls. Times use the original wall clock, including its planning and execution waits.

Group meeting result: 10/10. Task 6 uses the project owner’s assessment in the meeting_success column. Official LIBERO successes: 9/10. Total task time: 2212.29 seconds.
