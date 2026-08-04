# Evaluation

This assumes an ACT policy trained on the curated dataset.

## Protocol

Success rate alone is not informative enough, so I would measure staged progress: reached, grasped, aligned, inserted. A policy that fails at grasp and a policy that fails at insertion need different fixes, and staged metrics separate them at the same rollout budget. I would also track time to success and path length, since a jerky policy and a smooth one can have the same success rate. In sim, 50 rollouts per condition across 3 seeds. Binary success over 50 rollouts gives a confidence interval of about 14 percentage points, which is the widest interval still worth running. The conditions are nominal object poses, poses sampled wider than training, and added distractors. On the real robot, 20 trials per condition on a fixed grid of start poses, because human placed poses drift between sessions.

Success criteria are set before running: at least 80% on nominal poses and 60% on wide poses, with no safety violations. Setting thresholds after seeing the results biases them.

## When sim works and the real robot fails

Check in order of cost. First, feed real camera frames to the policy offline and compare its predicted actions to teleop ground truth. If the actions are wrong offline, the problem is perception. Check camera pose, exposure, and background. Second, check action semantics: units, joint order, and normalization statistics between the sim export and the robot driver. A transposed normalization vector fails silently. Third, measure closed loop latency. Sim steps synchronously, while the real loop adds camera and inference delay. Fourth, run scripted motions with no policy and compare commanded and achieved trajectories to isolate dynamics. Only after these four would I attribute the failure to distribution shift and collect data on the real rig.

## What egocentric video changes

Joint metrics measure the arm. Wrist video measures the task. An object slipping inside a closed gripper does not change the joint readings. The same holds for grasping the wrong object, scraping the peg along the socket edge, or knocking over a distractor. The protocol therefore records wrist video on every rollout, scores failures from the video, and tracks failure modes per policy version instead of a single aggregate number. When the joints and the video disagree about success, the video is treated as ground truth.

## Success detector

A small classifier on the last 2 seconds of wrist video. Frozen DINOv2 features mean pooled over 8 frames, then a small MLP head with three outputs: success, failure, uncertain. I use frozen DINOv2 features the same way for anomaly detection in mouse brain images in the Yang lab, and they work well without fine tuning. Positives come from recorded demos and negatives come from failed rollouts and deliberately failed demos. Uncertain predictions go to human review. The detector needs 95% precision on the success class before it can be trusted, because false positives inflate the measured success rate. Once trusted it scores large rollout batches automatically and ends rollouts early.
