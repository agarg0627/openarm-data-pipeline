# VLA fine tuning

Plan for fine tuning a pretrained VLA on OpenArm teleop data. I would start from pi0 rather than OpenVLA because OpenVLA pretraining is almost entirely single arm and this platform is bimanual.

## Data format

The model consumes episodes of image, instruction, and action. Actions are normalized to a fixed range using dataset statistics, and OpenVLA additionally discretizes each dimension into 256 bins. The main format decision is the action space. Converting joint actions to end effector deltas matches pretraining, while fine tuning in joint space keeps the data unchanged but moves further from the pretraining distribution. I would convert. The instruction comes from the dataset task string with several paraphrases per episode so the model does not overfit one sentence. Normalization statistics are computed on the curated set and stored with the checkpoint, because a mismatch between training and inference statistics fails silently.

## Hyperparameters

LoRA rank 32 on all linear layers, learning rate 5e-4 with a constant schedule, effective batch size 64 to 128 through gradient accumulation, 1 to 3 epochs with early stopping on held out action accuracy, 224 by 224 images, and action chunks of 8 with temporal ensembling at inference. The action space matching pretraining matters most. Normalization correctness is second. The remaining settings have smaller effects.

## Preparing the wrist stream

Resample the wrist video to the action rate using the shared timestamps. Take the nearest frame with `frame_ok` set within 40 ms, and mark the step invalid otherwise so the sampler skips it. Undistort, apply a fixed center crop so the gripper stays in the same place in the image, and resize to 224. The gripper position in frame is a prior the model learns, so the crop must not move. The wrist view is added alongside the third person view rather than replacing it.

## Failure modes with egocentric input

Pretraining data shows arms entering the frame and moving toward objects. In a wrist view the gripper is a large static foreground object and the scene moves instead, so action accuracy drops early in fine tuning until the encoder adapts. Keeping the third person view alongside reduces this. Second, arm motion dominates optical flow in a wrist camera. The model can learn to predict actions from its own motion rather than from the scene, and then fail when an object moves independently. Third, the wrist camera sees objects from a few centimeters while pretraining images are taken from roughly a meter, so grasp points are imprecise until the encoder adapts to close range. Fourth, the target often leaves the wrist frame during transport, and a policy that relies only on the wrist view oscillates. This is why the wrist stream augments the third person view instead of replacing it.
