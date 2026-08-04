# OpenArm Data Pipeline

Tooling for robot arm teleoperation datasets in LeRobot format. `audit.py` profiles a dataset and reports quality problems in the joint stream and the camera stream. `curate.py` filters and cleans the dataset for policy training. Design notes for labeling, evaluation, and VLA fine tuning are in `docs/`.

I ran everything on `lerobot/aloha_sim_insertion_human`. It has 50 episodes of simulated bimanual peg insertion recorded at 50 Hz with 14 joints and one overhead camera. The dataset has no wrist camera, so the video checks run on the overhead stream. The audit loops over every camera stream listed in the dataset metadata, so a rig with both a top camera and a wrist camera gets both checked.

## Layout

```
src/lerobot_io.py       dataset download, parquet loading, ffmpeg frame decoding
src/video_quality.py    per frame quality metrics and thresholds
src/audit.py            quality audit for joints and video
src/curate.py           filtering, smoothing, bad frame masking
src/validate.py         drop filter tests on corrupted copies of a real episode
docs/                   labeling, evaluation, and VLA design notes
reports/                audit output
curated/                cleaned dataset and per episode decisions
```

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/audit.py
.venv/bin/python src/curate.py
```

`ffmpeg` must be on PATH. The videos are AV1 encoded and OpenCV wheels usually cannot decode AV1, so frames are streamed through `ffmpeg`. The pipeline does not use the `lerobot` package. The format is parquet plus mp4, and reading it directly avoids the torch dependency.

## Audit

The joint checks are episode length, NaNs, timestamp gaps, stuck joints, velocity and acceleration limits, and the error between the commanded action and the state reached on the next frame. The video checks are blur, exposure, occlusion, duplicated frames, and sudden jumps. A duplicated frame is only flagged when the joints report motion, because an idle robot in a static scene produces identical frames normally. Results are written to `reports/audit.json`. Per frame video metrics are written to `reports/video_metrics.parquet` so curation does not decode the video again.

The joint stream is clean. There are no NaNs, no gaps, and no velocity above 5.8 rad/s. Mean error between the commanded action and the next state is 0.047 rad, with a maximum of 0.87 rad around contact. Sharpness and exposure are constant, which is expected in sim. The audit flagged 707 frames that are duplicates or near duplicates of the previous frame while the joints moved. 310 are exact copies and the rest differ by a mean pixel value under 0.02. In sim this happens when the motion between two frames is too small to change the image, so these frames are harmless here. On real hardware the same signature means the camera dropped frames, and each flagged frame pairs a stale image with a current joint state.

Before training I would filter three things. First, the tail of each episode. Every episode is exactly 500 frames because the recorder runs for a fixed 10 seconds, and the frames after the peg is inserted add no useful supervision. This dataset gives no way to locate the insertion moment. `next.done` is true only on the final frame, and after insertion the arms retreat instead of stopping. The summed joint speed over the last second of each episode averages 0.10 to 0.86 rad/s, so the idle trim in curation never fires here and no speed threshold would separate the retreat from the task. Completion is an event, not a speed level. Cutting these tails needs a signal like gripper release plus peg pose, or the success detector in `docs/evaluation.md`. Second, episodes with NaNs, timestamp gaps, or physically impossible velocities. This sim data has none, but on real hardware these checks run first. Third, video frames that fail the quality checks, since a stale or blurred frame maps the wrong image to an action.

The two streams need different filtering rules. A joint anomaly means the trajectory cannot be trusted, so the episode is dropped. A video anomaly is local and does not affect the rest of the episode, so bad frames are masked. The video thresholds also need calibration per camera. The sim scene is 55% black background, and my first exposure threshold flagged every frame as underexposed. All thresholds are in `video_quality.py`.

## Curation

`curate.py` drops episodes shorter than 2 seconds, episodes with NaNs, episodes with more than 5 frames of impossible velocity or acceleration, and episodes where any joint repeats the exact same value for more than 1 second. It trims frames from the start and end of an episode where the summed joint speed stays under 0.05 rad/s, which covers real teleop recordings where the operator settles before and after the task. This trim did not fire on this dataset. Every episode is already moving at frame 0 and is still moving within 3 frames of the end, so there is no idle stretch to cut. The post insertion tail is untouched for the reason given in the audit section, and removing it is future work tied to the success detector.

The joints are smoothed with a Savitzky-Golay filter, which removes teleop jitter without lagging the signal or flattening peaks. A moving average does both. I use Savitzky-Golay for the same reasons in ECG denoising research at UCLA. The grippers are not smoothed because open and close are step changes the policy needs to see.

The filter is applied to `action` as well as `observation.state`. For behavior cloning the action is the training label, so this changes the supervision, not just the inputs. The report measures how much on every run. On this dataset the smoothing moves actions by 0.41 mrad on average, 2.3 mrad at the 99th percentile, and 15.7 mrad on the worst single frame, which is small relative to the task.

Bad video frames are masked with a `frame_ok` column instead of deleted. A frame is bad if any camera flags it. Deleting a frame would shift every later frame relative to the joint stream. The `timestamp` column is the shared clock between the two streams and the pipeline never rewrites it, so the cleaned video and joints stay aligned. An episode is dropped if more than 20% of its frames are bad. If the video metrics file is absent the pipeline keeps all frames and the report records that video checks were skipped. If the file exists but an episode has no rows in it, that episode is dropped with an explicit reason, because its video cannot be checked while every other episode's can.

On this dataset all 50 episodes pass and 707 frames are masked. Each decision and its reason is written to `curated/curation_report.json`.

The curated output is one parquet per episode plus `curated/meta/info.json` with updated episode and frame counts. It is not directly loadable with the `lerobot` library, because the videos are not re-encoded and the per episode statistics are not regenerated. The intended use is joining `frame_ok` and the smoothed joints onto the source dataset by `episode_index` and `frame_index`.

## Validation

None of the drop filters fire on this dataset, so `validate.py` tests them on corrupted copies of a real episode. It injects NaNs, repeated velocity spikes, a truncation to 1 second, a joint held at one value for 1.6 seconds, video flags covering 40% of frames, and an episode absent from the video metrics. Each corruption is dropped with the matching reason, a lightly flagged copy is kept with its frames masked, and a clean copy passes untouched.

The blur, exposure, and occlusion thresholds also never fire on this dataset, so the same script tests them on corrupted copies of a real frame. A Gaussian blurred copy, a darkened copy, a brightened copy, a mostly blacked out copy, an identical frame pair, and a jump between two different frames each raise the matching flag, and the unmodified frame raises none. Run it with `.venv/bin/python src/validate.py`.

## Design notes

`docs/labeling.md` covers the labeling schema, tooling, annotator agreement, and label alignment across streams. `docs/evaluation.md` covers the evaluation protocol, debugging a policy that works in sim but fails on the robot, and a wrist camera success detector. `docs/vla.md` covers fine tuning a pretrained VLA on this data and the failure modes of egocentric input.

## Next steps

Run the pipeline on a real wrist camera dataset to test the blur and exposure checks, which sim cannot trigger. Measure camera latency per rig instead of trusting the recorded timestamps. Train ACT on the curated set and the raw set to measure whether the cleaning improves the policy. Build the success detector described in `docs/evaluation.md`.
