# Labeling

## Teleoperation

For pick and place episodes I would label at the episode level and the segment level, and derive frame level labels automatically. Each episode gets an outcome, a failure mode if it failed, and a flag if the operator visibly corrected mid episode. Corrected demos are still usable for training but should be separable. Segments are the task phases: reach, grasp, transfer, align, insert, retreat. Phase boundaries are stored as timestamps. Frame level events like gripper open and close are computed from the joint stream. Hand labeling at 50 Hz is not practical.

The tool is Label Studio. It shows video and time series side by side on the same clock, and its Python SDK lets a heuristic segmenter prefill phase boundaries from gripper events and speed minima, so annotators correct labels instead of creating them. CVAT is stronger for pixel masks, but this schema has none. When I labeled images for underwater object detection at AVBotz, correcting prefilled labels was much faster than labeling from scratch.

For agreement, exact frame match at 50 Hz is too strict. Two annotators clicking 100 ms apart on the same boundary should count as agreement. I would count boundaries as agreeing when they fall within 250 ms and report that rate per phase, along with temporal overlap per segment. If one phase consistently scores low, the phase definition is ambiguous and the guideline needs revision.

## Egocentric

Joint labels describe what the arm did. Egocentric labels describe the interaction. I would label object interaction events such as first contact and release, coordination phases such as visual servoing versus moving while the object is out of frame, the first frame where a failure becomes visible, and a coarse grid cell marking where the target is in the image. Failure moments are the most important of these. A slipping object is visible in the wrist camera before the joints show any change.

For alignment, every label is a timestamp on the joint stream clock, never a frame number. Camera latency is measured once per rig by cross correlating motion in the video against motion in the joints, and the offset is stored with the rig. Labels keyed to frame numbers become invalid when curation drops a frame. Timestamps do not. Visual phases and joint phases do not always line up. A transfer in joint space can span two visual phases, so both label tracks are kept along with a mapping between them.
