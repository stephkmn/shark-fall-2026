# Stabilization quality report - Copy of 20210615_SharkBetweenSurferSUP2.mp4

Reference frame: **0**. Frames processed: **821** (0-820). fps from file: **29.970031** (annotation-derived: 29.970030). Resolution 3840x2160, features detected at 960px wide (s=0.2500).

No altitude telemetry exists for this footage; nothing here converts pixels to metres. Scale-free quantities are normalised by each track's L_ref, the 95th percentile nose-tail chord.


## The falsifiable prediction

- speeds UP: median px/s 37.7 -> 37.8, stabilized/raw = **1.001x** (as predicted)
- divergence DOWN: median 16.8 -> 16.7 deg, change = **-0.2 deg** (as predicted)
- **Both predictions hold.**


## Feature supply - is there anything to match on?

These numbers are deliberately reported apart from the motion estimates. Few keypoints means the water had no texture; a bad fit with plenty of keypoints means the method failed. They are different failures and they need different responses.

| quantity | median | p10 | min | max |
|---|---|---|---|---|
| keypoints per frame pair (min of the two frames) | 4911 | 4640 | 4367 | 5048 |
| matches after ratio test | 1622 | 1431 | 1211 | 2041 |
| RANSAC inliers | 990 | 849 | 668 | 1305 |
| inlier ratio | 0.610 | 0.580 | 0.525 | 0.657 |
| median inlier reproj error (full-res px) | 0.01 | 0.01 | 0.00 | 0.05 |

Detector used: ORB on 820 pairs.
Masking: 144 exact + 1779 carried-forward circles of radius 150px (carried circles grow up to 1.5x with age), plus a 192px margin at every frame edge.


## Frame-pair outcomes

- frame pairs attempted: **820**
- estimated: **820** (100.0%)
- FAILED: **0** (0.0%)
- estimated but below the quality gate (<20 inliers or inlier ratio <0.25): **0** (0.0%)

### Model chosen

| model | DOF | pairs | share |
|---|---|---|---|
| translation | 2 | 820 | 100.0% |
| similarity | 4 | 0 | 0.0% |
| affine | 6 | 0 | 0.0% |
| homography | 8 | 0 | 0.0% |
| FAILED | - | 0 | 0.0% |

Escalation rule in force: median inlier reprojection error must exceed 2.0 full-res px AND the inlier count must reach 4x the next model's DOF, and the richer model must actually fit better. RANSAC threshold 3.0 full-res px.


## Camera motion

- per-pair translation of the frame centre: median **0.01 px**, p90 0.03, max 0.05 px/frame (= 0.4 px/s at the median)
- per-pair rotation: median +0.0000 deg, |max| 0.0000 deg
- per-pair scale: median 1.000000, range 1.000000 - 1.000000
- cumulative displacement of the last frame's centre relative to the reference frame: **10.6 px** (-10.4, +2.0), net rotation +0.000 deg, net scale 1.0000

## Drift

Forward-backward consistency: the chain is composed forward across a window using the forward fits, then back across the same frames using the **independently estimated** backward fits, and a 5x5 grid of test points is measured for how far it fails to return. Using the inverse of the forward fit would make this test pass by construction, so it is not used. Windows containing a failed pair are skipped.

| window (frames) | elapsed (s) | windows tested | median residual (px) | p90 | max |
|---|---|---|---|---|---|
| 1 | 0.03 | 82 | 0.00 | 0.00 | 0.01 |
| 2 | 0.07 | 82 | 0.00 | 0.01 | 0.01 |
| 5 | 0.17 | 82 | 0.00 | 0.01 | 0.02 |
| 10 | 0.33 | 82 | 0.00 | 0.02 | 0.33 |
| 15 | 0.50 | 81 | 0.01 | 0.02 | 0.33 |
| 30 | 1.00 | 80 | 0.01 | 0.02 | 0.33 |
| 60 | 2.00 | 77 | 0.02 | 0.03 | 0.36 |

### Per-pair error, measured rather than assumed

A short planted-motion test on this clip's own water puts the per-pair estimation error at median **1.47 px**, p90 4.31 px, max 10.63 px (36 trials). The forward-backward round trip closes far tighter than that, which is the tell that it is a lower bound rather than the truth. The accumulation below is floored at the measured value.

### Accumulated drift as a function of elapsed time

Error is accumulated along the actual chain, pair by pair, rather than spread evenly by a clip-wide power law. That matters here: a drone that hovers and then pans accumulates almost nothing during the hover, and a stationary model would call the hover untrustworthy and the pan fine.

Two columns, because which applies depends on whether the per-pair errors are correlated. **The root-sum-square column is the one the trust horizon uses.** The linear column assumes every error points the same direction; these errors come from independently detected feature sets on independent pairs and are close to zero-mean, so the linear figure is a pessimistic bracket, not a prediction. The control clip settles this empirically: on footage scored as having no drone motion, where the true displacement is therefore ~0 and the measured cumulative is 10.6 px over 27 s, the linear column predicts ~1200 px and the RSS column ~42 px. RSS brackets the truth; linear does not.

| elapsed | frame offset | linear (worst case) | root-sum-square |
|---|---|---|---|
| 1s | 30 | 44.1 px | 8.0 px |
| 2s | 60 | 88.2 px | 11.4 px |
| 5s | 150 | 220.4 px | 18.0 px |
| 10s | 300 | 440.8 px | 25.4 px |
| 20s | 599 | 880.1 px | 36.0 px |
| end of clip (27.4s) | 820 | 1204.9 px | 42.1 px |

In body lengths (L_ref = 123 px): end-of-clip drift is 9.82 BL worst case, 0.34 BL if the per-pair errors are independent.

Fitted growth: drift(n) ~ 0.003 * n^0.56 px (exponent ~0.5 would be a random walk of independent per-pair errors; ~1.0 would be a systematic per-pair bias accumulating linearly).
  - extrapolated drift after  1s (30 frames): **0.0 px**  = 0.00 body lengths
  - extrapolated drift after  2s (60 frames): **0.0 px**  = 0.00 body lengths
  - extrapolated drift after  5s (150 frames): **0.1 px**  = 0.00 body lengths
  - extrapolated drift after 10s (300 frames): **0.1 px**  = 0.00 body lengths
  - extrapolated drift after 20s (599 frames): **0.1 px**  = 0.00 body lengths

**This is a lower bound on true drift.** Any bias shared by the forward and backward estimates cancels in the round trip and is invisible to this test. The ocean has no landmarks to check against, so no tighter bound is available from the footage itself.

**Trust horizon:** with a budget of 0.25 body lengths (31 px), the chain is trustworthy for **435 frames = 14.51 s** either side of the reference frame. Beyond frame 435 (t=14.51s) the stabilized coordinates should not be trusted, and stab_reliable is False there.

## Reliability

- frames with stab_reliable=True: **436/821** (53.1%)
- a frame is reliable only if its own pair passed the quality gate, no FAILED pair lies between it and the reference frame, and it is inside the trust horizon.
- no chain breaks: every pair from the reference frame onward was estimated.
- no drift hotspots: every 30-frame round trip closed within the 31px budget.
- unreliable time ranges (shaded in every plot): 14.55-27.36s

## Per-track kinematics

Speeds and divergence are computed identically on raw and on stabilized coordinates: centroid = midpoint(nose, tail), consecutive observations only, gaps skipped and never interpolated across, and intervals whose displacement is below one sigma of click noise dropped from the divergence (their direction is undefined). BL/s uses the RAW L_ref for both columns so the comparison isolates the motion change.

| track | n obs | L_ref raw px | L_ref stab px | sigma px | median px/s raw -> stab | ratio | median BL/s raw -> stab | p90 BL/s raw -> stab | max BL/s raw -> stab | median div raw -> stab |
|---|---|---|---|---|---|---|---|---|---|---|
| shark 0 | 59 | 122.7 | 122.7 | 5.01 | 37.7 -> 37.8 | 1.001x | 0.307 -> 0.308 | 0.526 -> 0.526 | 1.007 -> 1.008 | 16.8 -> 16.7 deg |

- shark 0: restricting to intervals where BOTH endpoints are stab_reliable drops 16 of 54 intervals; median px/s over what survives = 37.0 (n=38).

## Outputs

- `annotations/Copy of 20210615_SharkBetweenSurferSUP2_stabilized.csv`
- `audit/stabilize/Copy of 20210615_SharkBetweenSurferSUP2_frame_pairs.csv`
- `figures/Copy of 20210615_SharkBetweenSurferSUP2_raw_vs_stabilized.png`
- `figures/Copy of 20210615_SharkBetweenSurferSUP2_camera_motion.png`
- `figures/Copy of 20210615_SharkBetweenSurferSUP2_drift.png`
- `figures/Copy of 20210615_SharkBetweenSurferSUP2_speed_raw_vs_stabilized.png`
- `figures/Copy of 20210615_SharkBetweenSurferSUP2_divergence_raw_vs_stabilized.png`
- `audit/stabilize/Copy of 20210615_SharkBetweenSurferSUP2_quality.md` (this file)

Source video and the original points CSV were opened read-only and are unmodified.

