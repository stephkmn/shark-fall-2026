# Stabilization quality report - Copy of 20210910_SharkSpeedingPastSurfers.mp4

Reference frame: **0**. Frames processed: **591** (0-590). fps from file: **29.970031** (annotation-derived: 29.970030). Resolution 3840x2160, features detected at 960px wide (s=0.2500).

No altitude telemetry exists for this footage; nothing here converts pixels to metres. Scale-free quantities are normalised by each track's L_ref, the 95th percentile nose-tail chord.


## The falsifiable prediction

- speeds UP: median px/s 222.3 -> 230.8, stabilized/raw = **1.039x** (as predicted)  [local chain]
- divergence: NOT TESTABLE (no usable intervals, or every track is REV-flagged)
- **One prediction holds and one does not.** Treat this clip as inconclusive on its own.


## Feature supply - is there anything to match on?

These numbers are deliberately reported apart from the motion estimates. Few keypoints means the water had no texture; a bad fit with plenty of keypoints means the method failed. They are different failures and they need different responses.

| quantity | median | p10 | min | max |
|---|---|---|---|---|
| keypoints per frame pair (min of the two frames) | 171 | 81 | 4 | 739 |
| matches after ratio test | 99 | 51 | 6 | 418 |
| RANSAC inliers | 58 | 29 | 5 | 195 |
| inlier ratio | 0.600 | 0.412 | 0.200 | 0.909 |
| median inlier reproj error (full-res px) | 0.72 | 0.04 | 0.00 | 2.31 |

Detector used: ORB on 585 pairs, SIFT on 5 pairs.
Masking: 138 exact + 1784 carried-forward circles of radius 150px (carried circles grow up to 1.5x with age), plus a 192px margin at every frame edge.


## Frame-pair outcomes

- frame pairs attempted: **590**
- estimated: **587** (99.5%)
- FAILED: **3** (0.5%)
- estimated but below the quality gate (<20 inliers or inlier ratio <0.25): **22** (3.7%)
- failure reasons: no_features x3
- failed at frames: 528, 537-538

### Model chosen

| model | DOF | pairs | share |
|---|---|---|---|
| translation | 2 | 542 | 91.9% |
| similarity | 4 | 42 | 7.1% |
| affine | 6 | 3 | 0.5% |
| homography | 8 | 0 | 0.0% |
| FAILED | - | 3 | 0.5% |

Escalation rule in force: median inlier reprojection error must exceed 2.0 full-res px AND the inlier count must reach 4x the next model's DOF, and the richer model must actually fit better. RANSAC threshold 3.0 full-res px.


## Camera motion

- per-pair translation of the frame centre: median **7.54 px**, p90 18.66, max 25.12 px/frame (= 226.1 px/s at the median)
- per-pair rotation: median +0.0000 deg, |max| 0.1911 deg
- per-pair scale: median 1.000000, range 0.995425 - 1.003074
- cumulative displacement of the last frame's centre relative to the reference frame: **4522.9 px** (+1661.8, +4206.6), net rotation +0.263 deg, net scale 1.0030

## Drift

Forward-backward consistency: the chain is composed forward across a window using the forward fits, then back across the same frames using the **independently estimated** backward fits, and a 5x5 grid of test points is measured for how far it fails to return. Using the inverse of the forward fit would make this test pass by construction, so it is not used. Windows containing a failed pair are skipped.

| window (frames) | elapsed (s) | windows tested | median residual (px) | p90 | max |
|---|---|---|---|---|---|
| 1 | 0.03 | 59 | 0.00 | 0.00 | 0.01 |
| 2 | 0.07 | 59 | 0.00 | 0.00 | 0.02 |
| 5 | 0.17 | 59 | 0.00 | 0.01 | 0.53 |
| 10 | 0.33 | 57 | 0.00 | 0.11 | 4.65 |
| 15 | 0.50 | 56 | 0.00 | 0.11 | 4.76 |
| 30 | 1.00 | 53 | 0.02 | 0.54 | 4.76 |
| 60 | 2.00 | 47 | 0.05 | 1.02 | 4.80 |

### Per-pair error, measured rather than assumed

A short planted-motion test on this clip's own water puts the per-pair estimation error at median **2.27 px**, p90 14.92 px, max 21.02 px (36 trials). The forward-backward round trip closes far tighter than that, which is the tell that it is a lower bound rather than the truth. The accumulation below is floored at the measured value.

### Accumulated drift as a function of elapsed time

Error is accumulated along the actual chain, pair by pair, rather than spread evenly by a clip-wide power law. That matters here: a drone that hovers and then pans accumulates almost nothing during the hover, and a stationary model would call the hover untrustworthy and the pan fine.

Two columns, because which applies depends on whether the per-pair errors are correlated. **The root-sum-square column is the one the trust horizon uses.** The linear column assumes every error points the same direction; these errors come from independently detected feature sets on independent pairs and are close to zero-mean, so the linear figure is a pessimistic bracket, not a prediction. The control clip settles this empirically: on footage scored as having no drone motion, where the true displacement is therefore ~0 and the measured cumulative is 10.6 px over 27 s, the linear column predicts ~1200 px and the RSS column ~42 px. RSS brackets the truth; linear does not.

| elapsed | frame offset | linear (worst case) | root-sum-square |
|---|---|---|---|
| 1s | 30 | 70.4 px | 13.1 px |
| 2s | 60 | 138.4 px | 18.0 px |
| 5s | 150 | 342.6 px | 28.1 px |
| 10s | 300 | 682.8 px | 39.5 px |
| end of clip (19.7s) | 590 | 1340.6 px | 55.2 px |

In body lengths (L_ref = 288 px): end-of-clip drift is 4.66 BL worst case, 0.19 BL if the per-pair errors are independent.

Fitted growth: drift(n) ~ 0.001 * n^1.67 px (exponent ~0.5 would be a random walk of independent per-pair errors; ~1.0 would be a systematic per-pair bias accumulating linearly).
  - extrapolated drift after  1s (30 frames): **0.4 px**  = 0.00 body lengths
  - extrapolated drift after  2s (60 frames): **1.3 px**  = 0.00 body lengths
  - extrapolated drift after  5s (150 frames): **6.1 px**  = 0.02 body lengths
  - extrapolated drift after 10s (300 frames): **19.4 px**  = 0.07 body lengths

**This is a lower bound on true drift.** Any bias shared by the forward and backward estimates cancels in the round trip and is invisible to this test. The ocean has no landmarks to check against, so no tighter bound is available from the footage itself.

**Trust horizon:** extrapolated drift stays under the 0.25 body-length budget (72 px) for the whole clip.

## Reliability

- frames with stab_reliable=True: **518/591** (87.6%)
- a frame is reliable only if its own pair passed the quality gate, no FAILED pair lies between it and the reference frame, and it is inside the trust horizon.
- chain breaks (identity substituted, loudly): frames 528, 537-538. Every frame past a break stays unreliable for the rest of the clip.
- no drift hotspots: every 30-frame round trip closed within the 72px budget.
- unreliable time ranges (shaded in every plot): 0.20-0.20s, 0.37-0.37s, 0.43-0.43s, 17.15-17.15s, 17.38-17.38s, 17.45-19.69s

## Per-track kinematics

Speeds and divergence are computed identically on raw and on stabilized coordinates: centroid = midpoint(nose, tail), consecutive observations only, gaps skipped and never interpolated across, and intervals whose displacement is below one sigma of click noise dropped from the divergence (their direction is undefined). BL/s uses the RAW L_ref for both columns so the comparison isolates the motion change.

Two stabilized columns are given. **Local chain is the headline.** A speed or a divergence is a property of one interval, and an interval spans one annotation step -- ten frames here -- so it only needs a ten-link transform chain. The global column maps both endpoints all the way back to the reference frame and therefore inherits the entire clip's accumulated drift for no benefit: the reference frame cancels out of a difference anyway. Where the two disagree, the local column is the one to believe, and the gap between them is a direct readout of how much the long chain has drifted.

| track | n obs | L_ref px | sigma px | median px/s raw -> **local** (global) | ratio **local** (global) | median BL/s raw -> **local** | p90 BL/s raw -> **local** | max BL/s raw -> **local** | median div raw -> **local** (global) | local chain drift px |
|---|---|---|---|---|---|---|---|---|---|---|
| shark 0 | 55 | 287.7 | 5.28 | 222.3 -> **230.8** (230.6) | **1.039x** (1.038x) | 0.773 -> **0.803** | 1.192 -> **0.953** | 1.740 -> **1.068** | REV - excluded | med 7.17, max 8.21 |

For scale: the local chain spans 10 pairs per interval against 590 pairs for the global chain, and drift grows with chain length.

2 interval(s) could not be measured on the local chain at all, because a frame pair inside the interval itself failed. Those are dropped, not filled in.

- shark 0 (global chain): restricting to intervals that pass the reliability gate drops 7 of 53 intervals; median px/s over what survives = 230.2 (n=46).

REV-flagged tracks excluded from heading statistics: shark 0. Their nose/tail labels are transposed over part of the track, so the body vector is unusable; their positions are fine and they are kept in the trajectory and speed results.

## Outputs

- `annotations/Copy of 20210910_SharkSpeedingPastSurfers_stabilized.csv`
- `audit/stabilize/Copy of 20210910_SharkSpeedingPastSurfers_frame_pairs.csv`
- `figures/Copy of 20210910_SharkSpeedingPastSurfers_raw_vs_stabilized.png`
- `figures/Copy of 20210910_SharkSpeedingPastSurfers_camera_motion.png`
- `figures/Copy of 20210910_SharkSpeedingPastSurfers_drift.png`
- `figures/Copy of 20210910_SharkSpeedingPastSurfers_speed_raw_vs_stabilized.png`
- `audit/stabilize/Copy of 20210910_SharkSpeedingPastSurfers_quality.md` (this file)

Source video and the original points CSV were opened read-only and are unmodified.

