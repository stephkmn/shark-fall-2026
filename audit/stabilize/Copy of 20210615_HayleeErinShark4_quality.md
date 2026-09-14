# Stabilization quality report - Copy of 20210615_HayleeErinShark4.mp4

Reference frame: **0**. Frames processed: **751** (0-750). fps from file: **29.970030** (annotation-derived: 29.970030). Resolution 3840x2160, features detected at 960px wide (s=0.2500).

No altitude telemetry exists for this footage; nothing here converts pixels to metres. Scale-free quantities are normalised by each track's L_ref, the 95th percentile nose-tail chord.


## The falsifiable prediction

- speeds UP: median px/s 51.0 -> 54.5, stabilized/raw = **1.067x** (as predicted)  [local chain]
- divergence DOWN: median 45.3 -> 26.5 deg, change = **-18.7 deg** (as predicted)  [local chain]
- **Both predictions hold.**


## Feature supply - is there anything to match on?

These numbers are deliberately reported apart from the motion estimates. Few keypoints means the water had no texture; a bad fit with plenty of keypoints means the method failed. They are different failures and they need different responses.

| quantity | median | p10 | min | max |
|---|---|---|---|---|
| keypoints per frame pair (min of the two frames) | 3792 | 2156 | 237 | 5057 |
| matches after ratio test | 2363 | 1340 | 133 | 3784 |
| RANSAC inliers | 1252 | 565 | 13 | 2646 |
| inlier ratio | 0.529 | 0.410 | 0.091 | 0.745 |
| median inlier reproj error (full-res px) | 0.03 | 0.01 | 0.00 | 1.99 |

Detector used: ORB on 750 pairs.
Masking: 167 exact + 1785 carried-forward circles of radius 150px (carried circles grow up to 1.5x with age), plus a 192px margin at every frame edge.


## Frame-pair outcomes

- frame pairs attempted: **750**
- estimated: **750** (100.0%)
- FAILED: **0** (0.0%)
- estimated but below the quality gate (<20 inliers or inlier ratio <0.25): **15** (2.0%)

### Model chosen

| model | DOF | pairs | share |
|---|---|---|---|
| translation | 2 | 698 | 93.1% |
| similarity | 4 | 52 | 6.9% |
| affine | 6 | 0 | 0.0% |
| homography | 8 | 0 | 0.0% |
| FAILED | - | 0 | 0.0% |

Escalation rule in force: median inlier reprojection error must exceed 2.0 full-res px AND the inlier count must reach 4x the next model's DOF, and the richer model must actually fit better. RANSAC threshold 3.0 full-res px.


## Camera motion

- per-pair translation of the frame centre: median **0.03 px**, p90 6.18, max 58.12 px/frame (= 1.0 px/s at the median)
- per-pair rotation: median +0.0000 deg, |max| 1.1625 deg
- per-pair scale: median 1.000000, range 0.997116 - 1.003997
- cumulative displacement of the last frame's centre relative to the reference frame: **1607.1 px** (-118.7, -1602.7), net rotation -3.954 deg, net scale 1.0457

## Drift

Forward-backward consistency: the chain is composed forward across a window using the forward fits, then back across the same frames using the **independently estimated** backward fits, and a 5x5 grid of test points is measured for how far it fails to return. Using the inverse of the forward fit would make this test pass by construction, so it is not used. Windows containing a failed pair are skipped.

| window (frames) | elapsed (s) | windows tested | median residual (px) | p90 | max |
|---|---|---|---|---|---|
| 1 | 0.03 | 75 | 0.00 | 0.02 | 0.56 |
| 2 | 0.07 | 75 | 0.00 | 0.05 | 1.50 |
| 5 | 0.17 | 75 | 0.01 | 0.59 | 5.20 |
| 10 | 0.33 | 75 | 0.02 | 0.82 | 12.93 |
| 15 | 0.50 | 74 | 0.03 | 1.14 | 12.91 |
| 30 | 1.00 | 73 | 0.36 | 2.93 | 13.16 |
| 60 | 2.00 | 70 | 0.54 | 5.60 | 13.18 |

### Per-pair error, measured rather than assumed

A short planted-motion test on this clip's own water puts the per-pair estimation error at median **1.07 px**, p90 2.46 px, max 8.02 px (36 trials). The forward-backward round trip closes far tighter than that, which is the tell that it is a lower bound rather than the truth. The accumulation below is floored at the measured value.

### Accumulated drift as a function of elapsed time

Error is accumulated along the actual chain, pair by pair, rather than spread evenly by a clip-wide power law. That matters here: a drone that hovers and then pans accumulates almost nothing during the hover, and a stationary model would call the hover untrustworthy and the pan fine.

Two columns, because which applies depends on whether the per-pair errors are correlated. **The root-sum-square column is the one the trust horizon uses.** The linear column assumes every error points the same direction; these errors come from independently detected feature sets on independent pairs and are close to zero-mean, so the linear figure is a pessimistic bracket, not a prediction. The control clip settles this empirically: on footage scored as having no drone motion, where the true displacement is therefore ~0 and the measured cumulative is 10.6 px over 27 s, the linear column predicts ~1200 px and the RSS column ~42 px. RSS brackets the truth; linear does not.

| elapsed | frame offset | linear (worst case) | root-sum-square |
|---|---|---|---|
| 1s | 30 | 32.2 px | 5.9 px |
| 2s | 60 | 64.4 px | 8.3 px |
| 5s | 150 | 181.5 px | 19.3 px |
| 10s | 300 | 342.5 px | 23.3 px |
| 20s | 599 | 668.5 px | 30.4 px |
| end of clip (25.0s) | 750 | 830.6 px | 33.1 px |

In body lengths (L_ref = 155 px): end-of-clip drift is 5.35 BL worst case, 0.21 BL if the per-pair errors are independent.

Fitted growth: drift(n) ~ 0.025 * n^1.41 px (exponent ~0.5 would be a random walk of independent per-pair errors; ~1.0 would be a systematic per-pair bias accumulating linearly).
  - extrapolated drift after  1s (30 frames): **3.1 px**  = 0.02 body lengths
  - extrapolated drift after  2s (60 frames): **8.1 px**  = 0.05 body lengths
  - extrapolated drift after  5s (150 frames): **29.6 px**  = 0.19 body lengths
  - extrapolated drift after 10s (300 frames): **78.8 px**  = 0.51 body lengths
  - extrapolated drift after 20s (599 frames): **209.2 px**  = 1.35 body lengths

**This is a lower bound on true drift.** Any bias shared by the forward and backward estimates cancels in the round trip and is invisible to this test. The ocean has no landmarks to check against, so no tighter bound is available from the footage itself.

For contrast, the stationary power law alone would put the horizon at 181 frames (6.04s). The chain-accumulated figure above is the one used, because it respects where the motion actually is.

**Trust horizon:** extrapolated drift stays under the 0.25 body-length budget (39 px) for the whole clip.

## Reliability

- frames with stab_reliable=True: **736/751** (98.0%)
- a frame is reliable only if its own pair passed the quality gate, no FAILED pair lies between it and the reference frame, and it is inside the trust horizon.
- no chain breaks: every pair from the reference frame onward was estimated.
- no drift hotspots: every 30-frame round trip closed within the 39px budget.
- unreliable time ranges (shaded in every plot): 22.96-23.19s, 24.76-24.82s, 24.89-24.89s, 24.96-25.02s

## Per-track kinematics

Speeds and divergence are computed identically on raw and on stabilized coordinates: centroid = midpoint(nose, tail), consecutive observations only, gaps skipped and never interpolated across, and intervals whose displacement is below one sigma of click noise dropped from the divergence (their direction is undefined). BL/s uses the RAW L_ref for both columns so the comparison isolates the motion change.

Two stabilized columns are given. **Local chain is the headline.** A speed or a divergence is a property of one interval, and an interval spans one annotation step -- ten frames here -- so it only needs a ten-link transform chain. The global column maps both endpoints all the way back to the reference frame and therefore inherits the entire clip's accumulated drift for no benefit: the reference frame cancels out of a difference anyway. Where the two disagree, the local column is the one to believe, and the gap between them is a direct readout of how much the long chain has drifted.

| track | n obs | L_ref px | sigma px | median px/s raw -> **local** (global) | ratio **local** (global) | median BL/s raw -> **local** | p90 BL/s raw -> **local** | max BL/s raw -> **local** | median div raw -> **local** (global) | local chain drift px |
|---|---|---|---|---|---|---|---|---|---|---|
| shark 0 | 76 | 155.3 | 4.49 | 51.0 -> **54.5** (55.6) | **1.067x** (1.090x) | 0.329 -> **0.351** | 0.788 -> **1.094** | 8.165 -> **4.391** | 45.3 -> **26.5** (26.5) deg | med 3.39, max 10.87 |

For scale: the local chain spans 10 pairs per interval against 750 pairs for the global chain, and drift grows with chain length.

- **shark 0: speed sanity check.** Intervals above 5.0 BL/s, which no shark cruises at: 3 raw, **0 local chain**, 0 global chain, out of 75. Stabilized intervals above that bound are more likely invented by the transform than swum by the animal - check whether they fall inside a drift hotspot or a chain break before using them.

- shark 0 (global chain): restricting to intervals that pass the reliability gate drops 3 of 75 intervals; median px/s over what survives = 55.3 (n=72).

## Outputs

- `annotations/Copy of 20210615_HayleeErinShark4_stabilized.csv`
- `audit/stabilize/Copy of 20210615_HayleeErinShark4_frame_pairs.csv`
- `figures/Copy of 20210615_HayleeErinShark4_raw_vs_stabilized.png`
- `figures/Copy of 20210615_HayleeErinShark4_camera_motion.png`
- `figures/Copy of 20210615_HayleeErinShark4_drift.png`
- `figures/Copy of 20210615_HayleeErinShark4_speed_raw_vs_stabilized.png`
- `figures/Copy of 20210615_HayleeErinShark4_divergence_raw_vs_stabilized.png`
- `audit/stabilize/Copy of 20210615_HayleeErinShark4_quality.md` (this file)

Source video and the original points CSV were opened read-only and are unmodified.

