# Stabilization quality report - Copy of 20210615_SharkSUPClose (2).mp4

Reference frame: **0**. Frames processed: **1271** (0-1270). fps from file: **29.970030** (annotation-derived: 29.970030). Resolution 3840x2160, features detected at 960px wide (s=0.2500).

No altitude telemetry exists for this footage; nothing here converts pixels to metres. Scale-free quantities are normalised by each track's L_ref, the 95th percentile nose-tail chord.


## The falsifiable prediction

- speeds UP: median px/s 45.6 -> 45.7, stabilized/raw = **1.002x** (as predicted)  [local chain]
- divergence DOWN: median 67.5 -> 62.7 deg, change = **-4.8 deg** (as predicted)  [local chain]
- **Both predictions hold.**


## Feature supply - is there anything to match on?

These numbers are deliberately reported apart from the motion estimates. Few keypoints means the water had no texture; a bad fit with plenty of keypoints means the method failed. They are different failures and they need different responses.

| quantity | median | p10 | min | max |
|---|---|---|---|---|
| keypoints per frame pair (min of the two frames) | 5954 | 5893 | 5832 | 6000 |
| matches after ratio test | 1541 | 1406 | 1258 | 2040 |
| RANSAC inliers | 741 | 624 | 285 | 1120 |
| inlier ratio | 0.483 | 0.431 | 0.187 | 0.580 |
| median inlier reproj error (full-res px) | 0.02 | 0.01 | 0.00 | 1.87 |

Detector used: ORB on 1270 pairs.
Masking: 705 exact + 7150 carried-forward circles of radius 150px (carried circles grow up to 1.5x with age), plus a 192px margin at every frame edge.


## Frame-pair outcomes

- frame pairs attempted: **1270**
- estimated: **1270** (100.0%)
- FAILED: **0** (0.0%)
- estimated but below the quality gate (<20 inliers or inlier ratio <0.25): **26** (2.0%)

### Model chosen

| model | DOF | pairs | share |
|---|---|---|---|
| translation | 2 | 1269 | 99.9% |
| similarity | 4 | 1 | 0.1% |
| affine | 6 | 0 | 0.0% |
| homography | 8 | 0 | 0.0% |
| FAILED | - | 0 | 0.0% |

Escalation rule in force: median inlier reprojection error must exceed 2.0 full-res px AND the inlier count must reach 4x the next model's DOF, and the richer model must actually fit better. RANSAC threshold 3.0 full-res px.


## Camera motion

- per-pair translation of the frame centre: median **0.02 px**, p90 0.04, max 7.61 px/frame (= 0.6 px/s at the median)
- per-pair rotation: median +0.0000 deg, |max| 0.1988 deg
- per-pair scale: median 1.000000, range 1.000000 - 1.003219
- cumulative displacement of the last frame's centre relative to the reference frame: **62.6 px** (-32.6, -53.4), net rotation +0.199 deg, net scale 0.9968

## Drift

Forward-backward consistency: the chain is composed forward across a window using the forward fits, then back across the same frames using the **independently estimated** backward fits, and a 5x5 grid of test points is measured for how far it fails to return. Using the inverse of the forward fit would make this test pass by construction, so it is not used. Windows containing a failed pair are skipped.

| window (frames) | elapsed (s) | windows tested | median residual (px) | p90 | max |
|---|---|---|---|---|---|
| 1 | 0.03 | 127 | 0.00 | 0.01 | 0.53 |
| 2 | 0.07 | 127 | 0.00 | 0.01 | 0.53 |
| 5 | 0.17 | 127 | 0.00 | 0.02 | 5.62 |
| 10 | 0.33 | 127 | 0.01 | 0.02 | 5.62 |
| 15 | 0.50 | 126 | 0.01 | 0.03 | 5.81 |
| 30 | 1.00 | 125 | 0.02 | 0.35 | 5.81 |
| 60 | 2.00 | 122 | 0.03 | 0.48 | 5.87 |

### Per-pair error, measured rather than assumed

A short planted-motion test on this clip's own water puts the per-pair estimation error at median **1.58 px**, p90 4.48 px, max 21.95 px (36 trials). The forward-backward round trip closes far tighter than that, which is the tell that it is a lower bound rather than the truth. The accumulation below is floored at the measured value.

### Accumulated drift as a function of elapsed time

Error is accumulated along the actual chain, pair by pair, rather than spread evenly by a clip-wide power law. That matters here: a drone that hovers and then pans accumulates almost nothing during the hover, and a stationary model would call the hover untrustworthy and the pan fine.

Two columns, because which applies depends on whether the per-pair errors are correlated. **The root-sum-square column is the one the trust horizon uses.** The linear column assumes every error points the same direction; these errors come from independently detected feature sets on independent pairs and are close to zero-mean, so the linear figure is a pessimistic bracket, not a prediction. The control clip settles this empirically: on footage scored as having no drone motion, where the true displacement is therefore ~0 and the measured cumulative is 10.6 px over 27 s, the linear column predicts ~1200 px and the RSS column ~42 px. RSS brackets the truth; linear does not.

| elapsed | frame offset | linear (worst case) | root-sum-square |
|---|---|---|---|
| 1s | 30 | 47.5 px | 8.7 px |
| 2s | 60 | 94.9 px | 12.3 px |
| 5s | 150 | 241.3 px | 20.1 px |
| 10s | 300 | 478.6 px | 27.9 px |
| 20s | 599 | 951.5 px | 39.1 px |
| end of clip (42.4s) | 1270 | 2012.9 px | 56.6 px |

In body lengths (L_ref = 117 px): end-of-clip drift is 17.19 BL worst case, 0.48 BL if the per-pair errors are independent.

Fitted growth: drift(n) ~ 0.003 * n^1.12 px (exponent ~0.5 would be a random walk of independent per-pair errors; ~1.0 would be a systematic per-pair bias accumulating linearly).
  - extrapolated drift after  1s (30 frames): **0.2 px**  = 0.00 body lengths
  - extrapolated drift after  2s (60 frames): **0.3 px**  = 0.00 body lengths
  - extrapolated drift after  5s (150 frames): **0.9 px**  = 0.01 body lengths
  - extrapolated drift after 10s (300 frames): **2.0 px**  = 0.02 body lengths
  - extrapolated drift after 20s (599 frames): **4.4 px**  = 0.04 body lengths

**This is a lower bound on true drift.** Any bias shared by the forward and backward estimates cancels in the round trip and is invisible to this test. The ocean has no landmarks to check against, so no tighter bound is available from the footage itself.

**Trust horizon:** with a budget of 0.25 body lengths (29 px), the chain is trustworthy for **331 frames = 11.04 s** either side of the reference frame. Beyond frame 331 (t=11.04s) the stabilized coordinates should not be trusted, and stab_reliable is False there.

## Reliability

- frames with stab_reliable=True: **306/1271** (24.1%)
- a frame is reliable only if its own pair passed the quality gate, no FAILED pair lies between it and the reference frame, and it is inside the trust horizon.
- no chain breaks: every pair from the reference frame onward was estimated.
- no drift hotspots: every 30-frame round trip closed within the 29px budget.
- unreliable time ranges (shaded in every plot): 3.64-3.64s, 3.70-4.47s, 4.57-4.57s, 11.08-42.38s

## Per-track kinematics

Speeds and divergence are computed identically on raw and on stabilized coordinates: centroid = midpoint(nose, tail), consecutive observations only, gaps skipped and never interpolated across, and intervals whose displacement is below one sigma of click noise dropped from the divergence (their direction is undefined). BL/s uses the RAW L_ref for both columns so the comparison isolates the motion change.

Two stabilized columns are given. **Local chain is the headline.** A speed or a divergence is a property of one interval, and an interval spans one annotation step -- ten frames here -- so it only needs a ten-link transform chain. The global column maps both endpoints all the way back to the reference frame and therefore inherits the entire clip's accumulated drift for no benefit: the reference frame cancels out of a difference anyway. Where the two disagree, the local column is the one to believe, and the gap between them is a direct readout of how much the long chain has drifted.

| track | n obs | L_ref px | sigma px | median px/s raw -> **local** (global) | ratio **local** (global) | median BL/s raw -> **local** | p90 BL/s raw -> **local** | max BL/s raw -> **local** | median div raw -> **local** (global) | local chain drift px |
|---|---|---|---|---|---|---|---|---|---|---|
| shark 0 | 123 | 137.9 | 4.85 | 45.6 -> **45.7** (45.6) | **1.002x** (0.998x) | 0.331 -> **0.331** | 0.559 -> **0.555** | 1.244 -> **0.714** | 45.2 -> **47.2** (45.0) deg | med 5.00, max 7.36 |
| shark 1 | 127 | 110.4 | 4.66 | 35.5 -> **34.7** (34.6) | **0.978x** (0.975x) | 0.322 -> **0.315** | 0.604 -> **0.607** | 1.542 -> **1.218** | 67.5 -> **62.7** (62.7) deg | med 5.00, max 7.36 |
| shark 2 | 81 | 117.1 | 4.17 | 47.6 -> **47.4** (47.3) | **0.997x** (0.994x) | 0.406 -> **0.405** | 0.632 -> **0.633** | 0.769 -> **0.767** | 75.6 -> **75.2** (75.2) deg | med 5.00, max 5.00 |

For scale: the local chain spans 10 pairs per interval against 1270 pairs for the global chain, and drift grows with chain length.

- shark 0 (global chain): restricting to intervals that pass the reliability gate drops 91 of 121 intervals; median px/s over what survives = 39.1 (n=30).

- shark 1 (global chain): restricting to intervals that pass the reliability gate drops 96 of 126 intervals; median px/s over what survives = 41.8 (n=30).

- shark 2 (global chain): restricting to intervals that pass the reliability gate drops 70 of 79 intervals; median px/s over what survives = 40.2 (n=9).

## Outputs

- `annotations/Copy of 20210615_SharkSUPClose (2)_stabilized.csv`
- `audit/stabilize/Copy of 20210615_SharkSUPClose (2)_frame_pairs.csv`
- `figures/Copy of 20210615_SharkSUPClose (2)_raw_vs_stabilized.png`
- `figures/Copy of 20210615_SharkSUPClose (2)_camera_motion.png`
- `figures/Copy of 20210615_SharkSUPClose (2)_drift.png`
- `figures/Copy of 20210615_SharkSUPClose (2)_speed_raw_vs_stabilized.png`
- `figures/Copy of 20210615_SharkSUPClose (2)_divergence_raw_vs_stabilized.png`
- `audit/stabilize/Copy of 20210615_SharkSUPClose (2)_quality.md` (this file)

Source video and the original points CSV were opened read-only and are unmodified.

