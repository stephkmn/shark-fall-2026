# Stabilization quality report - Copy of 20210615_SharkCloseToShoreSurfers3.mp4

Reference frame: **0**. Frames processed: **611** (0-610). fps from file: **29.970031** (annotation-derived: 29.970029). Resolution 3840x2160, features detected at 960px wide (s=0.2500).

No altitude telemetry exists for this footage; nothing here converts pixels to metres. Scale-free quantities are normalised by each track's L_ref, the 95th percentile nose-tail chord.


## The falsifiable prediction

- speeds NOT up: median px/s 43.7 -> 35.5, stabilized/raw = **0.811x** (AGAINST the prediction)  [local chain]
- divergence DOWN: median 33.8 -> 28.7 deg, change = **-5.1 deg** (as predicted)  [local chain]
- **One prediction holds and one does not.** Treat this clip as inconclusive on its own.


## Feature supply - is there anything to match on?

These numbers are deliberately reported apart from the motion estimates. Few keypoints means the water had no texture; a bad fit with plenty of keypoints means the method failed. They are different failures and they need different responses.

| quantity | median | p10 | min | max |
|---|---|---|---|---|
| keypoints per frame pair (min of the two frames) | 5909 | 5799 | 5774 | 5960 |
| matches after ratio test | 3968 | 3745 | 3490 | 4607 |
| RANSAC inliers | 2718 | 2097 | 1279 | 3971 |
| inlier ratio | 0.699 | 0.541 | 0.350 | 0.862 |
| median inlier reproj error (full-res px) | 0.01 | 0.00 | 0.00 | 1.98 |

Detector used: ORB on 610 pairs.
Masking: 120 exact + 1443 carried-forward circles of radius 150px (carried circles grow up to 1.5x with age), plus a 192px margin at every frame edge.


## Frame-pair outcomes

- frame pairs attempted: **610**
- estimated: **610** (100.0%)
- FAILED: **0** (0.0%)
- estimated but below the quality gate (<20 inliers or inlier ratio <0.25): **0** (0.0%)

### Model chosen

| model | DOF | pairs | share |
|---|---|---|---|
| translation | 2 | 589 | 96.6% |
| similarity | 4 | 21 | 3.4% |
| affine | 6 | 0 | 0.0% |
| homography | 8 | 0 | 0.0% |
| FAILED | - | 0 | 0.0% |

Escalation rule in force: median inlier reprojection error must exceed 2.0 full-res px AND the inlier count must reach 4x the next model's DOF, and the richer model must actually fit better. RANSAC threshold 3.0 full-res px.


## Camera motion

- per-pair translation of the frame centre: median **0.01 px**, p90 11.87, max 47.91 px/frame (= 0.2 px/s at the median)
- per-pair rotation: median +0.0000 deg, |max| 0.0526 deg
- per-pair scale: median 1.000000, range 0.998015 - 1.001293
- cumulative displacement of the last frame's centre relative to the reference frame: **310.6 px** (+0.8, -310.6), net rotation +0.086 deg, net scale 1.0001

## Drift

Forward-backward consistency: the chain is composed forward across a window using the forward fits, then back across the same frames using the **independently estimated** backward fits, and a 5x5 grid of test points is measured for how far it fails to return. Using the inverse of the forward fit would make this test pass by construction, so it is not used. Windows containing a failed pair are skipped.

| window (frames) | elapsed (s) | windows tested | median residual (px) | p90 | max |
|---|---|---|---|---|---|
| 1 | 0.03 | 61 | 0.00 | 0.00 | 0.87 |
| 2 | 0.07 | 61 | 0.00 | 0.01 | 3.35 |
| 5 | 0.17 | 61 | 0.00 | 0.02 | 3.92 |
| 10 | 0.33 | 61 | 0.00 | 0.81 | 3.92 |
| 15 | 0.50 | 60 | 0.01 | 0.90 | 3.92 |
| 30 | 1.00 | 59 | 0.01 | 1.53 | 4.48 |
| 60 | 2.00 | 56 | 0.03 | 3.14 | 4.58 |

### Per-pair error, measured rather than assumed

A short planted-motion test on this clip's own water puts the per-pair estimation error at median **0.68 px**, p90 3.45 px, max 13.62 px (36 trials). The forward-backward round trip closes far tighter than that, which is the tell that it is a lower bound rather than the truth. The accumulation below is floored at the measured value.

### Accumulated drift as a function of elapsed time

Error is accumulated along the actual chain, pair by pair, rather than spread evenly by a clip-wide power law. That matters here: a drone that hovers and then pans accumulates almost nothing during the hover, and a stationary model would call the hover untrustworthy and the pan fine.

Two columns, because which applies depends on whether the per-pair errors are correlated. **The root-sum-square column is the one the trust horizon uses.** The linear column assumes every error points the same direction; these errors come from independently detected feature sets on independent pairs and are close to zero-mean, so the linear figure is a pessimistic bracket, not a prediction. The control clip settles this empirically: on footage scored as having no drone motion, where the true displacement is therefore ~0 and the measured cumulative is 10.6 px over 27 s, the linear column predicts ~1200 px and the RSS column ~42 px. RSS brackets the truth; linear does not.

| elapsed | frame offset | linear (worst case) | root-sum-square |
|---|---|---|---|
| 1s | 30 | 20.5 px | 3.7 px |
| 2s | 60 | 40.9 px | 5.3 px |
| 5s | 150 | 102.3 px | 8.4 px |
| 10s | 300 | 204.6 px | 11.8 px |
| 20s | 599 | 413.5 px | 17.1 px |
| end of clip (20.4s) | 610 | 422.5 px | 17.4 px |

In body lengths (L_ref = 109 px): end-of-clip drift is 3.89 BL worst case, 0.16 BL if the per-pair errors are independent.

Fitted growth: drift(n) ~ 0.003 * n^1.88 px (exponent ~0.5 would be a random walk of independent per-pair errors; ~1.0 would be a systematic per-pair bias accumulating linearly).
  - extrapolated drift after  1s (30 frames): **1.6 px**  = 0.02 body lengths
  - extrapolated drift after  2s (60 frames): **6.0 px**  = 0.06 body lengths
  - extrapolated drift after  5s (150 frames): **33.6 px**  = 0.31 body lengths
  - extrapolated drift after 10s (300 frames): **123.8 px**  = 1.14 body lengths
  - extrapolated drift after 20s (599 frames): **454.2 px**  = 4.18 body lengths

**This is a lower bound on true drift.** Any bias shared by the forward and backward estimates cancels in the round trip and is invisible to this test. The ocean has no landmarks to check against, so no tighter bound is available from the footage itself.

For contrast, the stationary power law alone would put the horizon at 133 frames (4.44s). The chain-accumulated figure above is the one used, because it respects where the motion actually is.

**Trust horizon:** extrapolated drift stays under the 0.25 body-length budget (27 px) for the whole clip.

## Reliability

- frames with stab_reliable=True: **611/611** (100.0%)
- a frame is reliable only if its own pair passed the quality gate, no FAILED pair lies between it and the reference frame, and it is inside the trust horizon.
- no chain breaks: every pair from the reference frame onward was estimated.
- no drift hotspots: every 30-frame round trip closed within the 27px budget.
- no unreliable time ranges.

## Per-track kinematics

Speeds and divergence are computed identically on raw and on stabilized coordinates: centroid = midpoint(nose, tail), consecutive observations only, gaps skipped and never interpolated across, and intervals whose displacement is below one sigma of click noise dropped from the divergence (their direction is undefined). BL/s uses the RAW L_ref for both columns so the comparison isolates the motion change.

Two stabilized columns are given. **Local chain is the headline.** A speed or a divergence is a property of one interval, and an interval spans one annotation step -- ten frames here -- so it only needs a ten-link transform chain. The global column maps both endpoints all the way back to the reference frame and therefore inherits the entire clip's accumulated drift for no benefit: the reference frame cancels out of a difference anyway. Where the two disagree, the local column is the one to believe, and the gap between them is a direct readout of how much the long chain has drifted.

| track | n obs | L_ref px | sigma px | median px/s raw -> **local** (global) | ratio **local** (global) | median BL/s raw -> **local** | p90 BL/s raw -> **local** | max BL/s raw -> **local** | median div raw -> **local** (global) | local chain drift px |
|---|---|---|---|---|---|---|---|---|---|---|
| shark 0 | 50 | 108.7 | 6.00 | 43.7 -> **35.5** (35.5) | **0.811x** (0.811x) | 0.402 -> **0.326** | 3.145 -> **0.830** | 12.906 -> **1.105** | 33.8 -> **28.7** (28.7) deg | med 2.16, max 2.96 |

For scale: the local chain spans 10 pairs per interval against 610 pairs for the global chain, and drift grows with chain length.

- **shark 0: speed sanity check.** Intervals above 5.0 BL/s, which no shark cruises at: 3 raw, **0 local chain**, 0 global chain, out of 44. Stabilized intervals above that bound are more likely invented by the transform than swum by the animal - check whether they fall inside a drift hotspot or a chain break before using them.

## Outputs

- `annotations/Copy of 20210615_SharkCloseToShoreSurfers3_stabilized.csv`
- `audit/stabilize/Copy of 20210615_SharkCloseToShoreSurfers3_frame_pairs.csv`
- `figures/Copy of 20210615_SharkCloseToShoreSurfers3_raw_vs_stabilized.png`
- `figures/Copy of 20210615_SharkCloseToShoreSurfers3_camera_motion.png`
- `figures/Copy of 20210615_SharkCloseToShoreSurfers3_drift.png`
- `figures/Copy of 20210615_SharkCloseToShoreSurfers3_speed_raw_vs_stabilized.png`
- `figures/Copy of 20210615_SharkCloseToShoreSurfers3_divergence_raw_vs_stabilized.png`
- `audit/stabilize/Copy of 20210615_SharkCloseToShoreSurfers3_quality.md` (this file)

Source video and the original points CSV were opened read-only and are unmodified.

