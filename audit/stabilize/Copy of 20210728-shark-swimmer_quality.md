# Stabilization quality report - Copy of 20210728-shark-swimmer.mp4

Reference frame: **0**. Frames processed: **761** (0-760). fps from file: **29.970031** (annotation-derived: 29.970030). Resolution 3840x2160, features detected at 960px wide (s=0.2500).

No altitude telemetry exists for this footage; nothing here converts pixels to metres. Scale-free quantities are normalised by each track's L_ref, the 95th percentile nose-tail chord.


## The falsifiable prediction

- speeds UP: median px/s 36.9 -> 42.1, stabilized/raw = **1.141x** (as predicted)  [local chain]
- divergence NOT down: median 29.4 -> 42.3 deg, change = **+12.9 deg** (AGAINST the prediction)  [local chain]
- **One prediction holds and one does not.** Treat this clip as inconclusive on its own.


## Feature supply - is there anything to match on?

These numbers are deliberately reported apart from the motion estimates. Few keypoints means the water had no texture; a bad fit with plenty of keypoints means the method failed. They are different failures and they need different responses.

| quantity | median | p10 | min | max |
|---|---|---|---|---|
| keypoints per frame pair (min of the two frames) | 407 | 276 | 150 | 839 |
| matches after ratio test | 171 | 117 | 69 | 411 |
| RANSAC inliers | 97 | 58 | 13 | 247 |
| inlier ratio | 0.568 | 0.398 | 0.122 | 0.866 |
| median inlier reproj error (full-res px) | 0.08 | 0.02 | 0.00 | 2.02 |

Detector used: ORB on 760 pairs.
Masking: 170 exact + 1973 carried-forward circles of radius 150px (carried circles grow up to 1.5x with age), plus a 192px margin at every frame edge.


## Frame-pair outcomes

- frame pairs attempted: **760**
- estimated: **760** (100.0%)
- FAILED: **0** (0.0%)
- estimated but below the quality gate (<20 inliers or inlier ratio <0.25): **21** (2.8%)

### Model chosen

| model | DOF | pairs | share |
|---|---|---|---|
| translation | 2 | 728 | 95.8% |
| similarity | 4 | 32 | 4.2% |
| affine | 6 | 0 | 0.0% |
| homography | 8 | 0 | 0.0% |
| FAILED | - | 0 | 0.0% |

Escalation rule in force: median inlier reprojection error must exceed 2.0 full-res px AND the inlier count must reach 4x the next model's DOF, and the richer model must actually fit better. RANSAC threshold 3.0 full-res px.


## Camera motion

- per-pair translation of the frame centre: median **0.08 px**, p90 4.15, max 20.19 px/frame (= 2.4 px/s at the median)
- per-pair rotation: median +0.0000 deg, |max| 1.0230 deg
- per-pair scale: median 1.000000, range 0.996128 - 1.005595
- cumulative displacement of the last frame's centre relative to the reference frame: **416.6 px** (-197.5, -366.9), net rotation +3.219 deg, net scale 1.0150

## Drift

Forward-backward consistency: the chain is composed forward across a window using the forward fits, then back across the same frames using the **independently estimated** backward fits, and a 5x5 grid of test points is measured for how far it fails to return. Using the inverse of the forward fit would make this test pass by construction, so it is not used. Windows containing a failed pair are skipped.

| window (frames) | elapsed (s) | windows tested | median residual (px) | p90 | max |
|---|---|---|---|---|---|
| 1 | 0.03 | 76 | 0.00 | 0.00 | 0.05 |
| 2 | 0.07 | 76 | 0.00 | 0.00 | 0.08 |
| 5 | 0.17 | 76 | 0.00 | 0.02 | 0.19 |
| 10 | 0.33 | 76 | 0.00 | 0.05 | 0.94 |
| 15 | 0.50 | 75 | 0.00 | 0.07 | 0.94 |
| 30 | 1.00 | 74 | 0.00 | 0.13 | 0.95 |
| 60 | 2.00 | 71 | 0.02 | 0.28 | 0.95 |

### Per-pair error, measured rather than assumed

A short planted-motion test on this clip's own water puts the per-pair estimation error at median **0.56 px**, p90 4.36 px, max 6.14 px (36 trials). The forward-backward round trip closes far tighter than that, which is the tell that it is a lower bound rather than the truth. The accumulation below is floored at the measured value.

### Accumulated drift as a function of elapsed time

Error is accumulated along the actual chain, pair by pair, rather than spread evenly by a clip-wide power law. That matters here: a drone that hovers and then pans accumulates almost nothing during the hover, and a stationary model would call the hover untrustworthy and the pan fine.

Two columns, because which applies depends on whether the per-pair errors are correlated. **The root-sum-square column is the one the trust horizon uses.** The linear column assumes every error points the same direction; these errors come from independently detected feature sets on independent pairs and are close to zero-mean, so the linear figure is a pessimistic bracket, not a prediction. The control clip settles this empirically: on footage scored as having no drone motion, where the true displacement is therefore ~0 and the measured cumulative is 10.6 px over 27 s, the linear column predicts ~1200 px and the RSS column ~42 px. RSS brackets the truth; linear does not.

| elapsed | frame offset | linear (worst case) | root-sum-square |
|---|---|---|---|
| 1s | 30 | 16.8 px | 3.1 px |
| 2s | 60 | 33.6 px | 4.3 px |
| 5s | 150 | 84.1 px | 6.9 px |
| 10s | 300 | 168.5 px | 9.7 px |
| 20s | 599 | 336.0 px | 13.7 px |
| end of clip (25.4s) | 760 | 426.2 px | 15.5 px |

In body lengths (L_ref = 141 px): end-of-clip drift is 3.02 BL worst case, 0.11 BL if the per-pair errors are independent.

Fitted growth: drift(n) ~ 0.003 * n^1.09 px (exponent ~0.5 would be a random walk of independent per-pair errors; ~1.0 would be a systematic per-pair bias accumulating linearly).
  - extrapolated drift after  1s (30 frames): **0.1 px**  = 0.00 body lengths
  - extrapolated drift after  2s (60 frames): **0.3 px**  = 0.00 body lengths
  - extrapolated drift after  5s (150 frames): **0.8 px**  = 0.01 body lengths
  - extrapolated drift after 10s (300 frames): **1.7 px**  = 0.01 body lengths
  - extrapolated drift after 20s (599 frames): **3.6 px**  = 0.03 body lengths

**This is a lower bound on true drift.** Any bias shared by the forward and backward estimates cancels in the round trip and is invisible to this test. The ocean has no landmarks to check against, so no tighter bound is available from the footage itself.

**Trust horizon:** extrapolated drift stays under the 0.25 body-length budget (35 px) for the whole clip.

## Reliability

- frames with stab_reliable=True: **740/761** (97.2%)
- a frame is reliable only if its own pair passed the quality gate, no FAILED pair lies between it and the reference frame, and it is inside the trust horizon.
- no chain breaks: every pair from the reference frame onward was estimated.
- no drift hotspots: every 30-frame round trip closed within the 35px budget.
- unreliable time ranges (shaded in every plot): 6.01-6.01s, 24.46-24.49s, 24.56-24.76s, 24.82-24.92s, 24.99-24.99s, 25.09-25.26s

## Per-track kinematics

Speeds and divergence are computed identically on raw and on stabilized coordinates: centroid = midpoint(nose, tail), consecutive observations only, gaps skipped and never interpolated across, and intervals whose displacement is below one sigma of click noise dropped from the divergence (their direction is undefined). BL/s uses the RAW L_ref for both columns so the comparison isolates the motion change.

Two stabilized columns are given. **Local chain is the headline.** A speed or a divergence is a property of one interval, and an interval spans one annotation step -- ten frames here -- so it only needs a ten-link transform chain. The global column maps both endpoints all the way back to the reference frame and therefore inherits the entire clip's accumulated drift for no benefit: the reference frame cancels out of a difference anyway. Where the two disagree, the local column is the one to believe, and the gap between them is a direct readout of how much the long chain has drifted.

| track | n obs | L_ref px | sigma px | median px/s raw -> **local** (global) | ratio **local** (global) | median BL/s raw -> **local** | p90 BL/s raw -> **local** | max BL/s raw -> **local** | median div raw -> **local** (global) | local chain drift px |
|---|---|---|---|---|---|---|---|---|---|---|
| shark 0 | 73 | 141.0 | 5.27 | 36.9 -> **42.1** (42.1) | **1.141x** (1.139x) | 0.262 -> **0.299** | 0.493 -> **0.580** | 0.696 -> **2.492** | 29.4 -> **42.3** (42.3) deg | med 1.77, max 1.93 |

For scale: the local chain spans 10 pairs per interval against 760 pairs for the global chain, and drift grows with chain length.

- shark 0 (global chain): restricting to intervals that pass the reliability gate drops 4 of 71 intervals; median px/s over what survives = 41.7 (n=67).

## Outputs

- `annotations/Copy of 20210728-shark-swimmer_stabilized.csv`
- `audit/stabilize/Copy of 20210728-shark-swimmer_frame_pairs.csv`
- `figures/Copy of 20210728-shark-swimmer_raw_vs_stabilized.png`
- `figures/Copy of 20210728-shark-swimmer_camera_motion.png`
- `figures/Copy of 20210728-shark-swimmer_drift.png`
- `figures/Copy of 20210728-shark-swimmer_speed_raw_vs_stabilized.png`
- `figures/Copy of 20210728-shark-swimmer_divergence_raw_vs_stabilized.png`
- `audit/stabilize/Copy of 20210728-shark-swimmer_quality.md` (this file)

Source video and the original points CSV were opened read-only and are unmodified.

