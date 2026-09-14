# Stabilization quality report - Copy of 20210909_SharkSUP.mp4

Reference frame: **0**. Frames processed: **631** (0-630). fps from file: **29.970030** (annotation-derived: 29.970030). Resolution 3840x2160, features detected at 960px wide (s=0.2500).

No altitude telemetry exists for this footage; nothing here converts pixels to metres. Scale-free quantities are normalised by each track's L_ref, the 95th percentile nose-tail chord.


## The falsifiable prediction

- speeds NOT up: median px/s 67.2 -> 66.2, stabilized/raw = **0.986x** (AGAINST the prediction)  [local chain]
- divergence DOWN: median 27.6 -> 24.9 deg, change = **-2.6 deg** (as predicted)  [local chain]
- **One prediction holds and one does not.** Treat this clip as inconclusive on its own.


## Feature supply - is there anything to match on?

These numbers are deliberately reported apart from the motion estimates. Few keypoints means the water had no texture; a bad fit with plenty of keypoints means the method failed. They are different failures and they need different responses.

| quantity | median | p10 | min | max |
|---|---|---|---|---|
| keypoints per frame pair (min of the two frames) | 240 | 169 | 50 | 676 |
| matches after ratio test | 146 | 104 | 29 | 377 |
| RANSAC inliers | 85 | 38 | 4 | 217 |
| inlier ratio | 0.582 | 0.277 | 0.089 | 0.761 |
| median inlier reproj error (full-res px) | 0.04 | 0.01 | 0.00 | 2.15 |

Detector used: ORB on 630 pairs.
Masking: 146 exact + 1627 carried-forward circles of radius 150px (carried circles grow up to 1.5x with age), plus a 192px margin at every frame edge.


## Frame-pair outcomes

- frame pairs attempted: **630**
- estimated: **626** (99.4%)
- FAILED: **4** (0.6%)
- estimated but below the quality gate (<20 inliers or inlier ratio <0.25): **59** (9.4%)
- failure reasons: no_inliers x4
- failed at frames: 590-591, 600-601

### Model chosen

| model | DOF | pairs | share |
|---|---|---|---|
| translation | 2 | 609 | 96.7% |
| similarity | 4 | 17 | 2.7% |
| affine | 6 | 0 | 0.0% |
| homography | 8 | 0 | 0.0% |
| FAILED | - | 4 | 0.6% |

Escalation rule in force: median inlier reprojection error must exceed 2.0 full-res px AND the inlier count must reach 4x the next model's DOF, and the richer model must actually fit better. RANSAC threshold 3.0 full-res px.


## Camera motion

- per-pair translation of the frame centre: median **0.04 px**, p90 13.79, max 61.71 px/frame (= 1.3 px/s at the median)
- per-pair rotation: median +0.0000 deg, |max| 1.9881 deg
- per-pair scale: median 1.000000, range 0.988394 - 1.000163
- cumulative displacement of the last frame's centre relative to the reference frame: **714.6 px** (+714.4, -17.1), net rotation -13.899 deg, net scale 1.0539

## Drift

Forward-backward consistency: the chain is composed forward across a window using the forward fits, then back across the same frames using the **independently estimated** backward fits, and a 5x5 grid of test points is measured for how far it fails to return. Using the inverse of the forward fit would make this test pass by construction, so it is not used. Windows containing a failed pair are skipped.

| window (frames) | elapsed (s) | windows tested | median residual (px) | p90 | max |
|---|---|---|---|---|---|
| 1 | 0.03 | 61 | 0.00 | 0.00 | 0.05 |
| 2 | 0.07 | 61 | 0.00 | 0.00 | 45.68 |
| 5 | 0.17 | 61 | 0.00 | 0.01 | 45.69 |
| 10 | 0.33 | 60 | 0.00 | 0.06 | 80.74 |
| 15 | 0.50 | 59 | 0.00 | 0.13 | 127.92 |
| 30 | 1.00 | 56 | 0.00 | 5.29 | 128.54 |
| 60 | 2.00 | 53 | 0.00 | 15.18 | 133.59 |

### Per-pair error, measured rather than assumed

A short planted-motion test on this clip's own water puts the per-pair estimation error at median **0.91 px**, p90 2.91 px, max 3.31 px (36 trials). The forward-backward round trip closes far tighter than that, which is the tell that it is a lower bound rather than the truth. The accumulation below is floored at the measured value.

### Accumulated drift as a function of elapsed time

Error is accumulated along the actual chain, pair by pair, rather than spread evenly by a clip-wide power law. That matters here: a drone that hovers and then pans accumulates almost nothing during the hover, and a stationary model would call the hover untrustworthy and the pan fine.

Two columns, because which applies depends on whether the per-pair errors are correlated. **The root-sum-square column is the one the trust horizon uses.** The linear column assumes every error points the same direction; these errors come from independently detected feature sets on independent pairs and are close to zero-mean, so the linear figure is a pessimistic bracket, not a prediction. The control clip settles this empirically: on footage scored as having no drone motion, where the true displacement is therefore ~0 and the measured cumulative is 10.6 px over 27 s, the linear column predicts ~1200 px and the RSS column ~42 px. RSS brackets the truth; linear does not.

| elapsed | frame offset | linear (worst case) | root-sum-square |
|---|---|---|---|
| 1s | 30 | 27.4 px | 5.0 px |
| 2s | 60 | 228.2 px | 105.4 px |
| 5s | 150 | 310.5 px | 105.8 px |
| 10s | 300 | 447.7 px | 106.4 px |
| 20s | 599 | 845.4 px | 129.1 px |
| end of clip (21.0s) | 630 | 873.7 px | 129.2 px |

In body lengths (L_ref = 267 px): end-of-clip drift is 3.27 BL worst case, 0.48 BL if the per-pair errors are independent.

Fitted growth: drift(n) ~ 0.000 * n^3.08 px (exponent ~0.5 would be a random walk of independent per-pair errors; ~1.0 would be a systematic per-pair bias accumulating linearly).
  - extrapolated drift after  1s (30 frames): **2.2 px**  = 0.01 body lengths
  - extrapolated drift after  2s (60 frames): **19.0 px**  = 0.07 body lengths
  - extrapolated drift after  5s (150 frames): **320.2 px**  = 1.20 body lengths
  - extrapolated drift after 10s (300 frames): **2714.6 px**  = 10.15 body lengths
  - extrapolated drift after 20s (599 frames): **22894.8 px**  = 85.64 body lengths

**This is a lower bound on true drift.** Any bias shared by the forward and backward estimates cancels in the round trip and is invisible to this test. The ocean has no landmarks to check against, so no tighter bound is available from the footage itself.

For contrast, the stationary power law alone would put the horizon at 90 frames (3.00s). The chain-accumulated figure above is the one used, because it respects where the motion actually is.

**Trust horizon:** with a budget of 0.25 body lengths (67 px), the chain is trustworthy for **35 frames = 1.17 s** either side of the reference frame. Beyond frame 35 (t=1.17s) the stabilized coordinates should not be trusted, and stab_reliable is False there.

## Reliability

- frames with stab_reliable=True: **10/631** (1.6%)
- a frame is reliable only if its own pair passed the quality gate, no FAILED pair lies between it and the reference frame, and it is inside the trust horizon.
- chain breaks (identity substituted, loudly): frames 590-591, 600-601. Every frame past a break stays unreliable for the rest of the clip.
- **drift hotspots** - frame ranges where the 30-frame round trip fails to close by more than the 67px budget: 10-60 (0.33-2.00s). These are marked unreliable regardless of how many inliers the individual pairs had: the pairs fit well, they just do not compose consistently.
- unreliable time ranges (shaded in every plot): 0.33-21.02s

## Per-track kinematics

Speeds and divergence are computed identically on raw and on stabilized coordinates: centroid = midpoint(nose, tail), consecutive observations only, gaps skipped and never interpolated across, and intervals whose displacement is below one sigma of click noise dropped from the divergence (their direction is undefined). BL/s uses the RAW L_ref for both columns so the comparison isolates the motion change.

Two stabilized columns are given. **Local chain is the headline.** A speed or a divergence is a property of one interval, and an interval spans one annotation step -- ten frames here -- so it only needs a ten-link transform chain. The global column maps both endpoints all the way back to the reference frame and therefore inherits the entire clip's accumulated drift for no benefit: the reference frame cancels out of a difference anyway. Where the two disagree, the local column is the one to believe, and the gap between them is a direct readout of how much the long chain has drifted.

| track | n obs | L_ref px | sigma px | median px/s raw -> **local** (global) | ratio **local** (global) | median BL/s raw -> **local** | p90 BL/s raw -> **local** | max BL/s raw -> **local** | median div raw -> **local** (global) | local chain drift px |
|---|---|---|---|---|---|---|---|---|---|---|
| shark 0 | 64 | 267.4 | 3.82 | 67.2 -> **66.2** (68.3) | **0.986x** (1.017x) | 0.251 -> **0.248** | 1.490 -> **0.907** | 4.006 -> **7.448** | 27.6 -> **24.9** (26.6) deg | med 2.89, max 95.32 |

For scale: the local chain spans 10 pairs per interval against 630 pairs for the global chain, and drift grows with chain length.

3 interval(s) could not be measured on the local chain at all, because a frame pair inside the interval itself failed. Those are dropped, not filled in.

- **shark 0: speed sanity check.** Intervals above 5.0 BL/s, which no shark cruises at: 0 raw, **2 local chain**, 5 global chain, out of 63. Stabilized intervals above that bound are more likely invented by the transform than swum by the animal - check whether they fall inside a drift hotspot or a chain break before using them.

- shark 0 (global chain): restricting to intervals that pass the reliability gate drops 63 of 63 intervals; median px/s over what survives = n/a (n=0).

- shark 0 (local chain): restricting to intervals that pass the reliability gate drops 1 of 60 intervals; median px/s over what survives = 66.1 (n=59).

## Outputs

- `annotations/Copy of 20210909_SharkSUP_stabilized.csv`
- `audit/stabilize/Copy of 20210909_SharkSUP_frame_pairs.csv`
- `figures/Copy of 20210909_SharkSUP_raw_vs_stabilized.png`
- `figures/Copy of 20210909_SharkSUP_camera_motion.png`
- `figures/Copy of 20210909_SharkSUP_drift.png`
- `figures/Copy of 20210909_SharkSUP_speed_raw_vs_stabilized.png`
- `figures/Copy of 20210909_SharkSUP_divergence_raw_vs_stabilized.png`
- `audit/stabilize/Copy of 20210909_SharkSUP_quality.md` (this file)

Source video and the original points CSV were opened read-only and are unmodified.

