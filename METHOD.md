# From training photographs to a pixel uncertainty map

## 1. Cache observations

Render a reconstruction training camera and compare its RGB image to the training photograph. Let $e_p$ be the mean absolute difference across the three channels at pixel $p$. For Gaussian $g$, let $w_p=\\alpha_{g,p}T_{g,p}$ denote its effective opacity times foreground transmittance. For each Gaussian and source view, use the rasterizer's processed pixels $P$ to compute

$$
q = \\frac{\\sum_{p\\in P} w_p}{|P|}, \\qquad
r = \\frac{\\sum_{p\\in P} e_p w_p}{\\sum_{p\\in P} w_p}.
$$

Coverage $q$ describes average contribution. Residual $r$ assigns more importance to pixels the Gaussian influenced strongly. This is a proxy for responsibility. Multiple Gaussians may contribute to a wrong pixel.

The second variant replaces $w_p$ with $T_{g,p}$ in both calculations. We retain the original eligibility and pixel support, including the baseline opacity threshold. The scene and final renderer still use opacity.

## 2. Select observations for a query

For each Gaussian independently, compute the cosine $d_i$ between the source and query camera-to-Gaussian directions. Sort valid observations by decreasing cosine and keep up to eight, breaking ties in source order. The query image itself provides no input to this selection. Let $b_i$ indicate a valid observation.

$$
a_i=b_i\\exp(8(d_i-1)), \\qquad
s_i=r_i\\frac{a_iq_i}{\\sum_j a_jq_j}.
$$

The implementation protects zero denominators and pads missing observations with zero. Each rank carries presence $b_i$, rescaled similarity $b_i(d_i+1)/2$, coverage $q_i$ and weighted residual $s_i$. The same rank can refer to different cameras for different Gaussians. The additional mean coverage averages $q_i$ over valid ranks with equal weights. PRIMU* already averages pixels in some fields, then takes a directional maximum over views for coverage. Our extra mean operates across views.

## 3. Render the fields

We keep the original six directional coverage maps, six directional error maps and field-of-view counter. For each extra scalar field $f_g$ we render $M(p)=\\sum_g \\alpha_{g,p}T_{g,p}f_g$ using the requested camera. Summing the eight rendered error maps should reproduce the map rendered from their per-Gaussian sum. The extractor checks this for both opacity treatments.

| CSV key | Maps | Additional evidence beyond the original 13 |
|---|---:|---|
| sh4 | 13 | None |
| pool | 38 | 24 context fields and one pooled error |
| on | 45 | 24 context fields and eight separate errors |
| on_mean | 46 | on plus mean coverage |
| on_mean_max | 47 | on plus mean and maximum coverage |
| off | 45 | Same ranks as on, using transmittance alone for the new source statistics |
| off_mean | 46 | off plus its mean coverage |
| both | 61 | 16 shared presence and angle fields, 16 coverages and 16 errors |
| both_means | 63 | both plus two mean coverage fields |

Only sh4, on, on_mean and both_means have nine-scene results. Room has all nine configurations. The 61-map model led on Room. We cannot rank it across the full dataset.

## 4. Train and score

The public checkpoints use the original training cameras. The remaining images form a separate evaluation roster. In fold $i$ we use roster entry $i$ for calibration and score every other entry, for $i$ from 0 to 3. Every method sees the same calibration labels and scoring cameras in a fold. The histogram gradient boosting regressor uses squared error, 150 iterations, learning rate 0.3 and seed 42. AUSE and Pearson are evaluation metrics.

For each image, AUSE compares the remaining mean error when removing pixels by predicted uncertainty with removal by true error. The original implementation excludes exact zeros in either array. We also report an all-pixel diagnostic using stable sorting and double precision. The ranking of the four methods by overall AUSE stays the same. Pearson uses all pixels.

We average over scoring cameras, then folds, then scenes. Each scene has equal weight. Percentage reductions use the ratio of these overall means. Scores are exported to nine decimal places. The original full-precision means are retained in the protocol. Folds overlap and nearby cameras are correlated. The observations do not constitute independent replications.

## Limits

Room and Garden informed development. More channels can change model capacity and runtime. A dimension-matched control would help distinguish the effects of representation and feature count. The current benchmark covers full-image RGB rendering error. It establishes no corresponding gain for ground-truth depth, isolated objects, reconstruction quality or inference speed. The included checks verify score aggregation and metadata. Recomputing pixel rankings requires rerunning extraction and prediction.
