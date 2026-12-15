# Does joint calibration help the eight-view extension?

The LF Africa pilot compares PRIMU* (13 maps), pooled residuals (38), separate slots (45) and both opacity conventions with means (63). The four held-out cameras never contribute to reconstruction or the slot cache. Each fitted regressor sees the concatenated pixels from one, two or three of these cameras. Score every remaining camera separately. Average repeated scores per camera before averaging cameras.

| Calibration images | Distinct fits per model and target | Scored views per fit |
|---|---:|---:|
| 1 | 4 | 3 |
| 2 | 6 | 2 |
| 3 | 4 | 1 |

The complete pilot has 112 fits and 224 camera scores. These predictions share cameras. Treat Africa as a single scene. Additional images also change the number of labeled pixels. A fixed-size label budget would be a separate control.

RGB targets are per-pixel mean absolute color errors. Depth targets are absolute errors between the rendered depth and the reference depth, excluding nonpositive or nonfinite reference depths. Both use the same rendered input features, with separate regressors. Check the recreated COLMAP inputs, depth scale and pixel alignment before interpreting the depth scores. No object masks or Gaussian Grouping reconstruction are included.

For context, [PRIMU Table 3](https://arxiv.org/html/2508.02443v2) reports LF full-view depth error Pearson 0.739 for single-view PRIMU* and 0.788 for multi-view PRIMU*. The paper labels this comparison m-view. We evaluate all feasible nonempty proper subsets. This pilot does not reproduce the full scene separation study.

## Reproduction

Use the external setup from [the benchmark instructions](../README.md) with pycolmap 3.12.6 installed. In the fresh working directory, after patching the private upstream copy, run

```bash
mkdir "$WORK/multical"
cp "$B/external/external.py" "$B/external/profile_features.py" "$B/multical/profile_eval.py" "$WORK/multical/"
python "$WORK/multical/external.py" africa "$U"
```

The two outputs, rgb.json and depth.json, each contain a means table keyed by calibration size and a folds table keyed by the exact combination of camera indices. The single-view validator is specific to its original format. For a synthetic check of this multi-view evaluator, run `python benchmark/multical/test_splits.py` from the repository root with NumPy. It replaces the renderer, model and metric computations with small test doubles.
