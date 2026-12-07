# Plan: Align early-stopping config between notebook and fit()

## Context
`fit()` in `going_modular/train_eval/train.py` calls
`early_stopping([val_centroid_margin, val_centroid_j], model, epoch + 1)`.
`MultiMetricEarlyStopping.__call__` zips the passed list with `monitor_keys`
in order. Therefore `monitor_keys` declared in the notebook must be
`['centroid_margin', 'centroid_j']` with mode `'max'` for both, otherwise
metrics are mismatched or ignored (the original bug: `monitor_keys=['cosine_auc']`
while two values were passed).

## Decision
Update the early-stopping construction in all training notebooks to:
```python
early_stopping = MultiMetricEarlyStopping(
    monitor_keys=['centroid_margin', 'centroid_j'],
    mode='max',
    patience=30,
    verbose=1,
    save_dir=CONFIGURATION['experiment_dir'],
    start_from_epoch=0,
)
```

## Tasks
1. Update `albedo_ConvNextV2 copy.ipynb` early_stopping cell.
2. Update `experiments/Single_ALBEDO_ConvNextV2/albedo_ConvNextV2.ipynb` (already done) verify.
3. Update any concat notebooks using `concat_train.fit` with centroid metrics and `monitor_keys=['centroid_margin','centroid_j']`.
4. Document the contract: `monitor_keys` order == values passed in `fit()`.

## Risks
- Mismatched order silently tracks wrong metric.
- `verbose=0` hides stop trigger; keep `verbose=1` for debugging.

## Validation
- Run one epoch; confirm "Saved best model weights for 'centroid_margin'/'centroid_j'" logs appear.
- Confirm early_stop triggers only when both stall for `patience` epochs.
