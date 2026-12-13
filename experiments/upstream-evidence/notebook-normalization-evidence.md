# Upstream Evidence: Missing Normalization in `terramind_v1_small_multitemporal_crop.ipynb` (Cell `e303087bc658b83f`)

- **Upstream Repository:** `https://github.com/IBM/terramind`
- **Verified Commit:** `53d61da09213c2c3629931b6322f94cce617886a`
- **File & Stable Cell ID:** `notebooks/terramind_v1_small_multitemporal_crop.ipynb`, cell `e303087bc658b83f` (Cell 21)

## Root Cause
`MultiTemporalCropClassificationDataModule` defines `self.aug = Normalize(self.means, self.stds)` (`terratorch/datamodules/multi_temporal_crop_classification.py:86`). During `trainer.fit()` and `trainer.test()`, PyTorch Lightning applies `self.aug` inside `on_after_batch_transfer`. In standalone notebook cell `e303087bc658b83f`, `batch = next(iter(test_loader))` is passed directly to `model(images)` without applying `datamodule.aug`, feeding raw unstandardized reflectance values to a model trained on z-scored inputs.

Meanwhile, `MultiTemporalCropClassificationDataset.plot(sample)` (`terratorch/datasets/multi_temporal_crop_classification.py:222-248`) expects raw unnormalized reflectance for `to_rgb(..., gamma=0.9)`. Therefore, the fix must preserve a CPU copy of raw `batch["image"]` for plotting while passing `datamodule.aug(batch)` to `model(...)`.

## Controlled Measurement (Same `best-loss.ckpt`, 250 Eval Chips)

| Inference Path | Macro mIoU | Overall Pixel Accuracy | Classes with `0.0000` IoU |
| --- | --- | --- | --- |
| **Original notebook cell `e303087bc658b83f` (missing `datamodule.aug`)** | `0.0295` | `14.42%` | `9 / 13` |
| **Fixed (`datamodule.aug(batch)` applied; matches `trainer.test`)** | **`0.2011`** | **`41.32%`** | **`0 / 13`** |
