# CharacterCNN (Phase 3)

- `best_model.pt` - PyTorch state_dict (load with `model.CharacterCNN`, see `predict.py`).
- `model_metadata.json`, `class_mapping.json`, `training_history.json`, `evaluation_report.json`.
- Input: float32 [N,1,28,28], white ink on black, 0..1, upright (EMNIST orientation already corrected).

## Limitations
- Trained and tested on EMNIST (pen-on-paper handwriting). Test accuracy is **not** air-writing accuracy; that is measured in Phase 4.
- EMNIST ByClass has many visually identical upper/lowercase pairs (c/C, o/O, s/S, u/U, v/V, w/W, x/X, z/Z, m/M) and 0/O, 1/l/I. Without context these are inherently ambiguous; the model favours the more frequent class, so several lowercase classes score near 0% individually.
- Strong class imbalance (digits ~50% of samples) - macro scores are much lower than overall accuracy.
- Trained on CPU; each epoch used a random 1/3 of the training split. Training hit the 24-epoch cap while validation loss was still improving slightly (early stopping did not trigger).
