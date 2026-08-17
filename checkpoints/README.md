# Model Checkpoint

The final model checkpoint is not directly tracked by Git because of file-size considerations.

Place the final checkpoint at:

checkpoints/best_model.pt

## Final Model Configuration

- Model: MobileNetEnhanced
- Input size: 384 x 384
- Batch size: 32
- Dropout: 0.5
- Ordinal lambda: 0.35
- Ordinal power: 2.0
- Crop scale: (0.90, 1.0)
- Crop ratio: (0.97, 1.03)

## Final Test Performance

- Accuracy: 0.7583
- Macro F1: 0.7335
- QWK: 0.8376
