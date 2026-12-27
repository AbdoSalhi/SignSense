# Trained models

No trained models were downloaded or trained in this environment: package and dataset downloads failed DNS resolution. Inference intentionally stops with an actionable error until both files exist.

- `classifier.pt`: best validation checkpoint from `python -m signsense.train classifier`.
- `classifier_last.pt`: resumable last checkpoint.
- `detector.pt`: best validation checkpoint from `python -m signsense.train detector`.

Model files are excluded from Git. Only use trusted local checkpoints. Ultralytics `.pt` loading may use pickle internally. Classifier loading uses `weights_only=True`. Store the generated training metadata alongside any distributed weights and inspect dataset/weight conditions separately.
