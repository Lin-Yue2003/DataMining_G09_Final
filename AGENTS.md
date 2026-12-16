---
description: Workspace execution guidelines for model training and experiments
---

# Execution Guidelines

- **Do NOT run long-running model training jobs directly** (especially GPU fine-tuning, multi-fold neural training, or long feature extraction loops).
- Instead, implement the code, verify syntax and fast unit tests only, and **provide a ready-to-run bash script** so the user can execute training themselves and report back when finished for result evaluation.
