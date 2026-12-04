# Reproducibility metadata

From the repository root **in the original WSL training/evaluation virtual environment**, run:

```bash
python scripts/capture_environment.py
```

This produces `environment.json` with Python and package versions and project/simulator Git commits. Review before committing. Keep private tokens, personal directories, local `.env` files and potentially sensitive `pip freeze` output out of the public repository.

The exact simulator checkout matters because updated versions of `gym-pybullet-drones` may change the physics API or numerical behavior. Install the original checkout at the recorded commit where possible.
