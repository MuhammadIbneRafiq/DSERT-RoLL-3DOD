# Running notebooks on Kaggle

The data and results live on Kaggle, not on this PC. To run a notebook (the main one is `frame-pictures-from-kaggle-with-output.ipynb`), use the Kaggle CLI through the runner:

```
python kaggle/kaggle_run.py frame-pictures-from-kaggle-with-output.ipynb            # CPU, waits, downloads output
python kaggle/kaggle_run.py frame-pictures-from-kaggle-with-output.ipynb --gpu      # GPU T4 x2 (weekly quota)
python kaggle/kaggle_run.py frame-pictures-from-kaggle-with-output.ipynb --pull-only
```

- Start it with Bash `run_in_background: true`: runs take up to ~30 min, and you are notified when it ends. Don't poll it yourself.
- Each notebook gets its own private kernel `muhammadibnerafiq/claude-<name>`. It never overwrites the user's own Kaggle notebooks.
- Datasets attached by default (they mount under `/kaggle/input/datasets/muhammadibnerafiq/<slug>/`):
  - `vnx-compensated-all-results`: the current runs (compensated Doppler, label sync fix) with `result.pkl` (RESULTS_DIR)
  - `vnx-desert-roll-main-results`: the old runs, only for the old-vs-new table (OLD_RESULTS_DIR)
  - `all-dsert-roll`: DSERT-RoLL processed data (DATA_DIR)
  - Add more with `--dataset owner/slug`.
- Output lands in `kaggle/runs/<name>/output/`, which git ignores. It holds the run log, the executed notebook and everything written to `/kaggle/working`. Read the log or the executed notebook to see errors. Use `--pattern` to download only some files.
- The notebook runs exactly as it is on disk. Keep the real `/kaggle/input/datasets/...` paths in the paths cell, never placeholders.
- Auth: run `kaggle auth login` once, or put a token in `~/.kaggle/access_token`. Never handle the token yourself.
