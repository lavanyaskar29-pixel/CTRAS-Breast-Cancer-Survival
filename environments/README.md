# Recorded environments

Original mechanism checks and Tasks A–D: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, XGBoost 3.1.3, as recorded in their `environment.json` files. The root requirements file uses these versions. Other dependency versions are not confirmed and are unpinned.

The delayed RSF comparator recorded a different Colab environment in `rsf_locked_addendum.json` (Python 3.12.13). Its package versions are listed separately, exactly as archived; resolver compatibility has not been tested. Other Colab notebooks may install their own dependencies. Do not overwrite recorded versions or combine environments without documenting changes. Full runtime and reproduction were not tested during packaging.
