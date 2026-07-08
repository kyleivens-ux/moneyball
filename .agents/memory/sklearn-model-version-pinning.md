---
name: scikit-learn model version pinning
description: Loading a joblib/pickle sklearn model trained on an older sklearn version needs an exact version pin.
---

When an app loads a pre-trained scikit-learn model/scaler via joblib/pickle
(rather than training it fresh), check the `InconsistentVersionWarning` on
load for the version it was pickled with, and pin `scikit-learn==<that
version>` in requirements — don't just install "scikit-learn" unpinned.

**Why:** A newer scikit-learn can fail outright when unpickling (e.g.
`AttributeError: 'LinearRegression' object has no attribute 'tol'` when
`repr()`/`get_params()` is called on an estimator pickled with an older
version), not just produce a warning. This showed up loading a bundle
pickled with scikit-learn 1.6.1 under a freshly-installed 1.9.0.

**How to apply:** For any project that ships pre-trained sklearn artifacts
(`.joblib`/`.pkl`), pin the exact training-time scikit-learn version in
requirements.txt/pyproject rather than leaving it unpinned.
