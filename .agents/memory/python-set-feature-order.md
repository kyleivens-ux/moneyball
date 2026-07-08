---
name: Python set iteration order for ML feature columns
description: Why using a Python set to hold ordered feature/column names breaks ML pipelines, and the fix.
---

When building an inference pipeline that zips UI/input values against a
model's expected feature order (e.g. `zip(FEATURE_COLUMNS, values)`), never
derive any subset of those columns (like boolean flags) using a `set`.

**Why:** Python's `set` iteration order depends on hashing and is not
guaranteed to be stable across separate process runs (hash randomization).
Code that builds UI controls by iterating a set, then later zips those values
back against a fixed-order list like `feature_columns.json`, can silently
swap which value maps to which feature — producing wrong predictions with no
error or warning.

**How to apply:** Any time you need "all columns of type X" as a subset of an
ordered feature list, filter with a list comprehension over the ordered list
(`[c for c in FEATURE_COLUMNS if c in {...}]`) instead of building a `set`.
Keep exactly one canonical ordered list and derive all UI construction,
example-prefill, and prediction-input logic from it.
