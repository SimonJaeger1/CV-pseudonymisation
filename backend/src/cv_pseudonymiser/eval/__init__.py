"""Synthetic evaluation dataset for thesis chapter 3.4.

Public surface kept minimal: importing this package must not pull in
``reportlab`` (a dev-extras dependency). The renderer in :mod:`render`
imports ``reportlab`` lazily inside its functions so the eval harness can
``from cv_pseudonymiser.eval.ground_truth import load_ground_truth`` without
the dev extras installed.
"""
