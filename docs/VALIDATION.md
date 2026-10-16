# Implementation validation

Validated on 17 October 2026 using Windows and two Python environments:

- Python 3.12: NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.6.1, rasterio 1.4.4; 25 tests passed. Nine third-party Affine deprecation warnings occurred in GeoTIFF fixture construction.
- Python 3.14: NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, rasterio 1.5.2; 25 tests passed.
- The end-to-end synthetic CLI demo completed and saved all four models' probability maps and metrics.

Tests cover closed-form hitting probabilities, deterministic limits, absent sources, chronological history, missing days, midnight fire detections, wind direction, full-frame distances across tile boundaries, zero growth, shared scoring masks, whole-fire bootstrap, train/evaluation separation, original-schema GeoTIFF roundtrip, model persistence and final-test freezing/repeat prevention.

The GeoTIFF fixture is generated test data conforming to the documented schema. The actual 48.4 GB dataset has not been downloaded, inspected on disk, trained on or scored. This is implementation validation, not empirical wildfire validation. Full-dataset schema and product-timing audits remain part of the real-data experiment.
