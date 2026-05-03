from covar.smoke import _direction_calibration


def test_direction_calibration_negates_scores_below_random_auroc():
    records = [
        {"label": 1, "aggregated_scores": {"hrs": 0.1}},
        {"label": 1, "aggregated_scores": {"hrs": 0.2}},
        {"label": 0, "aggregated_scores": {"hrs": 0.8}},
        {"label": 0, "aggregated_scores": {"hrs": 0.9}},
    ]
    calibration = _direction_calibration(records)
    assert calibration["hrs"]["sign"] == "negate"
    assert calibration["hrs"]["raw_auroc"] < 0.5
    assert calibration["hrs"]["calibrated_auroc"] > 0.5
    assert records[0]["calibrated_scores"]["hrs"] == -0.1


def test_direction_calibration_keeps_scores_above_random_auroc():
    records = [
        {"label": 0, "aggregated_scores": {"entropy": 0.1}},
        {"label": 0, "aggregated_scores": {"entropy": 0.2}},
        {"label": 1, "aggregated_scores": {"entropy": 0.8}},
        {"label": 1, "aggregated_scores": {"entropy": 0.9}},
    ]
    calibration = _direction_calibration(records)
    assert calibration["entropy"]["sign"] == "keep"
    assert records[0]["calibrated_scores"]["entropy"] == 0.1
