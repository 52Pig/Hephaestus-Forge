import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gbdt_walk_forward import fit_predict_stream, make_folds


def test_folds_keep_embargo_between_windows():
    folds = make_folds([f"2020{i:02d}" for i in range(1, 31)], 10, 5, 5, 2)
    assert folds[0].train[-1] < folds[0].validation[0]
    assert folds[0].validation[-1] < folds[0].test[0]


def test_gbdt_predicts_without_retaining_models():
    predictions = fit_predict_stream([(np.array([[0.0], [1.0], [2.0]]),
                                       np.array([0.0, 1.0, 2.0]), np.array([[1.5]]))],
                                      max_iter=3)
    assert len(predictions) == 1
    assert predictions[0].shape == (1,)
