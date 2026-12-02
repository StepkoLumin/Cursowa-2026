"""Мінімальні тести. Розширюйте їх по мірі реалізації модулів."""
import numpy as np
from vtest.verify import final_verdict, Verdict
from vtest.llm_client import Claim


def _claim():
    return Claim(element="button#buy", cells=None, defect_type="missing", description="")


def test_final_verdict_true_if_any_confirmed():
    vs = [Verdict(_claim(), 1.0, 4.0, False), Verdict(_claim(), 9.0, 4.0, True)]
    assert final_verdict(vs) is True


def test_final_verdict_false_if_none_confirmed():
    assert final_verdict([Verdict(_claim(), 1.0, 4.0, False)]) is False


# TODO: test_capture_is_reproducible  (два знімки однієї сторінки майже ідентичні)
# TODO: test_features_shape           (image_features повертає (48, n_features))
# TODO: test_knn_normal_below_tau     (еталон не перевищує поріг у leave-one-out)
# TODO: test_cells_for_bbox           (відомий bbox -> очікувані комірки)
