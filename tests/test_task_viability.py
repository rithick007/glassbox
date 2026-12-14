import json

from glassbox.tasks.base import TaskViability


def test_viability_serializes_unavailable_position_diagnostics_as_null():
    screen = TaskViability(
        task="example", model="gpt2-small", n_pairs=4,
        accuracy=0.75, mean_logit_diff=2.0, mean_corrupt_logit_diff=0.0,
        top1_rate=0.5, n_answer_first=4, accuracy_answer_first=0.75,
    )

    result = json.loads(json.dumps(screen.as_dict(), allow_nan=False))

    assert result["accuracy_answer_first"] == 0.75
    assert result["accuracy_answer_second"] is None
    assert result["answer_position_gap"] is None
    assert result["position_confounded"] is False
