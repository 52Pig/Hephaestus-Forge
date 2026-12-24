from walk_forward_mlp import split_train_validation_dates


def test_walk_forward_split_applies_embargo_to_both_boundaries():
    dates = [f"2017{i:04d}" for i in range(1, 16)]
    dates += [f"2018{i:04d}" for i in range(1, 16)]
    fitting, validation = split_train_validation_dates(dates, test_year=2019, embargo_days=3)
    assert fitting == dates[:12]
    assert validation == dates[15:27]
