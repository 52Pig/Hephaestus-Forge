def test_score_module_imports():
    from score_gbdt_feed import score_year
    assert callable(score_year)
