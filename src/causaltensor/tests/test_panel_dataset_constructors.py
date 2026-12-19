import numpy as np
import numpy.testing as npt
import pandas as pd

from causaltensor.datasets.panel_dataset import PanelDataset


def test_from_arrays_preserves_order_and_casts_to_float():
    O = np.array([[1, 2, 3], [4, 5, 6]], dtype=int)
    unit_idx = np.array(["store_b", "store_a"])
    time_idx = np.array(["t1", "t0", "t2"])
    Z_df = pd.DataFrame(
        [[0, 1, 0], [1, 0, 1]],
        index=unit_idx,
        columns=time_idx,
    )
    X_df = pd.DataFrame(
        [[10, 100], [20, 200]],
        index=unit_idx,
        columns=["size", "sales"],
    )

    dataset = PanelDataset.from_arrays(
        O,
        Z=Z_df,
        X=X_df,
        unit_index=unit_idx,
        time_index=time_idx,
    )

    assert dataset.O.dtype == float
    npt.assert_array_equal(dataset.unit_index, unit_idx)
    npt.assert_array_equal(dataset.time_index, time_idx)
    npt.assert_allclose(dataset.Z, Z_df.to_numpy(dtype=float))
    npt.assert_allclose(dataset.X, X_df.to_numpy(dtype=float))


def test_from_dataframes_sorts_and_aligns_all_inputs():
    O_df = pd.DataFrame(
        [[30, 20], [10, 40]],
        index=pd.Index(["unit_b", "unit_a"], name="entity"),
        columns=pd.Index([2021, 2019], name="year"),
    )
    Z_df = pd.DataFrame(
        [[0, 1], [1, 0]],
        index=pd.Index(["unit_a", "unit_b"], name="entity"),
        columns=pd.Index([2019, 2021], name="year"),
    )
    X_df = pd.DataFrame(
        {"size": [5, 10], "sales": [100, 50]},
        index=pd.Index(["unit_b", "unit_a"], name="entity"),
    )

    dataset = PanelDataset.from_dataframes(O_df=O_df, Z_df=Z_df, X_entity_df=X_df)

    assert dataset.unit_name == "entity"
    assert dataset.time_name == "year"
    expected_units = np.array(["unit_a", "unit_b"])
    expected_times = np.array([2019, 2021])
    npt.assert_array_equal(dataset.unit_index, expected_units)
    npt.assert_array_equal(dataset.time_index, expected_times)
    npt.assert_allclose(dataset.O, O_df.sort_index().sort_index(axis=1).to_numpy(dtype=float))
    npt.assert_allclose(
        dataset.Z,
        Z_df.reindex(index=expected_units, columns=expected_times).to_numpy(dtype=float),
    )
    npt.assert_allclose(
        dataset.X,
        X_df.reindex(index=expected_units).to_numpy(dtype=float),
    )


def test_from_long_builds_panel_and_covariate_means():
    long_df = pd.DataFrame(
        {
            "region": ["b", "b", "a", "a"],
            "year": ["2019", "2018", "2019", "2018"],
            "outcome": [3.0, 2.0, 6.0, 4.0],
            "treat": [1, 0, 0, 1],
            "c1": [10.0, 12.0, 20.0, 22.0],
            "c2": [1.0, 2.0, 3.0, 5.0],
        }
    )

    dataset = PanelDataset.from_long(
        long_df,
        unit_col="region",
        time_col="year",
        outcome_col="outcome",
        treat_col="treat",
        covar_cols=["c1", "c2"],
    )

    assert dataset.unit_name == "region"
    assert dataset.time_name == "year"
    npt.assert_array_equal(dataset.unit_index, np.array(["a", "b"]))
    npt.assert_array_equal(dataset.time_index, np.array([2018, 2019]))
    npt.assert_allclose(dataset.O, np.array([[4.0, 6.0], [2.0, 3.0]]))
    npt.assert_allclose(dataset.Z, np.array([[1.0, 0.0], [0.0, 1.0]]))
    npt.assert_allclose(dataset.X, np.array([[21.0, 4.0], [11.0, 1.5]]))


def test_from_long_numeric_time_labels():
    data = pd.DataFrame({"unit": ["b", "b", "a", "a"], "time": ["2019", "2018", "2019", "2018"],
                         "outcome": [3., 2., 6., 4.]})
    for labels in ([" 2,019", "2018 ", "2,019", " 2018"],
                   ["2019.0", "2018.0", "2019.0", "2018.0"]):
        panel = PanelDataset.from_long(data.assign(time=labels), unit_col="unit",
                                       time_col="time", outcome_col="outcome")
        npt.assert_array_equal(panel.time_index, [2018, 2019])
        npt.assert_allclose(panel.O, [[4., 6.], [2., 3.]])


def test_panel_operations():
    from causaltensor.datasets.panel_dataset import PanelAlignOptions, ImputeOptions, ScaleOptions
    O = np.array([[1., np.nan, 3.], [4., 5., 6.], [np.nan, np.nan, np.nan]])
    Z = np.zeros_like(O)
    X = np.array([[10.], [20.], [30.]])
    panel = PanelDataset.from_arrays(O, Z=Z, X=X, unit_index=["b", "a", "c"], time_index=[1, 2, 3])
    aligned = panel.align(units=["a", "b", "missing"], times=[3, 1],
                          options=PanelAlignOptions(sort_times=False, drop_unknown_units=True))
    np.testing.assert_allclose(aligned.O, [[6, 4], [3, 1]])
    np.testing.assert_allclose(aligned.X, [[20], [10]])
    with np.testing.assert_raises(KeyError):
        panel.align(units=["missing"], options=PanelAlignOptions(strict=True))
    balanced = panel.balance()
    assert balanced.O.shape == (2, 3)
    for strategy in ("ffill", "bfill", "median"):
        filled = balanced.impute(ImputeOptions(strategy=strategy))
        assert np.isfinite(filled.O).all()
        assert filled.fitted_["impute"].strategy == strategy
    for strategy in ("standard", "minmax", "robust", "log1p"):
        scaled = balanced.impute(ImputeOptions(strategy="median")).scale(
            ScaleOptions(strategy=strategy, clip_minmax=(-2, 2))
        )
        assert np.isfinite(scaled.O).all()
        assert np.all((scaled.O >= -2) & (scaled.O <= 2))
    uncentered = balanced.impute(ImputeOptions(strategy="median")).scale(
        ScaleOptions(strategy="standard", with_mean=False)
    )
    np.testing.assert_allclose(uncentered.O.mean(axis=0),
                               balanced.impute(ImputeOptions(strategy="median")).O.mean(axis=0)
                               / balanced.impute(ImputeOptions(strategy="median")).O.std(axis=0))
    O2, Z2, X2 = balanced.to_matrices(copy=True, dtype=np.float32)
    assert O2.dtype == Z2.dtype == X2.dtype == np.float32
    O2[0, 0] = -99
    assert balanced.O[0, 0] != -99
    od, zd, xd = balanced.to_dataframes(x_colnames=["size"])
    assert list(xd.columns) == ["size"] and od.shape == zd.shape == balanced.O.shape
    with np.testing.assert_raises(ValueError):
        balanced.to_dataframes(x_colnames=["a", "b"])
    assert balanced.validate().report["status"] == "not_implemented_yet"


def test_builtin_datasets():
    from causaltensor.datasets import available_datasets
    for name in (n for n in available_datasets() if n.startswith("pwt") or n in ("smoking", "basque")):
        panel = PanelDataset.from_builtin(name)
        assert panel.O.ndim == 2 and min(panel.O.shape) > 0, name
        if panel.Z is not None:
            assert panel.Z.shape == panel.O.shape, name
            assert set(np.unique(panel.Z)) <= {0, 1}, name
        if panel.X is not None:
            assert panel.X.shape[0] == panel.O.shape[0], name


def test_panel_shape_and_index_validation():
    O = np.ones((3, 4))
    for kwargs in (
        {"O": np.ones(4)},
        {"O": O, "Z": np.ones((3, 2))},
        {"O": O, "X": np.ones((2, 1))},
        {"O": O, "unit_index": ["a", "b"]},
        {"O": O, "unit_index": ["a", "a", "b"]},
        {"O": O, "time_index": [1, 1, 2, 3]},
    ):
        with np.testing.assert_raises(ValueError):
            PanelDataset(**kwargs)


def test_panel_alignment_and_optional_fields():
    from causaltensor.datasets.panel_dataset import PanelAlignOptions, ImputeOptions, ScaleOptions
    panel = PanelDataset.from_arrays([[1., np.nan], [3., 4.]], unit_index=["b", "a"], time_index=[2, 1])
    aligned = panel.align(units=["a", "b"], times=[1, 2])
    np.testing.assert_allclose(aligned.O, [[4, 3], [np.nan, 1]], equal_nan=True)
    assert aligned.Z is None and aligned.X is None
    for strategy in ("ffill", "bfill"):
        filled = panel.impute(ImputeOptions(strategy=strategy, axis="unit"))
        expected = [[1., np.nan], [3., 4.]] if strategy == "ffill" else [[1., 4.], [3., 4.]]
        np.testing.assert_allclose(filled.O, expected, equal_nan=True)
    assert panel.impute().O is not panel.O
    assert panel.scale().O is not panel.O
    od, zd, xd = aligned.to_dataframes()
    assert od.shape == (2, 2) and zd is None and xd is None
    with np.testing.assert_raises(NotImplementedError):
        panel.scale(ScaleOptions(strategy="invalid"))
    with np.testing.assert_raises(NotImplementedError):
        panel.impute(ImputeOptions(strategy="invalid"))


def test_panel_input_errors_and_labels():
    import pytest
    O = np.arange(6.).reshape(2, 3)
    with np.testing.assert_raises(ValueError):
        PanelDataset.from_arrays(np.ones((2, 3, 1)))
    with np.testing.assert_raises(ValueError):
        PanelDataset.from_arrays(O, Z=np.ones((2, 3, 1)))
    with np.testing.assert_raises(ValueError):
        PanelDataset.from_arrays(O, unit_index=["a"])
    with pytest.raises(ValueError, match="X must be 2D"):
        PanelDataset.from_arrays(O, X=np.ones(2))
    frame = pd.DataFrame(O, index=["a", "b"], columns=[1, 2, 3])
    with pytest.raises(ValueError, match="index mismatch"):
        PanelDataset.from_arrays(frame, Z=frame.iloc[::-1])
    with pytest.raises(ValueError, match="duplicated entity"):
        PanelDataset.from_dataframes(frame.set_axis(["a", "a"], axis=0))
    with pytest.raises(ValueError, match="duplicated time"):
        PanelDataset.from_dataframes(frame.set_axis([1, 1, 2], axis=1))
    dates = frame.set_axis(pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"]), axis=1)
    dated = PanelDataset.from_dataframes(dates)
    npt.assert_array_equal(dated.time_index, dates.columns.to_numpy())
    labels = pd.DataFrame({"unit": ["a", "a", "b", "b"], "time": ["post", "pre", "post", "pre"], "outcome": [1., 2., 3., 4.]})
    categorical = PanelDataset.from_long(labels, unit_col="unit", time_col="time", outcome_col="outcome")
    assert categorical.O.shape == (2, 2)
    panel = PanelDataset.from_arrays(O, X=np.ones((2, 2)))
    assert list(panel.to_dataframes()[2].columns) == ["x0", "x1"]


def test_external_dataset_path(tmp_path):
    import pytest
    from causaltensor.datasets import load_dataset
    with pytest.raises(FileNotFoundError, match="datasets_path"):
        load_dataset("movielens", datasets_path=tmp_path)
    (tmp_path / "movielens.data").write_text("1\t10\t4\t1000\n2\t10\t3\t90000\n")
    outcomes, treatment, covariates = load_dataset("movielens", datasets_path=tmp_path, time_freq="D")
    assert outcomes.shape[0] == 1 and outcomes.to_numpy().sum() == 2
    assert treatment is covariates is None

    from causaltensor.datasets.dataset_loader import create_y_dataframe
    long = pd.DataFrame({"unit": ["a", "a", "a", "b", "b", "b", "c", "c", "c"],
                         "time": [1, 2, 3] * 3, "y": [1., np.nan, 3., 4., 5., 6., 7., 8., 9.]})
    by_unit = create_y_dataframe(long, "unit", "time", "y")
    assert list(by_unit.index) == ["b", "c"]
    long.loc[4, "y"] = np.nan
    by_time = create_y_dataframe(long, "unit", "time", "y")
    assert list(by_time.columns) == [1, 3]
    (tmp_path / "retailrocket_filtered.csv").write_text(
        "itemid,day\n10,0\n10,8\n20,1\n"
    )
    (tmp_path / "truus.csv").write_text("sku_id,day\n10,0\n10,8\n20,1\n")
    (tmp_path / "dunnhumby_filtered.csv").write_text(
        "PRODUCT_ID,DAY,SALES_VALUE,PROMO\n10,0,2,0\n10,8,5,1\n20,1,3,0\n"
    )
    for name in ("retailrocket", "truus", "dunnhumby"):
        y, z, x = load_dataset(name, datasets_path=tmp_path, n_units=1, time_freq="W")
        assert list(y.index) == [10] and list(y.columns) == [0, 1]
        np.testing.assert_allclose(y.iloc[0], [2, 5] if name == "dunnhumby" else [1, 1])
        if name == "dunnhumby":
            np.testing.assert_allclose(z.iloc[0], [0, 1])
        else:
            assert z is None
        assert x is None
    with pytest.raises(ValueError, match="time_freq"):
        load_dataset("truus", datasets_path=tmp_path, time_freq="invalid")
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_dataset("unknown", datasets_path=tmp_path)

    pre = ["earn94q4", "earn95q1", "earn95q2", "earn95q3", "earn95q4"]
    post = ["earn96q2", "earn96q3", "earn96q4", "earn97q1", "earn97q2",
            "earn97q3", "earn97q4", "earn98q1", "earn98q2", "earn98q3"]
    cohort = pd.DataFrame({
        "mprid": [2, 1, 3], "sample": ["SJSA", "CONTROL", "SJSA"],
        "load_dt": pd.to_datetime(["1996-02-01", "1996-01-01", "1995-12-01"]),
        **{col: [20., 10., 30.] for col in pre + post},
    })
    cohort.to_stata(tmp_path / "jsapubdc.dta", write_index=False)
    y, z, x = load_dataset("jsa_dc", datasets_path=tmp_path)
    assert list(y.index) == ["1", "2"] and y.shape == (2, 15) and x is None
    assert not z.iloc[0].any() and not z.iloc[1, :5].any() and z.iloc[1, 5:].all()

    years = [1960, 1970, 1980, 1985, 1990]
    germany = pd.DataFrame([
        {"country": country, "year": year, "gdp": float(year),
         **dict.fromkeys(("infrate", "trade", "schooling", "industry",
                          "invest60", "invest70", "invest80"), 1.)}
        for country in ("West Germany", "France") for year in years
    ])
    germany.to_csv(tmp_path / "german_reunification.csv", index=False)
    y, z, x = load_dataset("german_reunification", datasets_path=tmp_path)
    assert z.loc["West Germany", 1990] == 1 and not z.loc["France"].any()
    assert x.loc["France", "gdp1985"] == 1985 and x.loc["West Germany", "invest80"] == 1


    import pyreadr
    states = pd.DataFrame([
        {"statefip": state, "year": year, "bmprate": float(state + year - 1980),
         **dict.fromkeys(("income", "ur", "poverty", "black", "perc1519", "aidscapita",
                          "crack", "alcohol", "parole", "probation", "capacity_operational"), 1.)}
        for state in (6, 48) for year in (1985, 1990, 1993, 1994)
    ])
    pyreadr.write_rdata(str(tmp_path / "texas.rda"), states)
    y, z, x = load_dataset("texas", datasets_path=tmp_path)
    assert z.loc["Texas", 1993] == 1 and not z.loc["California"].any()
    assert x.loc["Texas", "bmprate1990"] == y.loc["Texas", 1990]
