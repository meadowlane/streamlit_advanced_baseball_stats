"""Unit tests for data/fetcher.py — all network calls are mocked."""

from unittest.mock import call, patch
import pandas as pd
import pytest

from data.fetcher import (
    BATTER_KEEP_COLS,
    CORE_STAT_COLS,
    PITCHER_KEEP_COLS,
    STATCAST_KEEP_COLS,
    _ensure_traditional_slash_stats,
    _fetch_fg_batting_wrc_plus,
    _fetch_batting_stats,
    _fetch_pitching_stats,
    _fetch_statcast_batter,
    _fetch_statcast_pitcher,
    _lookup_player,
    get_player_row,
    assert_core_stats_present,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_fetcher_caches():
    _fetch_batting_stats.cache_clear()
    _fetch_pitching_stats.cache_clear()
    yield
    _fetch_batting_stats.cache_clear()
    _fetch_pitching_stats.cache_clear()


def _make_batting_df(names=("Aaron Judge", "Shohei Ohtani")) -> pd.DataFrame:
    """Minimal FanGraphs-shaped DataFrame with all 6 core stat columns."""
    rows = []
    for i, name in enumerate(names):
        rows.append(
            {
                "IDfg": 1000 + i,
                "Name": name,
                "Team": "NYY" if i == 0 else "LAD",
                "Season": 2024,
                "PA": 600,
                "wOBA": 0.400 + i * 0.010,
                "xwOBA": 0.395 + i * 0.010,
                "K%": 0.22 - i * 0.01,
                "BB%": 0.12 + i * 0.01,
                "HardHit%": 55.0 + i,
                "Barrel%": 20.0 + i,
            }
        )
    return pd.DataFrame(rows)


def _make_statcast_df(n=100) -> pd.DataFrame:
    """Minimal Statcast-shaped DataFrame covering STATCAST_KEEP_COLS."""

    rng = pd.date_range("2024-04-01", periods=n, freq="D")
    data = {
        "game_date": rng,
        "batter": [660271] * n,
        "pitcher": [123456] * n,
        "p_throws": ["R"] * (n // 2) + ["L"] * (n - n // 2),
        "home_team": ["LAD"] * n,
        "away_team": ["NYY"] * n,
        "inning": [(i % 9) + 1 for i in range(n)],
        "inning_topbot": ["Bot"] * n,
        "launch_speed": [98.0 if i % 3 == 0 else 88.0 for i in range(n)],
        "launch_angle": [15.0] * n,
        "barrel": [1 if i % 5 == 0 else 0 for i in range(n)],
        "estimated_woba_using_speedangle": [0.400] * n,
        "events": ["single"] * n,
        "description": ["hit_into_play"] * n,
        "stand": ["L"] * n,
    }
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# _fetch_batting_stats
# ---------------------------------------------------------------------------


class TestFetchBattingStats:
    @patch("data.fetcher.pb.batting_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_returns_dataframe(self, mock_cache, mock_batting):
        mock_batting.return_value = _make_batting_df()
        df = _fetch_batting_stats(2024)
        assert isinstance(df, pd.DataFrame)

    @patch("data.fetcher.pb.batting_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_calls_pybaseball_with_correct_season(self, mock_cache, mock_batting):
        mock_batting.return_value = _make_batting_df()
        _fetch_batting_stats(2023, min_pa=100)
        mock_batting.assert_called_once_with(2023, qual=100)

    @patch("data.fetcher.pb.batting_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_all_core_stats_present(self, mock_cache, mock_batting):
        mock_batting.return_value = _make_batting_df()
        df = _fetch_batting_stats(2024)
        for col in CORE_STAT_COLS:
            assert col in df.columns, f"Missing core stat: {col}"

    @patch("data.fetcher.pb.batting_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_default_min_pa_is_50(self, mock_cache, mock_batting):
        mock_batting.return_value = _make_batting_df()
        _fetch_batting_stats(2024)
        mock_batting.assert_called_once_with(2024, qual=50)

    @patch("data.fetcher.pb.batting_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_same_year_and_qualifier_hit_lru_cache(self, mock_cache, mock_batting):
        mock_batting.return_value = _make_batting_df()
        _fetch_batting_stats(2024, min_pa=10)
        _fetch_batting_stats(2024, min_pa=10)
        mock_cache.assert_called_once()
        mock_batting.assert_called_once_with(2024, qual=10)

    @patch("data.fetcher.fangraphs_api.fetch_batting_stats")
    @patch("data.fetcher._latest_available_season_year", return_value=2025)
    @patch("data.fetcher.pb.batting_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_future_season_skips_fetch_and_returns_empty(
        self, mock_cache, mock_batting, _mock_last, mock_api
    ):
        df = _fetch_batting_stats(2026)
        assert df.empty
        assert "warning" in df.attrs
        mock_batting.assert_not_called()
        mock_api.assert_not_called()
        mock_cache.assert_not_called()

    @patch(
        "data.fetcher.fangraphs_api.fetch_batting_stats",
        side_effect=ValueError("api down"),
    )
    @patch("data.fetcher._latest_available_season_year", return_value=2025)
    @patch("data.fetcher.pb.batting_stats", side_effect=ValueError("parse error"))
    @patch("data.fetcher.pb.cache.enable")
    def test_all_sources_failing_returns_empty_with_warning(
        self, mock_cache, mock_batting, _mock_last, mock_api
    ):
        df = _fetch_batting_stats(2025)
        assert df.empty
        assert "warning" in df.attrs
        mock_cache.assert_called_once()
        # Strict qualifier (50) then relaxed (1) are attempted on both sources.
        assert mock_batting.call_args_list[0] == call(2025, qual=50)
        assert mock_api.call_args_list[0] == call(2025, qual=50)

    @patch("data.fetcher.fangraphs_api.fetch_batting_stats")
    @patch("data.fetcher._latest_available_season_year", return_value=2025)
    @patch(
        "data.fetcher.pb.batting_stats", side_effect=ValueError("legacy endpoint gone")
    )
    @patch("data.fetcher.pb.cache.enable")
    def test_falls_back_to_fangraphs_api_when_pybaseball_fails(
        self, mock_cache, mock_batting, _mock_last, mock_api
    ):
        mock_api.return_value = _make_batting_df()
        df = _fetch_batting_stats(2025)
        assert not df.empty
        for col in CORE_STAT_COLS:
            assert col in df.columns
        mock_api.assert_called_once_with(2025, qual=50)


# ---------------------------------------------------------------------------
# _ensure_traditional_slash_stats
# ---------------------------------------------------------------------------


class TestEnsureTraditionalSlashStats:
    def test_maps_existing_case_insensitive_columns(self):
        df = pd.DataFrame(
            [
                {
                    "Name": "Test Hitter",
                    "Team": "AAA",
                    "avg": 0.280,
                    "obp": 0.360,
                    "slg": 0.500,
                    "ops": 0.860,
                }
            ]
        )
        out = _ensure_traditional_slash_stats(df)
        assert float(out.loc[0, "AVG"]) == pytest.approx(0.280, abs=1e-9)
        assert float(out.loc[0, "OBP"]) == pytest.approx(0.360, abs=1e-9)
        assert float(out.loc[0, "SLG"]) == pytest.approx(0.500, abs=1e-9)
        assert float(out.loc[0, "OPS"]) == pytest.approx(0.860, abs=1e-9)

    def test_computes_missing_slash_stats_from_counting_stats(self):
        df = pd.DataFrame(
            [
                {
                    "Name": "Test Hitter",
                    "Team": "AAA",
                    "H": 140,
                    "AB": 500,
                    "BB": 60,
                    "2B": 30,
                    "3B": 5,
                    "HR": 25,
                }
            ]
        )
        out = _ensure_traditional_slash_stats(df)
        assert float(out.loc[0, "AVG"]) == pytest.approx(0.280, abs=1e-9)
        assert float(out.loc[0, "OBP"]) == pytest.approx(
            (140 + 60) / (500 + 60), abs=1e-9
        )
        assert float(out.loc[0, "SLG"]) == pytest.approx(255 / 500, abs=1e-9)
        assert float(out.loc[0, "OPS"]) == pytest.approx(
            ((140 + 60) / (500 + 60)) + (255 / 500), abs=1e-9
        )

    def test_zero_denominators_return_nan(self):
        df = pd.DataFrame(
            [
                {
                    "Name": "Test Hitter",
                    "Team": "AAA",
                    "H": 0,
                    "AB": 0,
                    "BB": 0,
                    "2B": 0,
                    "3B": 0,
                    "HR": 0,
                }
            ]
        )
        out = _ensure_traditional_slash_stats(df)
        assert pd.isna(out.loc[0, "AVG"])
        assert pd.isna(out.loc[0, "OBP"])
        assert pd.isna(out.loc[0, "SLG"])
        assert pd.isna(out.loc[0, "OPS"])


# ---------------------------------------------------------------------------
# _fetch_fg_batting_wrc_plus
# ---------------------------------------------------------------------------


class TestFetchFgBattingWrcPlus:
    @patch("data.fetcher.pb.batting_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_returns_slim_wrc_plus_table(self, mock_cache, mock_batting):
        mock_batting.return_value = pd.DataFrame(
            [
                {"IDfg": 1001, "Name": "Aaron Judge", "Team": "NYY", "wRC+": 176},
                {"IDfg": 1002, "Name": "Juan Soto", "Team": "NYY", "wRC+": 181},
            ]
        )
        df = _fetch_fg_batting_wrc_plus(2024)

        assert set(
            ["season", "IDfg", "Name", "Team", "name_team_key", "wRC+"]
        ).issubset(df.columns)
        assert df["season"].nunique() == 1 and int(df["season"].iloc[0]) == 2024
        assert pd.api.types.is_numeric_dtype(df["wRC+"])
        assert df["name_team_key"].iloc[0] == "aaron judge|NYY"

    @patch(
        "data.fetcher.fangraphs_api.fetch_batting_stats",
        side_effect=RuntimeError("api down"),
    )
    @patch("data.fetcher.pb.batting_stats", side_effect=RuntimeError("rate limited"))
    @patch("data.fetcher.pb.cache.enable")
    def test_batting_stats_error_returns_empty(
        self, mock_cache, mock_batting, mock_api
    ):
        df = _fetch_fg_batting_wrc_plus(2024)
        assert df.empty
        mock_cache.assert_called_once()
        mock_batting.assert_called_once_with(2024)
        mock_api.assert_called_once_with(2024)

    @patch("data.fetcher.fangraphs_api.fetch_batting_stats")
    @patch("data.fetcher.pb.batting_stats", side_effect=RuntimeError("legacy gone"))
    @patch("data.fetcher.pb.cache.enable")
    def test_wrc_plus_falls_back_to_fangraphs_api(
        self, mock_cache, mock_batting, mock_api
    ):
        mock_api.return_value = pd.DataFrame(
            [{"IDfg": 1001, "Name": "Aaron Judge", "Team": "NYY", "wRC+": 176}]
        )
        df = _fetch_fg_batting_wrc_plus(2024)
        assert not df.empty
        assert int(df["wRC+"].iloc[0]) == 176
        mock_api.assert_called_once_with(2024)

    @patch("data.fetcher.pb.batting_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_missing_wrc_col_returns_empty(self, mock_cache, mock_batting):
        mock_batting.return_value = pd.DataFrame(
            [{"IDfg": 1001, "Name": "Aaron Judge", "Team": "NYY"}]
        )
        df = _fetch_fg_batting_wrc_plus(2024)
        assert df.empty


# ---------------------------------------------------------------------------
# _fetch_statcast_batter
# ---------------------------------------------------------------------------


class TestFetchStatcastBatter:
    def test_batter_keep_cols_is_superset(self):
        for col in STATCAST_KEEP_COLS:
            assert col in BATTER_KEEP_COLS
        for col in [
            "pitch_type",
            "release_speed",
            "plate_x",
            "plate_z",
            "sz_top",
            "sz_bot",
            "pfx_x",
            "pfx_z",
        ]:
            assert col in BATTER_KEEP_COLS

    @patch("data.fetcher.pb.statcast_batter")
    @patch("data.fetcher.pb.cache.enable")
    def test_returns_dataframe(self, mock_cache, mock_statcast):
        mock_statcast.return_value = _make_statcast_df()
        df = _fetch_statcast_batter(660271, 2024)
        assert isinstance(df, pd.DataFrame)

    @patch("data.fetcher.pb.statcast_batter")
    @patch("data.fetcher.pb.cache.enable")
    def test_date_range_covers_full_season(self, mock_cache, mock_statcast):
        mock_statcast.return_value = _make_statcast_df()
        _fetch_statcast_batter(660271, 2024)
        mock_statcast.assert_called_once_with("2024-03-01", "2024-11-30", 660271)

    @patch("data.fetcher.pb.statcast_batter")
    @patch("data.fetcher.pb.cache.enable")
    def test_only_keep_cols_returned(self, mock_cache, mock_statcast):
        full_df = _make_statcast_df()
        full_df["irrelevant_col"] = "noise"
        mock_statcast.return_value = full_df
        df = _fetch_statcast_batter(660271, 2024)
        assert "irrelevant_col" not in df.columns

    @patch("data.fetcher.pb.statcast_batter")
    @patch("data.fetcher.pb.cache.enable")
    def test_inning_col_retained(self, mock_cache, mock_statcast):
        """'inning' must survive the STATCAST_KEEP_COLS column filter."""
        mock_statcast.return_value = _make_statcast_df()
        df = _fetch_statcast_batter(660271, 2024)
        assert "inning" in df.columns

    @patch("data.fetcher.pb.statcast_batter")
    @patch("data.fetcher.pb.cache.enable")
    def test_fetch_statcast_batter_keeps_pitch_location_cols(
        self, mock_cache, mock_statcast
    ):
        full_df = _make_statcast_df()
        full_df["pitch_type"] = "FF"
        full_df["release_speed"] = 96.1
        full_df["plate_x"] = 0.12
        full_df["plate_z"] = 2.65
        full_df["sz_top"] = 3.45
        full_df["sz_bot"] = 1.55
        full_df["pfx_x"] = -0.35
        full_df["pfx_z"] = 1.10
        mock_statcast.return_value = full_df
        df = _fetch_statcast_batter(660271, 2024)
        for col in [
            "pitch_type",
            "release_speed",
            "plate_x",
            "plate_z",
            "sz_top",
            "sz_bot",
            "pfx_x",
            "pfx_z",
        ]:
            assert col in df.columns

    @patch("data.fetcher.pb.statcast_batter")
    @patch("data.fetcher.pb.cache.enable")
    def test_missing_statcast_cols_handled_gracefully(self, mock_cache, mock_statcast):
        """If Statcast response omits some columns, fetcher should not crash."""
        sparse_df = _make_statcast_df()[["game_date", "batter", "launch_speed"]]
        mock_statcast.return_value = sparse_df
        df = _fetch_statcast_batter(660271, 2024)
        assert list(df.columns) == ["game_date", "batter", "launch_speed"]


# ---------------------------------------------------------------------------
# _fetch_pitching_stats
# ---------------------------------------------------------------------------


class TestFetchPitchingStats:
    @patch("data.fetcher.pb.pitching_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_returns_dataframe(self, mock_cache, mock_pitching):
        mock_pitching.return_value = _make_batting_df()
        df = _fetch_pitching_stats(2024)
        assert isinstance(df, pd.DataFrame)

    @patch("data.fetcher.pb.pitching_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_calls_pybaseball_with_correct_season(self, mock_cache, mock_pitching):
        mock_pitching.return_value = _make_batting_df()
        _fetch_pitching_stats(2023, min_ip=100)
        mock_pitching.assert_called_once_with(2023, qual=100)

    @patch("data.fetcher.pb.pitching_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_default_min_ip_is_20(self, mock_cache, mock_pitching):
        mock_pitching.return_value = _make_batting_df()
        _fetch_pitching_stats(2024)
        mock_pitching.assert_called_once_with(2024, qual=20)

    @patch("data.fetcher.fangraphs_api.fetch_pitching_stats")
    @patch("data.fetcher._latest_available_season_year", return_value=2025)
    @patch("data.fetcher.pb.pitching_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_fetch_pitching_stats_future_season_returns_empty(
        self, mock_cache, mock_pitching, _mock_last, mock_api
    ):
        df = _fetch_pitching_stats(2026)
        assert df.empty
        assert "warning" in df.attrs
        mock_pitching.assert_not_called()
        mock_api.assert_not_called()
        mock_cache.assert_not_called()

    @patch(
        "data.fetcher.fangraphs_api.fetch_pitching_stats",
        side_effect=ValueError("api down"),
    )
    @patch("data.fetcher._latest_available_season_year", return_value=2025)
    @patch("data.fetcher.pb.pitching_stats", side_effect=ValueError("parse error"))
    @patch("data.fetcher.pb.cache.enable")
    def test_all_sources_failing_returns_empty_with_warning(
        self, mock_cache, mock_pitching, _mock_last, mock_api
    ):
        df = _fetch_pitching_stats(2025)
        assert df.empty
        assert "warning" in df.attrs
        mock_cache.assert_called_once()
        assert mock_pitching.call_args_list[0] == call(2025, qual=20)
        assert mock_api.call_args_list[0] == call(2025, qual=20)

    @patch("data.fetcher.fangraphs_api.fetch_pitching_stats")
    @patch("data.fetcher._latest_available_season_year", return_value=2025)
    @patch(
        "data.fetcher.pb.pitching_stats",
        side_effect=ValueError("legacy endpoint gone"),
    )
    @patch("data.fetcher.pb.cache.enable")
    def test_falls_back_to_fangraphs_api_when_pybaseball_fails(
        self, mock_cache, mock_pitching, _mock_last, mock_api
    ):
        mock_api.return_value = _make_batting_df()
        df = _fetch_pitching_stats(2025)
        assert not df.empty
        mock_api.assert_called_once_with(2025, qual=20)

    @patch("data.fetcher.pb.pitching_stats")
    @patch("data.fetcher.pb.cache.enable")
    def test_same_year_and_qualifier_hit_lru_cache(self, mock_cache, mock_pitching):
        mock_pitching.return_value = _make_batting_df()
        _fetch_pitching_stats(2024, min_ip=5)
        _fetch_pitching_stats(2024, min_ip=5)
        mock_cache.assert_called_once()
        mock_pitching.assert_called_once_with(2024, qual=5)


# ---------------------------------------------------------------------------
# _fetch_statcast_pitcher
# ---------------------------------------------------------------------------


class TestFetchStatcastPitcher:
    def test_pitcher_keep_cols_is_superset(self):
        for col in STATCAST_KEEP_COLS:
            assert col in PITCHER_KEEP_COLS
        for col in ["pitch_type", "release_speed", "release_spin_rate", "bb_type"]:
            assert col in PITCHER_KEEP_COLS

    @patch("data.fetcher.pb.statcast_pitcher")
    @patch("data.fetcher.pb.cache.enable")
    def test_returns_dataframe(self, mock_cache, mock_statcast):
        mock_statcast.return_value = _make_statcast_df()
        df = _fetch_statcast_pitcher(123456, 2024)
        assert isinstance(df, pd.DataFrame)

    @patch("data.fetcher.pb.statcast_pitcher")
    @patch("data.fetcher.pb.cache.enable")
    def test_date_range_covers_full_season(self, mock_cache, mock_statcast):
        mock_statcast.return_value = _make_statcast_df()
        _fetch_statcast_pitcher(123456, 2024)
        mock_statcast.assert_called_once_with("2024-03-01", "2024-11-30", 123456)

    @patch("data.fetcher.pb.statcast_pitcher")
    @patch("data.fetcher.pb.cache.enable")
    def test_only_keep_cols_returned(self, mock_cache, mock_statcast):
        full_df = _make_statcast_df()
        full_df["irrelevant_col"] = "noise"
        mock_statcast.return_value = full_df
        df = _fetch_statcast_pitcher(123456, 2024)
        assert "irrelevant_col" not in df.columns

    @patch("data.fetcher.pb.statcast_pitcher")
    @patch("data.fetcher.pb.cache.enable")
    def test_fetch_statcast_pitcher_keeps_expected_cols(
        self, mock_cache, mock_statcast
    ):
        full_df = _make_statcast_df()
        full_df["pitch_type"] = "FF"
        full_df["release_speed"] = 96.1
        full_df["release_spin_rate"] = 2350.0
        full_df["bb_type"] = "fly_ball"
        mock_statcast.return_value = full_df
        df = _fetch_statcast_pitcher(123456, 2024)
        for col in ["pitch_type", "release_speed", "release_spin_rate", "bb_type"]:
            assert col in df.columns

    @patch("data.fetcher.pb.statcast_pitcher")
    @patch("data.fetcher.pb.cache.enable")
    def test_missing_statcast_cols_handled_gracefully(self, mock_cache, mock_statcast):
        sparse_df = _make_statcast_df()[["game_date", "pitcher", "launch_speed"]]
        mock_statcast.return_value = sparse_df
        df = _fetch_statcast_pitcher(123456, 2024)
        assert list(df.columns) == ["game_date", "pitcher", "launch_speed"]


# ---------------------------------------------------------------------------
# _lookup_player
# ---------------------------------------------------------------------------


class TestLookupPlayer:
    @patch("data.fetcher.pb.playerid_lookup")
    def test_passes_names_to_pybaseball(self, mock_lookup):
        mock_lookup.return_value = pd.DataFrame(
            [{"name_last": "ohtani", "name_first": "shohei", "key_mlbam": 660271}]
        )
        _lookup_player("ohtani", "shohei")
        mock_lookup.assert_called_once_with("ohtani", "shohei")

    @patch("data.fetcher.pb.playerid_lookup")
    def test_last_name_only(self, mock_lookup):
        mock_lookup.return_value = pd.DataFrame()
        _lookup_player("judge")
        mock_lookup.assert_called_once_with("judge", "")


# ---------------------------------------------------------------------------
# get_player_row
# ---------------------------------------------------------------------------


class TestGetPlayerRow:
    def test_returns_matching_row(self):
        df = _make_batting_df()
        row = get_player_row(df, "Aaron Judge")
        assert row is not None
        assert row["Name"] == "Aaron Judge"

    def test_case_insensitive(self):
        df = _make_batting_df()
        row = get_player_row(df, "aaron judge")
        assert row is not None

    def test_returns_none_when_not_found(self):
        df = _make_batting_df()
        row = get_player_row(df, "Babe Ruth")
        assert row is None


# ---------------------------------------------------------------------------
# assert_core_stats_present
# ---------------------------------------------------------------------------


class TestAssertCoreStatsPresent:
    def test_passes_when_all_cols_present(self):
        df = _make_batting_df()
        assert_core_stats_present(df)  # should not raise

    def test_raises_when_col_missing(self):
        df = _make_batting_df().drop(columns=["xwOBA"])
        with pytest.raises(ValueError, match="xwOBA"):
            assert_core_stats_present(df)
