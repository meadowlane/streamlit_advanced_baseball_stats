"""Unit tests for data/fangraphs_api.py — all HTTP calls are mocked."""

from unittest.mock import MagicMock, patch

import pytest

from data import fangraphs_api


def _mock_response(payload, status: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


class TestFetchBattingStats:
    @patch("data.fangraphs_api.requests.get")
    def test_maps_columns_and_returns_frame(self, mock_get):
        payload = {
            "data": [
                {
                    "Season": 2025,
                    "Name": "Aaron Judge",
                    "Team": "NYY",
                    "playerid": 15640,
                    "xMLBAMID": "592450",
                    "PA": 700,
                    "wOBA": 0.458,
                    "xwOBA": 0.440,
                    "K%": 0.245,
                    "BB%": 0.180,
                    "wRC+": 218,
                    "AVG": 0.322,
                }
            ]
        }
        mock_get.return_value = _mock_response(payload)

        df = fangraphs_api.fetch_batting_stats(2025, qual=50)

        assert len(df) == 1
        # FanGraphs JSON keys are renamed to pybaseball-compatible names.
        assert "IDfg" in df.columns and "playerid" not in df.columns
        assert "key_mlbam" in df.columns and "xMLBAMID" not in df.columns
        assert int(df["IDfg"].iloc[0]) == 15640
        assert int(df["key_mlbam"].iloc[0]) == 592450
        assert df["Name"].iloc[0] == "Aaron Judge"

    @patch("data.fangraphs_api.requests.get")
    def test_strips_html_from_name(self, mock_get):
        payload = {
            "data": [
                {
                    "Name": '<a href="/players/aaron-judge/15640">Aaron Judge</a>',
                    "playerid": 15640,
                    "Team": "NYY",
                }
            ]
        }
        mock_get.return_value = _mock_response(payload)

        df = fangraphs_api.fetch_batting_stats(2025)
        assert df["Name"].iloc[0] == "Aaron Judge"

    @patch("data.fangraphs_api.requests.get")
    def test_sends_qualifier_and_season_params(self, mock_get):
        mock_get.return_value = _mock_response({"data": []})

        fangraphs_api.fetch_batting_stats(2024, qual=100)

        _, kwargs = mock_get.call_args
        params = kwargs["params"]
        assert params["stats"] == "bat"
        assert params["season"] == "2024"
        assert params["season1"] == "2024"
        assert params["qual"] == "100"
        # The column-id type string comes from pybaseball's enums.
        assert params["type"].startswith("c,")

    @patch("data.fangraphs_api.requests.get")
    def test_none_qualifier_uses_fangraphs_default(self, mock_get):
        mock_get.return_value = _mock_response({"data": []})
        fangraphs_api.fetch_batting_stats(2024, qual=None)
        _, kwargs = mock_get.call_args
        assert kwargs["params"]["qual"] == "y"

    @patch("data.fangraphs_api.requests.get")
    def test_http_error_propagates(self, mock_get):
        resp = MagicMock()
        resp.raise_for_status.side_effect = RuntimeError("403")
        mock_get.return_value = resp
        with pytest.raises(RuntimeError):
            fangraphs_api.fetch_batting_stats(2025)

    @patch("data.fangraphs_api.requests.get")
    def test_unexpected_shape_raises(self, mock_get):
        mock_get.return_value = _mock_response({"unexpected": "shape"})
        with pytest.raises(ValueError):
            fangraphs_api.fetch_batting_stats(2025)

    @patch("data.fangraphs_api.requests.get")
    def test_empty_data_returns_empty_frame(self, mock_get):
        mock_get.return_value = _mock_response({"data": []})
        df = fangraphs_api.fetch_batting_stats(2025)
        assert df.empty


class TestFetchPitchingStats:
    @patch("data.fangraphs_api.requests.get")
    def test_uses_pitching_category(self, mock_get):
        mock_get.return_value = _mock_response({"data": []})
        fangraphs_api.fetch_pitching_stats(2025, qual=20)
        _, kwargs = mock_get.call_args
        assert kwargs["params"]["stats"] == "pit"
        assert kwargs["params"]["qual"] == "20"

    @patch("data.fangraphs_api.requests.get")
    def test_accepts_bare_list_payload(self, mock_get):
        mock_get.return_value = _mock_response(
            [{"Name": "Tarik Skubal", "playerid": 22267, "ERA": 2.39}]
        )
        df = fangraphs_api.fetch_pitching_stats(2025)
        assert len(df) == 1
        assert int(df["IDfg"].iloc[0]) == 22267
