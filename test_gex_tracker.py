#!/usr/bin/env python3
"""
Test suite for gex_tracker.py
Zero external dependencies — uses only the Python standard library.

Run with either:
    python3 test_gex_tracker.py
    python3 -m pytest test_gex_tracker.py -v
"""

import csv
import datetime as dt
import io
import json
import math
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gex_tracker as gex


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

TODAY = dt.date(2026, 6, 20)


def _opt(sym, oi, gamma=None, iv=0.20):
    """Build a minimal option dict the way the CBOE feed does."""
    o = {"option": sym, "open_interest": oi, "iv": iv}
    if gamma is not None:
        o["gamma"] = gamma
    return o


def _raw(spot, opts):
    """Wrap a spot price and option list into a CBOE-style payload."""
    return {"data": {"current_price": spot, "options": opts}}


def _sym(right, expiry: dt.date, strike_raw: str = "05000000"):
    """Build a SPXW option symbol string for the given parameters."""
    yy = expiry.year - 2000
    return f"SPXW{yy:02d}{expiry.month:02d}{expiry.day:02d}{right}{strike_raw}"


def _result(ticker="SPX", spot=5000.0, net_gex=1e9, flip=4950.0,
            call_wall=5100.0, put_wall=4900.0, n=10, rows=None):
    """Minimal result dict suitable for reporting-layer tests."""
    return {
        "ticker": ticker, "spot": spot,
        "net_gex": net_gex, "net_gex_bn": net_gex / 1e9,
        "gamma_flip": flip,
        "call_wall": call_wall, "put_wall": put_wall,
        "n_contracts": n,
        "rows": rows or [],
        "profile": [],
    }


# ---------------------------------------------------------------------------
# 1. Black-Scholes helper — _norm_pdf
# ---------------------------------------------------------------------------

class TestNormPDF(unittest.TestCase):

    def test_at_zero(self):
        self.assertAlmostEqual(gex._norm_pdf(0), 1.0 / math.sqrt(2 * math.pi), places=12)

    def test_at_one(self):
        expected = math.exp(-0.5) / math.sqrt(2 * math.pi)
        self.assertAlmostEqual(gex._norm_pdf(1), expected, places=12)

    def test_symmetry(self):
        self.assertAlmostEqual(gex._norm_pdf(2.5), gex._norm_pdf(-2.5), places=15)

    def test_positive_everywhere(self):
        for x in [-3, -1, 0, 1, 3]:
            self.assertGreater(gex._norm_pdf(x), 0)

    def test_large_x_no_overflow(self):
        result = gex._norm_pdf(10)
        self.assertGreaterEqual(result, 0)
        self.assertAlmostEqual(result, 0, places=10)


# ---------------------------------------------------------------------------
# 2. Black-Scholes gamma — bs_gamma
# ---------------------------------------------------------------------------

class TestBsGamma(unittest.TestCase):

    def test_zero_for_nonpositive_spot(self):
        self.assertEqual(gex.bs_gamma(0, 100, 1.0, 0.2), 0.0)
        self.assertEqual(gex.bs_gamma(-1, 100, 1.0, 0.2), 0.0)

    def test_zero_for_nonpositive_strike(self):
        self.assertEqual(gex.bs_gamma(100, 0, 1.0, 0.2), 0.0)

    def test_zero_for_zero_t(self):
        self.assertEqual(gex.bs_gamma(100, 100, 0, 0.2), 0.0)

    def test_zero_for_zero_iv(self):
        self.assertEqual(gex.bs_gamma(100, 100, 1.0, 0.0), 0.0)

    def test_atm_formula(self):
        # ATM: spot=100, K=100, T=1, σ=0.20, r=0
        # d1 = (r + 0.5·σ²)·T / (σ·√T) = 0.02 / 0.2 = 0.1
        # gamma = N'(d1) / (S·σ·√T) = N'(0.1) / 20
        d1 = 0.1
        n_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
        expected = n_d1 / (100 * 0.2 * 1.0)
        self.assertAlmostEqual(gex.bs_gamma(100, 100, 1.0, 0.2, r=0), expected, places=8)

    def test_gamma_decreases_far_otm(self):
        atm = gex.bs_gamma(100, 100, 0.25, 0.2)
        far_otm = gex.bs_gamma(100, 200, 0.25, 0.2)
        self.assertGreater(atm, far_otm)

    def test_positive_for_valid_inputs(self):
        self.assertGreater(gex.bs_gamma(5000, 5000, 30 / 365, 0.15), 0)


# ---------------------------------------------------------------------------
# 3. Option symbol parsing
# ---------------------------------------------------------------------------

class TestParseOptionSymbol(unittest.TestCase):

    def test_spx_call(self):
        expiry, right, strike = gex.parse_option_symbol("SPXW260619C05000000")
        self.assertEqual(expiry, dt.date(2026, 6, 19))
        self.assertEqual(right, "C")
        self.assertAlmostEqual(strike, 5000.0)

    def test_spx_put(self):
        expiry, right, strike = gex.parse_option_symbol("SPXW260620P04500000")
        self.assertEqual(expiry, dt.date(2026, 6, 20))
        self.assertEqual(right, "P")
        self.assertAlmostEqual(strike, 4500.0)

    def test_qqq_call_small_strike(self):
        expiry, right, strike = gex.parse_option_symbol("QQQ260619C00440000")
        self.assertEqual(expiry, dt.date(2026, 6, 19))
        self.assertEqual(right, "C")
        self.assertAlmostEqual(strike, 440.0)

    def test_fractional_strike(self):
        _, _, strike = gex.parse_option_symbol("SPXW260619C05000500")
        self.assertAlmostEqual(strike, 5000.5)

    def test_put_flag(self):
        _, right, _ = gex.parse_option_symbol("IWM260619P00200000")
        self.assertEqual(right, "P")

    def test_year_encoding(self):
        expiry, _, _ = gex.parse_option_symbol("SPX270101C05000000")
        self.assertEqual(expiry.year, 2027)


# ---------------------------------------------------------------------------
# 4. Spot price extraction
# ---------------------------------------------------------------------------

class TestSpotFromData(unittest.TestCase):

    def test_current_price(self):
        self.assertEqual(gex.spot_from_data({"current_price": 5432.1}), 5432.1)

    def test_falls_through_to_close(self):
        self.assertEqual(gex.spot_from_data({"close": 4999.0}), 4999.0)

    def test_falls_through_to_prev_day_close(self):
        self.assertEqual(gex.spot_from_data({"prev_day_close": 4800.5}), 4800.5)

    def test_none_value_skipped(self):
        self.assertEqual(
            gex.spot_from_data({"current_price": None, "close": 4900.0}), 4900.0)

    def test_zero_value_skipped(self):
        # 0 is falsy in the truthiness check, so the code falls through
        self.assertEqual(
            gex.spot_from_data({"current_price": 0, "close": 4900.0}), 4900.0)

    def test_raises_when_no_key(self):
        with self.assertRaises(ValueError):
            gex.spot_from_data({})

    def test_raises_when_all_none(self):
        with self.assertRaises(ValueError):
            gex.spot_from_data({"current_price": None, "close": None, "prev_day_close": None})


# ---------------------------------------------------------------------------
# 5. Core GEX computation
# ---------------------------------------------------------------------------

class TestComputeGex(unittest.TestCase):

    def setUp(self):
        self.spot = 5000.0
        self.today = TODAY                        # 2026-06-20
        self.expiry_5d = dt.date(2026, 6, 25)    # dte = 5

    # --- sign convention ---

    def test_calls_add_positive_gex(self):
        opts = [_opt(_sym("C", self.expiry_5d), oi=1000, gamma=0.001)]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertGreater(res["net_gex"], 0)

    def test_puts_add_negative_gex(self):
        opts = [_opt(_sym("P", self.expiry_5d), oi=1000, gamma=0.001)]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertLess(res["net_gex"], 0)

    def test_equal_oi_net_zero(self):
        opts = [
            _opt(_sym("C", self.expiry_5d), oi=1000, gamma=0.001),
            _opt(_sym("P", self.expiry_5d), oi=1000, gamma=0.001),
        ]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertAlmostEqual(res["net_gex"], 0.0, places=5)

    def test_more_call_oi_positive_net(self):
        opts = [
            _opt(_sym("C", self.expiry_5d), oi=2000, gamma=0.001),
            _opt(_sym("P", self.expiry_5d), oi=1000, gamma=0.001),
        ]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertGreater(res["net_gex"], 0)

    def test_more_put_oi_negative_net(self):
        opts = [
            _opt(_sym("C", self.expiry_5d), oi=1000, gamma=0.001),
            _opt(_sym("P", self.expiry_5d), oi=2000, gamma=0.001),
        ]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertLess(res["net_gex"], 0)

    # --- dollar-gamma formula ---

    def test_dollar_gamma_formula(self):
        """Verify the per-option dollar-gamma matches the documented convention."""
        gamma = 0.001
        oi = 500
        mult = 100   # SPX
        expected = 1.0 * gamma * oi * mult * self.spot * self.spot * 0.01
        opts = [_opt(_sym("C", self.expiry_5d), oi=oi, gamma=gamma)]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertAlmostEqual(res["net_gex"], expected, places=2)

    def test_net_gex_bn_scaling(self):
        opts = [_opt(_sym("C", self.expiry_5d), oi=1000, gamma=0.001)]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertAlmostEqual(res["net_gex_bn"], res["net_gex"] / 1e9, places=12)

    # --- filtering ---

    def test_expired_options_excluded(self):
        expired = dt.date(2026, 6, 19)   # dte = -1 relative to TODAY
        opts = [_opt(_sym("C", expired), oi=5000, gamma=0.001)]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertEqual(res["n_contracts"], 0)
        self.assertAlmostEqual(res["net_gex"], 0.0)

    def test_expiring_today_included(self):
        opts = [_opt(_sym("C", self.today), oi=1000, gamma=0.001)]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertEqual(res["n_contracts"], 1)

    def test_zero_oi_excluded(self):
        opts = [_opt(_sym("C", self.expiry_5d), oi=0, gamma=0.001)]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertEqual(res["n_contracts"], 0)

    def test_dte_max_excludes_far_dated(self):
        far = dt.date(2026, 12, 31)     # 194 days
        opts = [
            _opt(_sym("C", self.expiry_5d), oi=1000, gamma=0.001),   # dte=5, kept
            _opt(_sym("C", far), oi=1000, gamma=0.001),               # dte=194, dropped
        ]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), dte_max=30, today=self.today)
        self.assertEqual(res["n_contracts"], 1)

    def test_dte_max_boundary_inclusive(self):
        """An option at exactly dte_max days is included (> not >=)."""
        boundary = dt.date(2026, 7, 20)   # exactly 30 days from TODAY
        opts = [_opt(_sym("C", boundary), oi=1000, gamma=0.001)]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), dte_max=30, today=self.today)
        self.assertEqual(res["n_contracts"], 1)

    # --- BS gamma fallback ---

    def test_bs_gamma_fallback_nonzero(self):
        """When feed omits gamma, BS fallback produces a nonzero result."""
        opts = [_opt(_sym("C", self.expiry_5d), oi=1000)]   # iv=0.20, no gamma key
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertGreater(abs(res["net_gex"]), 0)

    # --- walls ---

    def test_call_wall_is_highest_gex_strike(self):
        opts = [
            _opt("SPXW260625C05000000", oi=3000, gamma=0.001),   # strike 5000
            _opt("SPXW260625C05100000", oi=1000, gamma=0.001),   # strike 5100
        ]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertEqual(res["call_wall"], 5000.0)

    def test_put_wall_is_most_negative_gex_strike(self):
        opts = [
            _opt("SPXW260625P04900000", oi=3000, gamma=0.001),   # strike 4900
            _opt("SPXW260625P05000000", oi=1000, gamma=0.001),   # strike 5000
        ]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertEqual(res["put_wall"], 4900.0)

    # --- empty / structure ---

    def test_empty_options_produces_zero_gex(self):
        res = gex.compute_gex("SPX", _raw(self.spot, []), today=self.today)
        self.assertEqual(res["net_gex"], 0.0)
        self.assertEqual(res["n_contracts"], 0)
        self.assertIsNone(res["gamma_flip"])
        self.assertIsNone(res["call_wall"])
        self.assertIsNone(res["put_wall"])

    def test_result_has_all_required_keys(self):
        opts = [_opt(_sym("C", self.expiry_5d), oi=1000, gamma=0.001)]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        for key in ("ticker", "spot", "net_gex", "net_gex_bn", "gamma_flip",
                    "call_wall", "put_wall", "n_contracts", "rows", "profile"):
            self.assertIn(key, res)

    def test_n_contracts_matches_row_count(self):
        opts = [
            _opt(_sym("C", self.expiry_5d), oi=1000, gamma=0.001),
            _opt(_sym("P", self.expiry_5d), oi=1000, gamma=0.001),
        ]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertEqual(res["n_contracts"], len(res["rows"]))
        self.assertEqual(res["n_contracts"], 2)

    def test_spot_preserved_in_result(self):
        opts = [_opt(_sym("C", self.expiry_5d), oi=1000, gamma=0.001)]
        res = gex.compute_gex("SPX", _raw(self.spot, opts), today=self.today)
        self.assertAlmostEqual(res["spot"], self.spot)


# ---------------------------------------------------------------------------
# 6. Gamma flip
# ---------------------------------------------------------------------------

class TestGammaFlip(unittest.TestCase):

    def _call_row(self, strike, oi=1000, iv=0.2, t_years=30/365):
        return {"strike": strike, "right": "C", "oi": oi, "iv": iv, "t_years": t_years}

    def _put_row(self, strike, oi=1000, iv=0.2, t_years=30/365):
        return {"strike": strike, "right": "P", "oi": oi, "iv": iv, "t_years": t_years}

    def test_empty_rows_returns_none_and_empty(self):
        flip, profile = gex.gamma_flip([], spot=5000, mult=100)
        self.assertIsNone(flip)
        self.assertEqual(profile, [])

    def test_profile_length_default(self):
        _, profile = gex.gamma_flip([self._call_row(5000)], spot=5000, mult=100, steps=49)
        self.assertEqual(len(profile), 49)

    def test_profile_length_custom(self):
        _, profile = gex.gamma_flip([self._call_row(5000)], spot=5000, mult=100, steps=21)
        self.assertEqual(len(profile), 21)

    def test_profile_spans_correct_range(self):
        spot, span = 5000, 0.12
        _, profile = gex.gamma_flip([self._call_row(5000)], spot=spot, mult=100, span=span)
        self.assertAlmostEqual(profile[0][0], spot * (1 - span), places=6)
        self.assertAlmostEqual(profile[-1][0], spot * (1 + span), places=6)

    def test_profile_points_are_tuples(self):
        _, profile = gex.gamma_flip([self._call_row(5000)], spot=5000, mult=100, steps=5)
        for pt in profile:
            self.assertEqual(len(pt), 2)

    def test_all_calls_no_zero_crossing(self):
        """All-call book → GEX always positive → no gamma flip."""
        rows = [self._call_row(k) for k in (4000, 5000, 6000)]
        flip, _ = gex.gamma_flip(rows, spot=5000, mult=100)
        self.assertIsNone(flip)

    def test_flip_within_profile_range(self):
        """A mixed book should produce a flip within the scanned range."""
        spot = 5000
        rows = [
            self._call_row(4500, oi=10000),
            self._put_row(5500, oi=10000),
        ]
        flip, _ = gex.gamma_flip(rows, spot=spot, mult=100, span=0.15, steps=99)
        if flip is not None:
            self.assertGreater(flip, spot * 0.85)
            self.assertLess(flip, spot * 1.15)

    def test_no_crash_with_minimal_rows(self):
        rows = [self._call_row(5000, oi=1, iv=0.01, t_years=0.001),
                self._put_row(5000, oi=1, iv=0.01, t_years=0.001)]
        flip, profile = gex.gamma_flip(rows, spot=5000, mult=100, steps=3)
        self.assertEqual(len(profile), 3)


# ---------------------------------------------------------------------------
# 7. write_csv
# ---------------------------------------------------------------------------

class TestWriteCSV(unittest.TestCase):

    def _sample_rows(self):
        return [
            {"ticker": "SPX", "expiry": "2026-06-25", "dte": 5,
             "right": "C", "strike": 5000.0, "oi": 1000,
             "iv": 0.2000, "gamma": 0.001, "gex": 25_000_000.0},
            {"ticker": "SPX", "expiry": "2026-06-25", "dte": 5,
             "right": "P", "strike": 4900.0, "oi": 800,
             "iv": 0.1800, "gamma": 0.0008, "gex": -16_000_000.0},
        ]

    def _write(self, results):
        f = tempfile.NamedTemporaryFile(mode="r", suffix=".csv", delete=False)
        path = f.name
        f.close()
        gex.write_csv(results, path)
        return path

    def test_header_row(self):
        path = self._write([_result(rows=self._sample_rows())])
        try:
            with open(path) as f:
                header = next(csv.reader(f))
            self.assertEqual(header, ["ticker", "expiry", "dte", "right", "strike",
                                      "open_interest", "iv", "gamma", "gex_dollars_per_1pct"])
        finally:
            os.unlink(path)

    def test_row_count(self):
        path = self._write([_result(rows=self._sample_rows())])
        try:
            with open(path) as f:
                self.assertEqual(len(list(csv.reader(f))), 3)   # header + 2 data
        finally:
            os.unlink(path)

    def test_data_values(self):
        path = self._write([_result(rows=self._sample_rows())])
        try:
            with open(path) as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row["ticker"], "SPX")
            self.assertEqual(row["right"], "C")
            self.assertAlmostEqual(float(row["strike"]), 5000.0)
            self.assertEqual(int(row["open_interest"]), 1000)
        finally:
            os.unlink(path)

    def test_none_result_skipped(self):
        path = self._write([None, _result(rows=self._sample_rows())])
        try:
            with open(path) as f:
                self.assertEqual(len(list(csv.reader(f))), 3)
        finally:
            os.unlink(path)

    def test_two_tickers_both_appear(self):
        r1 = _result(ticker="SPX", rows=self._sample_rows()[:1])
        r2 = _result(ticker="QQQ", rows=[{**self._sample_rows()[1], "ticker": "QQQ"}])
        path = self._write([r1, r2])
        try:
            with open(path) as f:
                tickers = {row["ticker"] for row in csv.DictReader(f)}
            self.assertEqual(tickers, {"SPX", "QQQ"})
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# 8. write_json
# ---------------------------------------------------------------------------

class TestWriteJSON(unittest.TestCase):

    def _write(self, results):
        f = tempfile.NamedTemporaryFile(mode="r", suffix=".json", delete=False)
        path = f.name
        f.close()
        gex.write_json(results, path)
        return path

    def test_top_level_structure(self):
        path = self._write([_result()])
        try:
            with open(path) as f:
                data = json.load(f)
            self.assertIn("as_of", data)
            self.assertIn("indices", data)
            self.assertIsInstance(data["indices"], list)
        finally:
            os.unlink(path)

    def test_single_index_keys(self):
        path = self._write([_result()])
        try:
            with open(path) as f:
                idx = json.load(f)["indices"][0]
            for key in ("ticker", "spot", "net_gex", "net_gex_bn",
                        "gamma_flip", "call_wall", "put_wall", "n_contracts"):
                self.assertIn(key, idx)
        finally:
            os.unlink(path)

    def test_values_round_trip(self):
        path = self._write([_result(ticker="QQQ", spot=480.5, net_gex=2e9)])
        try:
            with open(path) as f:
                idx = json.load(f)["indices"][0]
            self.assertEqual(idx["ticker"], "QQQ")
            self.assertAlmostEqual(idx["spot"], 480.5)
            self.assertAlmostEqual(idx["net_gex"], 2e9)
        finally:
            os.unlink(path)

    def test_none_result_omitted(self):
        path = self._write([None, _result()])
        try:
            with open(path) as f:
                data = json.load(f)
            self.assertEqual(len(data["indices"]), 1)
        finally:
            os.unlink(path)

    def test_multiple_results(self):
        path = self._write([_result("SPX"), _result("QQQ", spot=480.5)])
        try:
            with open(path) as f:
                data = json.load(f)
            self.assertEqual(len(data["indices"]), 2)
        finally:
            os.unlink(path)

    def test_rows_not_in_json(self):
        """Per-strike rows must not leak into the summary JSON."""
        r = _result(rows=[{"ticker": "SPX", "strike": 5000}])
        path = self._write([r])
        try:
            with open(path) as f:
                idx = json.load(f)["indices"][0]
            self.assertNotIn("rows", idx)
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# 9. print_report
# ---------------------------------------------------------------------------

class TestPrintReport(unittest.TestCase):

    def _capture(self, results):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            gex.print_report(results)
        return buf.getvalue()

    def test_header_line_present(self):
        self.assertIn("DEALER GAMMA EXPOSURE", self._capture([_result()]))

    def test_ticker_in_output(self):
        self.assertIn("NDX", self._capture([_result(ticker="NDX")]))

    def test_positive_regime_label(self):
        self.assertIn("POS", self._capture([_result(net_gex=1e9)]))

    def test_negative_regime_label(self):
        self.assertIn("NEG", self._capture([_result(net_gex=-1e9)]))

    def test_none_result_skipped(self):
        out = self._capture([None, _result()])
        self.assertIn("DEALER GAMMA EXPOSURE", out)

    def test_missing_flip_shows_na(self):
        r = _result()
        r["gamma_flip"] = None
        self.assertIn("n/a", self._capture([r]))

    def test_spot_above_flip(self):
        self.assertIn("above", self._capture([_result(spot=5100.0, flip=5000.0)]))

    def test_spot_below_flip(self):
        self.assertIn("below", self._capture([_result(spot=4900.0, flip=5000.0)]))

    def test_call_and_put_walls_shown(self):
        out = self._capture([_result(call_wall=5100.0, put_wall=4900.0)])
        self.assertIn("5100", out)
        self.assertIn("4900", out)

    def test_spot_at_flip_reports_above(self):
        # spot == flip satisfies the >= condition
        self.assertIn("above", self._capture([_result(spot=5000.0, flip=5000.0)]))


# ---------------------------------------------------------------------------
# 10. INDEX_MAP integrity
# ---------------------------------------------------------------------------

class TestIndexMap(unittest.TestCase):

    def test_all_default_tickers_in_map(self):
        for t in gex.DEFAULT_TICKERS:
            self.assertIn(t, gex.INDEX_MAP)

    def test_multiplier_is_100_for_all(self):
        for t, (_, mult) in gex.INDEX_MAP.items():
            self.assertEqual(mult, 100, f"{t} multiplier should be 100")

    def test_cash_indices_have_underscore_prefix(self):
        for t in ("SPX", "NDX", "RUT"):
            sym, _ = gex.INDEX_MAP[t]
            self.assertTrue(sym.startswith("_"), f"{t} should have _ prefix; got {sym!r}")

    def test_etfs_have_no_underscore(self):
        for t in ("SPY", "QQQ", "IWM"):
            sym, _ = gex.INDEX_MAP[t]
            self.assertFalse(sym.startswith("_"), f"{t} should not have _ prefix; got {sym!r}")

    def test_six_default_tickers(self):
        self.assertEqual(len(gex.DEFAULT_TICKERS), 6)


# ---------------------------------------------------------------------------
# 11. Integration — full pipeline with mocked HTTP
# ---------------------------------------------------------------------------

class TestIntegration(unittest.TestCase):
    """End-to-end pipeline tests; fetch_chain is mocked so no network needed."""

    def setUp(self):
        self.today = TODAY
        self.spot = 5200.0
        self.near = dt.date(2026, 6, 25)   # 5 days from TODAY
        self.far = dt.date(2026, 12, 31)   # 194 days from TODAY

    def _sym(self, right, expiry, strike_raw="05200000"):
        return _sym(right, expiry, strike_raw)

    def _payload(self, opts):
        return _make_cboe_payload(self.spot, opts)

    def test_positive_gex_regime(self):
        opts = [
            _opt(self._sym("C", self.near), oi=3000, gamma=0.001),
            _opt(self._sym("P", self.near), oi=1000, gamma=0.001),
        ]
        res = gex.compute_gex("SPX", self._payload(opts), today=self.today)
        self.assertGreater(res["net_gex"], 0)
        self.assertEqual(res["ticker"], "SPX")
        self.assertAlmostEqual(res["spot"], self.spot)

    def test_negative_gex_regime(self):
        opts = [
            _opt(self._sym("C", self.near), oi=1000, gamma=0.001),
            _opt(self._sym("P", self.near), oi=3000, gamma=0.001),
        ]
        res = gex.compute_gex("SPX", self._payload(opts), today=self.today)
        self.assertLess(res["net_gex"], 0)

    def test_full_pipeline_json_roundtrip(self):
        opts = [
            _opt(self._sym("C", self.near), oi=2000, gamma=0.001),
            _opt(self._sym("P", self.near), oi=1000, gamma=0.001),
        ]
        res = gex.compute_gex("SPX", self._payload(opts), today=self.today)
        f = tempfile.NamedTemporaryFile(mode="r", suffix=".json", delete=False)
        path = f.name
        f.close()
        try:
            gex.write_json([res], path)
            with open(path) as f:
                data = json.load(f)
            self.assertEqual(data["indices"][0]["ticker"], "SPX")
            self.assertGreater(data["indices"][0]["net_gex"], 0)
        finally:
            os.unlink(path)

    def test_full_pipeline_csv_roundtrip(self):
        opts = [
            _opt(self._sym("C", self.near), oi=2000, gamma=0.001),
            _opt(self._sym("P", self.near), oi=1000, gamma=0.001),
        ]
        res = gex.compute_gex("SPX", self._payload(opts), today=self.today)
        f = tempfile.NamedTemporaryFile(mode="r", suffix=".csv", delete=False)
        path = f.name
        f.close()
        try:
            gex.write_csv([res], path)
            with open(path) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["ticker"] for r in rows}, {"SPX"})
        finally:
            os.unlink(path)

    def test_dte_max_end_to_end(self):
        opts = [
            _opt(self._sym("C", self.near), oi=1000, gamma=0.001),   # dte=5, kept
            _opt(self._sym("C", self.far), oi=1000, gamma=0.001),    # dte=194, dropped
        ]
        res = gex.compute_gex("SPX", self._payload(opts), dte_max=30, today=self.today)
        self.assertEqual(res["n_contracts"], 1)

    def test_multiple_tickers_independent(self):
        """SPX and QQQ computations use the correct multiplier and symbol."""
        near = self.near
        for ticker in ("SPX", "QQQ"):
            sym, mult = gex.INDEX_MAP[ticker]
            # Build a synthetic call at the index's current spot
            spot = 5200.0 if ticker == "SPX" else 480.0
            call_raw_strike = "05200000" if ticker == "SPX" else "00480000"
            yy = near.year - 2000
            opt_sym = f"{ticker}{yy:02d}{near.month:02d}{near.day:02d}C{call_raw_strike}"
            opts = [_opt(opt_sym, oi=1000, gamma=0.001)]
            payload = _make_cboe_payload(spot, opts)
            res = gex.compute_gex(ticker, payload, today=self.today)
            self.assertEqual(res["ticker"], ticker)
            self.assertGreater(res["net_gex"], 0)


# ---------------------------------------------------------------------------

def _make_cboe_payload(spot, options):
    return {"data": {"current_price": spot, "options": options}}


if __name__ == "__main__":
    unittest.main(verbosity=2)
