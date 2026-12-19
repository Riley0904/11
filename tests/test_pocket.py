"""Pocket take-profit rules."""

from src.engine import pocket_take_price


CFG = {
    "strategy": {
        "pocket_min_bps": 50.0,
        "pocket_lift_atr": 0.5,
        "pocket_floor_atr": 1.0,
    }
}


def test_short_uses_nearest_lower_low():
    # entry 100, ATR 2. lows below entry: 99.2 and 98.0 -> lip 99.2, dist 0.8
    # 0.8 >= 0.5 and 0.8 >= 0.5*ATR=1.0? 0.8 < 1.0 so lift to max(2.0, 0.5)=2.0
    window = [(101.0, 99.2), (100.5, 98.0), (100.2, 99.6)]
    take = pocket_take_price(-1, 100.0, 2.0, window, CFG)
    assert abs(take - 98.0) < 1e-9


def test_short_keeps_wide_pocket():
    # nearest lower low is 98.8, dist 1.2; 1.2 >= 0.5 and 1.2 >= 0.5*ATR=1.0, keep 98.8
    window = [(101.0, 98.5), (100.4, 98.8)]
    take = pocket_take_price(-1, 100.0, 2.0, window, CFG)
    assert abs(take - 98.8) < 1e-9


def test_short_no_lower_low_uses_one_atr():
    window = [(101.0, 100.1), (100.8, 100.2)]
    take = pocket_take_price(-1, 100.0, 2.0, window, CFG)
    assert abs(take - 98.0) < 1e-9


def test_long_symmetric():
    window = [(101.5, 99.0), (102.0, 99.5)]
    # nearest high above 100 is 101.5, dist 1.5 >= 0.5 and >= 1.0, keep
    take = pocket_take_price(1, 100.0, 2.0, window, CFG)
    assert abs(take - 101.5) < 1e-9


if __name__ == "__main__":
    test_short_uses_nearest_lower_low()
    test_short_keeps_wide_pocket()
    test_short_no_lower_low_uses_one_atr()
    test_long_symmetric()
    print("ok")
