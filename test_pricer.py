import numpy as np
import pytest

from black_scholes import black_scholes
from pricer import price_option


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("K", [80, 100, 120])
def test_matches_black_scholes(K, kind):
    simulated = price_option(100, K, 0.05, 0.20, 1, kind)
    exact = black_scholes(100, K, 0.05, 0.20, 1, kind)
    assert abs(simulated - exact) < 0.05


def test_put_call_parity():
    call = black_scholes(100, 100, 0.05, 0.20, 1, "call")
    put = black_scholes(100, 100, 0.05, 0.20, 1, "put")
    assert call - put == pytest.approx(100 - 100 * np.exp(-0.05))


def test_wrong_kind_gives_error():
    with pytest.raises(ValueError):
        price_option(100, 100, 0.05, 0.20, 1, kind="banana")
        
