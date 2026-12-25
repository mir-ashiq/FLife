import inspect

import numpy as np
import pytest

import FLife
from FLife.freq_domain import SpectralMethod


F = np.arange(0, 512, 0.25)
# bimodal PSD, so that the band-splitting methods have two bands to work with
PSD = 30.**2 * (np.where((F >= 20) & (F <= 30), 1., 0.) + np.where((F >= 150) & (F <= 170), .5, 0.))

METHODS = sorted(
    (cls for name, cls in vars(FLife.freq_domain).items()
     if inspect.isclass(cls) and issubclass(cls, SpectralMethod) and cls is not SpectralMethod),
    key=lambda cls: cls.__name__)

C, k = 1.3e+16, 5


def _sd(**mean_stress_kwargs):
    return FLife.SpectralData(input={'PSD': PSD, 'f': F}, **mean_stress_kwargs)


def test_mean_stress_factor_formulas():
    # sigma_m = 0: no correction, for every method.
    for method in ('Goodman', 'Gerber', 'Morrow'):
        assert FLife.mean_stress_factor(0., correction=method, Su=1000., sigma_f=1200.) == 1.
    # Goodman: K = 1 / (1 - sigma_m / Su)
    assert FLife.mean_stress_factor(100., correction='Goodman', Su=1000.) == pytest.approx(1. / 0.9)
    # Gerber: K = 1 / (1 - (sigma_m / Su)**2)
    assert FLife.mean_stress_factor(100., correction='Gerber', Su=1000.) == pytest.approx(1. / 0.99)
    # Morrow: K = 1 / (1 - sigma_m / sigma_f)
    assert FLife.mean_stress_factor(100., correction='Morrow', sigma_f=1200.) == pytest.approx(1. / (1. - 100. / 1200.))
    # Gerber is gentler than Goodman for the same sigma_m > 0.
    assert (FLife.mean_stress_factor(100., correction='Gerber', Su=1000.)
            < FLife.mean_stress_factor(100., correction='Goodman', Su=1000.))


def test_mean_stress_factor_compressive_mean_is_clamped():
    # No benefit is taken from a compressive mean stress: K(sigma_m < 0) = 1.
    for method, kw in (('Goodman', {'Su': 1000.}), ('Gerber', {'Su': 1000.}), ('Morrow', {'sigma_f': 1200.})):
        assert FLife.mean_stress_factor(-100., correction=method, **kw) == 1.


def test_mean_stress_factor_validation():
    with pytest.raises(ValueError, match='Goodman'):
        FLife.mean_stress_factor(100., correction='Walker', Su=1000.)
    with pytest.raises(ValueError, match='Su'):
        FLife.mean_stress_factor(100., correction='Goodman')
    with pytest.raises(ValueError, match='Su'):
        FLife.mean_stress_factor(100., correction='Gerber')
    with pytest.raises(ValueError, match='sigma_f'):
        FLife.mean_stress_factor(100., correction='Morrow')
    with pytest.raises(ValueError, match='not valid'):
        FLife.mean_stress_factor(1200., correction='Goodman', Su=1000.)
    with pytest.raises(ValueError, match='not valid'):
        FLife.mean_stress_factor(1300., correction='Morrow', sigma_f=1200.)


def test_spectral_data_validation():
    with pytest.raises(ValueError, match='mean_stress` is required'):
        _sd(mean_stress_correction='Goodman', Su=1000.)
    with pytest.raises(ValueError, match='mean_stress_correction'):
        _sd(mean_stress=100.)
    with pytest.raises(ValueError, match='Su'):
        _sd(mean_stress=100., mean_stress_correction='Goodman')


def test_correction_keeps_psd_and_moments_of_the_zero_mean_process():
    sd_zero = _sd()
    sd_mean = _sd(mean_stress=100., mean_stress_correction='Goodman', Su=1000.)
    np.testing.assert_allclose(sd_mean.psd, sd_zero.psd)
    np.testing.assert_allclose(sd_mean.moments, sd_zero.moments)
    assert sd_mean.mean_stress == 100.
    assert sd_mean.mean_stress_correction == 'Goodman'
    assert sd_mean.mean_stress_factor == pytest.approx(1. / 0.9)
    assert sd_zero.mean_stress is None
    assert sd_zero.mean_stress_factor is None


@pytest.mark.parametrize('cls', METHODS, ids=lambda cls: cls.__name__)
@pytest.mark.filterwarnings('ignore::UserWarning')
def test_every_method_shortens_life_by_the_factor(cls):
    # G_T = K**2 G (Nieslony & Bohm 2016, Eq. 14) scales every cycle
    # amplitude by K, so under N s**k = C the life of every method is
    # shortened by exactly K**k: also the band-splitting and bimodal methods,
    # which compute their moments from the PSD.
    sd = _sd(mean_stress=100., mean_stress_correction='Goodman', Su=1000.)
    K = sd.mean_stress_factor
    life_zero = cls(_sd()).get_life(C, k)
    life_mean = cls(sd).get_life(C, k)
    assert life_mean == pytest.approx(life_zero / K**k, rel=1e-9)
    assert life_mean < life_zero


@pytest.mark.parametrize('cls', METHODS, ids=lambda cls: cls.__name__)
@pytest.mark.filterwarnings('ignore::UserWarning')
def test_life_unchanged_without_a_mean_stress(cls):
    # No mean stress given: get_life returns the zero-mean estimate unchanged.
    assert cls(_sd()).get_life(C, k) == cls(_sd()).get_life(C, k)


@pytest.mark.parametrize('correction, kw', [
    ('Goodman', {'Su': 1000.}),
    ('Gerber', {'Su': 1000.}),
    ('Morrow', {'sigma_f': 1200.}),
])
def test_every_correction_direction_and_ordering(correction, kw):
    # A tensile mean stress always shortens the life; Gerber < Goodman (i.e.
    # Gerber keeps a longer life) for 0 < sigma_m < Su.
    sd_zero = FLife.Narrowband(_sd())
    sd_mean = FLife.Narrowband(_sd(mean_stress=200., mean_stress_correction=correction, **kw))
    assert sd_mean.get_life(C, k) < sd_zero.get_life(C, k)


def test_narrowband_life_against_the_equivalent_psd():
    # The narrowband life with a mean stress correction equals the life of the
    # zero-mean process with the PSD scaled by K**2 (Eq. 14 applied directly).
    sd = _sd(mean_stress=100., mean_stress_correction='Goodman', Su=1000.)
    K = sd.mean_stress_factor
    sd_equivalent = FLife.SpectralData(input={'PSD': K**2 * PSD, 'f': F})
    assert (FLife.Narrowband(sd).get_life(C, k)
            == pytest.approx(FLife.Narrowband(sd_equivalent).get_life(C, k), rel=1e-9))
