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

CORRECTIONS = [('Goodman', {'Su': 1000.}), ('Gerber', {'Su': 1000.}), ('Morrow', {'sigma_f': 1200.})]

C, k = 1.3e+16, 5


def _sd(scale=1., **kwargs):
    return FLife.SpectralData(input={'PSD': scale * PSD, 'f': F}, **kwargs)


def test_factor_formulas():
    assert FLife.mean_stress_factor(100., 'Goodman', Su=1000.) == pytest.approx(1. / 0.9)
    assert FLife.mean_stress_factor(100., 'Gerber', Su=1000.) == pytest.approx(1. / 0.99)
    assert FLife.mean_stress_factor(100., 'Morrow', sigma_f=1200.) == pytest.approx(12. / 11.)


@pytest.mark.parametrize('correction, material', CORRECTIONS)
def test_zero_and_compressive_mean_give_no_correction(correction, material):
    # The effect of a compressive mean is not applied: beneficial for Goodman
    # and Morrow, harmful for the symmetric Gerber formula.
    assert FLife.mean_stress_factor(0., correction, **material) == 1.
    assert FLife.mean_stress_factor(-100., correction, **material) == 1.


@pytest.mark.parametrize('correction, material, unused', [
    ('Goodman', {'Su': 1000.}, 'sigma_f'), ('Gerber', {'Su': 1000.}, 'sigma_f'), ('Morrow', {'sigma_f': 1200.}, 'Su')])
def test_factor_rejects_an_unused_material_parameter(correction, material, unused):
    with pytest.raises(ValueError, match=f'does not use `{unused}`'):
        FLife.mean_stress_factor(100., correction, **material, **{unused: 1000.})
    with pytest.raises(ValueError, match=f'does not use `{unused}`'):
        FLife.Dirlik(_sd(mean_stress=100.)).get_life(C, k, mean_stress_correction=correction,
                                                    **material, **{unused: 1000.})


@pytest.mark.parametrize('mean_stress', [-100., 0., 100.])
@pytest.mark.parametrize('correction, name', [('Goodman', 'Su'), ('Gerber', 'Su'), ('Morrow', 'sigma_f')])
def test_factor_requires_its_material_parameter(correction, name, mean_stress):
    with pytest.raises(ValueError, match=f'positive `{name}`'):
        FLife.mean_stress_factor(mean_stress, correction)
    with pytest.raises(ValueError, match=f'positive `{name}`'):
        FLife.mean_stress_factor(mean_stress, correction, **{name: 0.})


def test_factor_validity_range():
    with pytest.raises(ValueError, match='Goodman'):
        FLife.mean_stress_factor(100., 'Walker', Su=1000.)
    for correction, material in CORRECTIONS:
        strength, = material.values()
        for mean_stress in (strength, 1.1 * strength, np.nan):
            with pytest.raises(ValueError, match='not valid'):
                FLife.mean_stress_factor(mean_stress, correction, **material)


def test_mean_stress_does_not_change_the_spectral_data():
    sd = _sd(mean_stress=100)
    assert sd.mean_stress == 100.
    assert _sd().mean_stress is None
    np.testing.assert_array_equal(sd.psd, _sd().psd)
    np.testing.assert_array_equal(sd.moments, _sd().moments)


@pytest.mark.filterwarnings('ignore::UserWarning')
@pytest.mark.parametrize('correction, material', CORRECTIONS)
@pytest.mark.parametrize('cls', METHODS, ids=lambda cls: cls.__name__)
def test_correction_equals_the_life_from_the_scaled_psd(cls, correction, material):
    # Niesłony and Böhm (2016), Eq. 14: the equivalent zero-mean process has
    # the PSD K**2 G. The right-hand side does not use the correction.
    K = FLife.mean_stress_factor(100., correction, **material)
    life = cls(_sd(mean_stress=100.)).get_life(C, k, mean_stress_correction=correction, **material)
    assert life == pytest.approx(cls(_sd(K**2)).get_life(C, k), rel=1e-9)
    assert life < cls(_sd()).get_life(C, k)


@pytest.mark.parametrize('cls, options', [
    (FLife.Narrowband, {'integrate_pdf': True}),
    (FLife.Dirlik, {'integrate_pdf': True}),
    (FLife.TovoBenasciutti, {'method': 'method 1'}),
    (FLife.ZhaoBaker, {'method': 'method 2', 'integrate_pdf': True}),
    (FLife.JiaoMoan, {'approximation': True}),
    (FLife.GaoMoan, {'bandwidth': 'zero'})])
def test_correction_with_the_options_of_a_method(cls, options):
    K = FLife.mean_stress_factor(100., 'Goodman', Su=1000.)
    life = cls(_sd(mean_stress=100.)).get_life(C, 3, mean_stress_correction='Goodman', Su=1000., **options)
    assert life == pytest.approx(cls(_sd(K**2)).get_life(C, 3, **options), rel=1e-6)


@pytest.mark.filterwarnings('ignore::UserWarning')
@pytest.mark.parametrize('cls', METHODS, ids=lambda cls: cls.__name__)
def test_no_correction_unless_selected(cls):
    assert cls(_sd(mean_stress=100.)).get_life(C, k) == cls(_sd()).get_life(C, k)


@pytest.mark.filterwarnings('ignore::UserWarning')
@pytest.mark.parametrize('cls', METHODS, ids=lambda cls: cls.__name__)
def test_incomplete_correction_raises(cls):
    # A parameter that would have no effect must not be accepted silently.
    with pytest.raises(ValueError, match='requires `mean_stress`'):
        cls(_sd()).get_life(C, k, mean_stress_correction='Goodman', Su=1000.)
    for material in ({'Su': 1000.}, {'sigma_f': 1200.}):
        with pytest.raises(ValueError, match='require `mean_stress_correction`'):
            cls(_sd(mean_stress=100.)).get_life(C, k, **material)


def test_subclass_calling_super_is_corrected_once():
    class Derived(FLife.Dirlik):
        def get_life(self, C, k, **kwargs):
            return super().get_life(C, k, **kwargs)

    sd = _sd(mean_stress=100.)
    kwargs = {'mean_stress_correction': 'Goodman', 'Su': 1000.}
    assert Derived(sd).get_life(C, k, **kwargs) == FLife.Dirlik(sd).get_life(C, k, **kwargs)


@pytest.mark.parametrize('mean_stress', [np.nan, np.inf])
def test_mean_stress_must_be_finite(mean_stress):
    with pytest.raises(ValueError, match='finite'):
        _sd(mean_stress=mean_stress)


@pytest.mark.parametrize('cls', [FLife.SpectralData, FLife.EquivalentStress])
@pytest.mark.parametrize('shape', [(3, 3), (6, 6)])
def test_multiaxial_input_rejects_mean_stress(cls, shape):
    psd = np.zeros((len(F),) + shape)
    psd[:, 0, 0] = PSD
    with pytest.raises(ValueError, match='uniaxial'):
        cls(input={'PSD': psd, 'f': F}, mean_stress=100.)
    assert cls(input={'PSD': psd, 'f': F}).mean_stress is None


@pytest.mark.parametrize('algorithm', ['four-point', 'three-point'])  # fatpack, rainflow
@pytest.mark.parametrize('cls, band', [(FLife.Narrowband, (45, 55)), (FLife.Dirlik, (20, 200))],
                         ids=['narrowband', 'broadband'])
def test_correction_agrees_with_rainflow(cls, band, algorithm):
    # Time history with a nonzero mean: rainflow with a cycle-by-cycle Goodman
    # correction against the spectral method with one mean stress for all cycles.
    mean_stress, Su, std = 100., 1000., 60.
    fs, N = 1024, 2**20
    f = np.fft.rfftfreq(N, 1 / fs)
    phase = np.random.default_rng(0).uniform(0, 2*np.pi, len(f))
    x = np.fft.irfft(((f >= band[0]) & (f <= band[1])) * np.exp(1j * phase), N)
    x = mean_stress + std * x / x.std()

    sd = FLife.SpectralData(input={'time_history': x, 'dt': 1 / fs}, nperseg=8192, mean_stress=mean_stress)
    rainflow = FLife.Rainflow(sd)
    T_rainflow = rainflow.get_life(C, k, algorithm=algorithm, Su=Su)
    T_spectral = cls(sd).get_life(C, k, mean_stress_correction='Goodman', Su=Su)
    assert T_spectral == pytest.approx(T_rainflow, rel=0.1)
    # The correction is large compared to the tolerance: the zero-mean life
    # does not agree.
    assert cls(sd).get_life(C, k) > 1.4 * T_rainflow
    assert rainflow.get_life(C, k, algorithm=algorithm) > 1.4 * T_rainflow
