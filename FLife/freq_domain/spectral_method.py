import numpy as np
from scipy.integrate import quad

from .mean_stress import mean_stress_factor


class SpectralMethod(object):
    """Base class of the frequency-domain (spectral) fatigue-life methods.

    Every spectral method follows the same three steps [1, 2]:

    1. the load: the one-sided PSD :math:`G(f)` of a stationary Gaussian
       zero-mean process, given by a :class:`FLife.SpectralData` instance, with
       its spectral moments :math:`m_i = \\int f^i\\,G(f)\\,\\mathrm{d}f` and
       bandwidth parameters;
    2. the method: the probability density :math:`p(s)` of the cycle
       amplitudes :math:`s` and the rate of cycles :math:`\\nu`, which is where
       the methods differ;
    3. the material: the S-N curve :math:`N\\,s^k = C` and the Palmgren-Miner
       rule, which give the damage intensity

       .. math:: d = \\frac{\\nu}{C}\\int_0^\\infty s^k\\,p(s)\\,\\mathrm{d}s

       and the fatigue life :math:`T = 1/d`. A constant mean stress, given with
       the load, is included here as a factor on the damage if
       `mean_stress_correction` is selected in :meth:`get_life`, see
       :func:`FLife.mean_stress_factor`. The PSD, its moments and
       :math:`p(s)` stay those of the zero-mean process.

    A subclass implements :meth:`get_life` and, where the method defines one,
    :meth:`get_PDF`. Only methods that split the PSD into bands take a
    `PSD_splitting` argument; they store it with :meth:`_set_PSD_splitting`.

    References
    ----------
    [1] Janko Slavič, Matjaž Mršnik, Martin Česnik, Jaka Javh, Miha Boltežar.
        Vibration Fatigue by Spectral Methods, From Structural Dynamics to Fatigue
        Damage – Theory and Experiments, ISBN: 9780128221907, Elsevier, 2020.
    [2] Aleš Zorman and Janko Slavič and Miha Boltežar.
        Vibration fatigue by spectral methods—A review with open-source support,
        Mechanical Systems and Signal Processing, 2023,
        https://doi.org/10.1016/j.ymssp.2023.110149
    """
    def __init__(self, spectral_data):
        """Get needed values from reference object.

        :param spectral_data: Instance of class SpectralData
        """
        self.spectral_data = spectral_data

    def _set_PSD_splitting(self, PSD_splitting):
        """Store the PSD splitting of a method that splits the PSD into bands.

        :param PSD_splitting: tuple or None
            See the subclass; `None` uses the splitting of the
            :class:`FLife.SpectralData` instance.
        """
        self.PSD_splitting = PSD_splitting
        self.band_stop_indexes = self.spectral_data._get_band_stop_frequency(self.PSD_splitting)

    def get_PDF(self, s):
        """Returns cycle PDF (Probability Density Function) as a function of stress s.

        Not every method defines a cycle PDF; those that do not raise
        `NotImplementedError`.

        :param s: numpy.ndarray
            Stress vector.
        """
        raise NotImplementedError(f'Function <get_PDF> is not available for class {self.__class__.__name__:s}.')

    def get_life(self, C, k,
                 mean_stress_correction=None, Su=None, sigma_f=None):
        """Calculate fatigue life with S-N curve parameters C, k.

        :param C: [int,float]
            S-N curve intercept [MPa**k].
        :param k: [int,float]
            S-N curve inverse slope [/].
        :param mean_stress_correction: str, optional
            Correction for the mean stress given in :class:`FLife.SpectralData`:
            'Goodman', 'Gerber' or 'Morrow', see :func:`FLife.mean_stress_factor`.
            Defaults to None (life for zero mean stress).
        :param Su: [int,float], optional
            Ultimate tensile strength [MPa], required by 'Goodman' and 'Gerber'.
        :param sigma_f: [int,float], optional
            Fatigue strength coefficient [MPa], required by 'Morrow'.
        :return:
            Estimated fatigue life in seconds.
        :rtype: float
        """
        raise NotImplementedError(f'Function <get_life> is not implemented for class {self.__class__.__name__:s}.')

    def _correct_mean_stress(self, T, k, correction, Su, sigma_f):
        """Fatigue life corrected for the mean stress of the spectral data.

        With the PSD of the equivalent zero-mean process,
        :math:`G_T = K(\\sigma_m)^2\\,G`, every cycle amplitude is multiplied by
        :math:`K` and the damage under :math:`N\\,s^k = C` by :math:`K^k`,
        see :func:`FLife.mean_stress_factor`.

        :param T: float
            Fatigue life for zero mean stress.
        :param k: [int,float]
            S-N curve inverse slope [/].
        :param correction: str or None
            'Goodman', 'Gerber', 'Morrow', or None for no correction.
        :param Su: [int,float] or None
            Ultimate tensile strength [MPa].
        :param sigma_f: [int,float] or None
            Fatigue strength coefficient [MPa].
        :return: :math:`T/K^k`, or `T` if `correction` is None.
        :rtype: float
        """
        if correction is None:
            if Su is not None or sigma_f is not None:
                raise ValueError('Parameters `Su` and `sigma_f` require `mean_stress_correction` '
                                 "('Goodman', 'Gerber' or 'Morrow').")
            return T
        if self.spectral_data.mean_stress is None:
            raise ValueError('Parameter `mean_stress_correction` requires `mean_stress` in `SpectralData`.')
        return T / mean_stress_factor(self.spectral_data.mean_stress, correction, Su=Su, sigma_f=sigma_f)**k

    def _damage_intensity_from_PDF(self, C, k, rate, pdf=None):
        """Damage intensity :math:`d = \\nu/C\\int_0^\\infty s^k p(s)\\,\\mathrm{d}s`.

        :param C: [int,float]
            S-N curve intercept [MPa**k].
        :param k: [int,float]
            S-N curve inverse slope [/].
        :param rate: float
            Rate of cycles :math:`\\nu` [Hz].
        :param pdf: callable, optional
            Cycle PDF :math:`p(s)`; defaults to :meth:`get_PDF`.
        :return: Damage intensity [1/s].
        :rtype: float
        """
        if pdf is None:
            pdf = self.get_PDF
        return rate / C * quad(lambda s: s**k * pdf(s), a=0, b=np.inf)[0]
