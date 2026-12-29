def mean_stress_factor(mean_stress, correction='Goodman', Su=None, sigma_f=None):
    """Factor K on the stress amplitude for a constant mean stress (uniaxial).

    The spectral methods describe a zero-mean process. A constant mean stress
    :math:`\\sigma_m` is included by replacing each amplitude
    :math:`\\sigma_a` with the equivalent fully reversed amplitude
    :math:`\\sigma_{ar} = K(\\sigma_m)\\,\\sigma_a`. The PSD of the equivalent
    zero-mean process is then ([1]_, Eq. 14)

    .. math:: G_T(f) = K(\\sigma_m)^2\\,G(f)

    with

    .. list-table::
       :header-rows: 1

       * - correction
         - :math:`K`
         - material parameter
       * - Goodman
         - :math:`(1 - \\sigma_m/S_u)^{-1}`
         - ultimate strength `Su`
       * - Gerber
         - :math:`\\bigl(1 - (\\sigma_m/S_u)^2\\bigr)^{-1}`
         - ultimate strength `Su`
       * - Morrow
         - :math:`(1 - \\sigma_m/\\sigma_f')^{-1}`
         - fatigue strength coefficient `sigma_f`

    Under the S-N curve :math:`N\\,s^k = C` the damage of every cycle is
    multiplied by :math:`K^k`, so the fatigue life of every spectral method is
    divided by :math:`K^k`. `get_life` applies the correction in this form.

    Assumptions and limitations:

    - The process is stationary and Gaussian, with a constant mean.
    - `C` and `k` are those of the S-N curve for fully reversed loading
      (R = -1), with `s` the stress amplitude.
    - A compressive mean (:math:`\\sigma_m < 0`) gives :math:`K = 1`. For
      Goodman and Morrow, its beneficial effect is conservatively neglected.
      The Gerber formula is symmetric in :math:`\\sigma_m` and would give
      :math:`K > 1`; this harmful effect is not applied.
    - One mean stress is used for all cycles. The means of individual rainflow
      cycles vary around it, which a cycle-by-cycle correction
      (:class:`FLife.Rainflow` with `Su`) includes. The difference is
      negligible for a narrowband process and grows with the bandwidth, with
      the stress level relative to `Su` and with `k`; the corrected life is
      then longer than with the cycle-by-cycle correction (non-conservative).

    :param mean_stress: float
        Constant mean stress :math:`\\sigma_m`, in the units of `Su` or
        `sigma_f`.
    :param correction: str
        'Goodman', 'Gerber' or 'Morrow'.
    :param Su: float, optional
        Ultimate tensile strength, required by Goodman and Gerber, not used by
        Morrow.
    :param sigma_f: float, optional
        Fatigue strength coefficient :math:`\\sigma_f'`, required by Morrow,
        not used by Goodman and Gerber.
    :return: :math:`K(\\sigma_m) \\geq 1`.
    :rtype: float

    Example
    -------
    >>> sd = FLife.SpectralData(input={'PSD': PSD, 'f': freq}, mean_stress=100)  # mean stress [MPa]
    >>> dirlik = FLife.Dirlik(sd)
    >>> dirlik.get_life(C, k)  # zero mean stress
    >>> dirlik.get_life(C, k, mean_stress_correction='Goodman', Su=600)

    References
    ----------
    .. [1] A. Niesłony and M. Böhm. Frequency-domain fatigue life estimation
       with mean stress correction. International Journal of Fatigue, 91,
       373-381, 2016, https://doi.org/10.1016/j.ijfatigue.2016.02.031
    """
    if correction not in ('Goodman', 'Gerber', 'Morrow'):
        raise ValueError("Mean stress correction must be 'Goodman', 'Gerber' or 'Morrow'.")
    if correction == 'Morrow':
        name, strength, unused_name, unused = 'sigma_f', sigma_f, 'Su', Su
    else:
        name, strength, unused_name, unused = 'Su', Su, 'sigma_f', sigma_f
    if unused is not None:
        raise ValueError(f'{correction} correction does not use `{unused_name}`.')
    if strength is None or not strength > 0:
        raise ValueError(f'{correction} correction requires a positive `{name}`.')
    if not mean_stress < strength:
        raise ValueError(f'{correction} correction is not valid for mean stress >= `{name}`.')

    ratio = max(mean_stress, 0.) / strength
    if correction == 'Gerber':
        ratio = ratio**2
    return 1. / (1. - ratio)
