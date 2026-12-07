# Sugar Glider II

Sugar Glider II (SGII) is an implementation of the interpretable Faraday complexity classifier described by "Interpretable Faraday complexity classification", Alger et al. (2021)[^1].

If you use this work, please cite:

Alger, M. J., Livingston, J. D., McClure-Griffiths, N. M., Nabaglo, J. L., Wong, O. I., & Ong, C. S. (2021). Interpretable Faraday complexity classification. *Publications of the Astronomical Society of Australia*, 38, e022. doi:10.1017/pasa.2021.10

## Input format

SGII takes as input FITS tables of Q, U observations. This is consistent with the format of SPICE-RACS DR2 (Thomson et al., 2026)[^2]. The files need to have the following columns:

- frequency (Hz)
- q, u (Jy/beam)
- q_err, u_err (Jy/beam)

Extra columns are fine, but unused. SPICE-RACS also exposes the following, which we currently don't use:

- i (Jy/beam)
- i_err (Jy/beam)
- i_bkg, q_bkg, u_bkg (Jy/beam)
- weight (dimensionless)

Note that we assume shared weights across multiple spectra. This isn't a constraint of Alger et al. (2021)[^1], but does allow us to make classification much faster.

[^1]: Alger, M. J., Livingston, J. D., McClure-Griffiths, N. M., Nabaglo, J. L., Wong, O. I., & Ong, C. S. (2021). Interpretable Faraday complexity classification. *Publications of the Astronomical Society of Australia*, 38, e022. doi:10.1017/pasa.2021.10 
[^2]: Thomson, A. J. M., Galvin, T. J., Duchesne, S. W., Lenc, E., Heald, G., Hlinka, O., … West, J. L. (2026). The Rapid ASKAP Continuum Survey VII: Spectra and Polarisation in Cutouts of Extragalactic sources (SPICE-RACS) second data release – unveiling the magnetised sky. *Publications of the Astronomical Society of Australia*, 43, e089. doi:10.1017/pasa.2026.10214
