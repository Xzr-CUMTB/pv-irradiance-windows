# Public experiment inputs

The [manifest](inputs.csv) records provider URLs, local paths, byte counts and SHA-256 for the exact public objects read by the paper experiments. The download command recreates the local cache. The repository contains the software, role assignments and model artifacts.

| Source | Material used in the paper |
|---|---|
| [BSRN Xianghe, PANGAEA](https://doi.org/10.1594/PANGAEA.931828) | Registered training, calibration and evaluation months of minute global, direct and diffuse irradiance. |
| [BSRN Tateno, PANGAEA](https://doi.org/10.1594/PANGAEA.968727) | Registered 2014 minute irradiance for external evaluation. |
| [NOAA SURFRAD](https://gml.noaa.gov/grad/surfrad/) | Registered 2022 daily minute archive files at Desert Rock and Penn State. |
| [PVDAQ OEDI](https://doi.org/10.25984/1846021) | System 4 daily measured POA channel 313, public mount metadata, and the provider's 8 July 2021 dual-clock file. |
| [ERA5 via Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) | Hourly GHI, DNI and DHI at the nearest product grid cells for the measured-irradiance comparisons. |

BSRN terms apply to the PANGAEA records. Consult each provider's terms for use and attribution. The minute tables and hourly bridge use UTC keys. Station-local time defines the replay hours. The primary PVDAQ alignment uses America/Denver and the fixed-MST and provider-UTC comparisons retain their distinct sample definitions.
