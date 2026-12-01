# Resolving sub-hourly irradiance windows for photovoltaic infrared inspection

This repository contains the experiment code for the manuscript. It covers the same-source hourly and continuous-window comparisons, the pairing of ERA5 hourly irradiance with measured array-plane observations, and the calibrated minute-by-minute decision replay.

## Setup

Use Python 3.9.20 and the package versions listed in `requirements.txt`. CPU execution can use the released checkpoints. Original GRU training used PyTorch 2.7.1 with CUDA 12.8.

```sh
python -m venv .venv
# Activate .venv using your shell.
python -m pip install -r requirements.txt
python -B P07/A_radiation/test_mechanism.py
python -B P07/A_radiation/test_online.py
```

The software tests use synthetic inputs. The measured-window witness test runs after the physical comparison creates its inputs.

## Reproduce the main analysis

```sh
python -B fetch_inputs.py
python -B reproduce.py
```

The first command retrieves the exact archive objects through their providers. It checks the size and SHA-256 of each object. See the [input manifest](data_sources/inputs.csv) and [data sources](data_sources/README.md). An archive object that changes upstream must be recovered in its original form to reproduce the manuscript's sample.

The second command rebuilds minute observations, compares the hourly proxy with continuous windows, pairs product and station data, and scores the fixed models and decision policies at 0-, 2-, and 5-minute observation latency. Results are written to `outputs/P07/A/`. Add `--physical-only` for the physical and timing analyses alone. Add `--train` to refit the logistic regression, LightGBM and duration GRUs under the original training and calibration roles. Refitted models and replay results go to `outputs/P07/A/retrained/`. Hardware and library versions may affect retraining. The fixed checkpoint replay reproduces the reported comparisons.

## Manuscript to code

| Analysis | Entry point | Key outputs |
|---|---|---|
| BSRN, SURFRAD, and PVDAQ preparation | `P06/radiation/prepare.py`, `P07/A_radiation/prepare_minutes.py` | Role-specific minute tables and source coverage |
| Hourly threshold, scheduled and movable starts (main 600 W/m² and 15 min) | `P07/A_radiation/windows.py` | `mechanism_windows.csv`, `window_delay.csv` |
| ERA5, measured array POA and provider UTC check | `P07/A_radiation/bridge.py`, `P07/A_radiation/clock_probe.py` | `bridge_summary.csv`, `bridge_clock_common.csv`, `clock_probe_pvdaq.json` |
| Prediction, calibration, and hourly decisions | `P07/A_radiation/online_data.py`, `online_models.py`, `online.py` | `prediction_metrics.csv`, `online_decisions.csv`, `online_population.csv` |
| Paired day-block intervals | `P07/A_radiation/online_audit.py` | `online_day_intervals.csv` |

As reference checks, the measured Golden POA series yields **423 complete daylight hours**, including **165** with a qualifying hourly mean. Moving the start recovers **38 of 45** initially failed windows in those mean-qualified hours. At the 10% calibration risk target for 15-minute jobs, the frozen LightGBM policy yields **8 false starts in 226 attempts** at Desert Rock and **15 in 65** at Penn State.

A research inference entry point is available through `P07/A_radiation/window_cli.py`. Run it with `--help` to see the command options. It accepts timestamped, previously completed minute observations and applies the fixed experimental threshold to measured GHI. Its output is an inspection-window recommendation subject to field verification.

The **data** retain the terms of their providers. The model weights included here are the checkpoints needed to replay the manuscript comparison and its frozen hierarchical comparator.
