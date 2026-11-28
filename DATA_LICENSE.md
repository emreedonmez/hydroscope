# Data license and attribution

Nikolai Helwig, Eliseo Pignanelli, and Andreas Schütze (2015). *Condition monitoring of hydraulic systems* [Dataset]. UCI Machine Learning Repository. DOI [10.24432/C5CW21](https://doi.org/10.24432/C5CW21). The records were collected using a hydraulic test rig at ZeMA. UCI supplies them under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

HydroScope uses the 2018 UCI 447 ZIP distribution. The full raw archive and feature cache stay local. The repository's replay JSON contains selected cycles, decimated physical-channel signals, calculated feature summaries, simulated PS1 perturbations and model-derived outputs. The benchmark JSON contains aggregate analyses and split row indices. The source and CC BY 4.0 attribution apply to the included data and adaptations. HydroScope's original software is MIT licensed.

The related [ZeMA deposit on Zenodo](https://zenodo.org/records/1323611) lists Tizian Schneider, Steffen Klein and Manuel Bastuck. HydroScope's canonical download, data fingerprint and benchmarks refer to the UCI distribution.

## Aviation piston pump dataset

Jiming Ma (2025). *Experimental Data for Aviation Piston Pumps* [Dataset], version 1. Mendeley Data. [DOI 10.17632/xw8gjjk9km.1](https://doi.org/10.17632/xw8gjjk9km.1). License [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Associated paper by Tong Wang, Jiming Ma and Yongling Fu. [DOI 10.1016/j.dib.2025.112336](https://doi.org/10.1016/j.dib.2025.112336)

HydroScope validates the official ZIP and derives aligned five-second windows, physical sensor features and decimated waveform previews from selected recordings. V2 replay and benchmark exports include attributed adaptations and evaluation results. The raw archive is local. [Aviation data procedure and checksum](docs/CROSS_DATASET_EVALUATION.md)
