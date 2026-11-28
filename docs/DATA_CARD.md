# Data card

Each row is one 60-second load cycle from a ZeMA test rig with working and cooling-filtration circuits coupled through a reservoir. The UCI distribution has 2,205 rows and 17 channels. The archive includes a five-column profile with four component conditions and a stability flag. Stable is encoded as 0. The status flag is used for case context and offline subgroup analysis. [UCI data record and documentation](https://doi.org/10.24432/C5CW21)

| Group | Channels | Sampling rate |
| --- | --- | --- |
| Pressure | PS1–PS6 | 100 Hz |
| Flow and power | FS1, FS2, EPS1 | 10 Hz for flow, 100 Hz for power |
| Temperature | TS1–TS4 | 1 Hz |
| Vibration | VS1 | 1 Hz |
| Derived values | CE, CP, SE | 1 Hz |

The derived signals are validated at ingestion and excluded from modeling. Physical channels contribute their own statistical summaries. Frequency features use a Hann-windowed spectrum at 10 or 100 Hz. The raw cycle values stay immutable. Missing values introduced by simulation are represented as missing feature slots and imputed by training-fitted medians.

Pinned ZIP SHA-256 is `24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2`. ZIP and API indices are 0 based internally. The interface displays human-facing cycle numbers beginning at 1. Telemetry previews decimate stored values for transport. Feature extraction and corruption evaluation use full-rate samples.

The distribution came from one test rig with imposed conditions. The archive supplies ordered rows and lacks verified machine or session identifiers. The data cannot establish future failure timing. See [data attribution](../DATA_LICENSE.md) and [protocol](EXPERIMENTAL_PROTOCOL.md).
