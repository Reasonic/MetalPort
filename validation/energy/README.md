# Work per watt-hour on Apple silicon

The [energy report](../../PERFORMANCE.md#energy-efficiency-on-apple-m5) measures synchronized, resident inference. The meter reads only the Mac's PSTR total power sensor through the SMC. This is an undocumented interface. [Chromium's power metrics implementation](https://chromium.googlesource.com/chromium/src/%2B/refs/tags/143.0.7473.1/components/power_metrics/smc_internal_types_mac.h) identifies the field as total system rail power in watts. It can be absent or inaccessible on other Macs. No elevated privileges or changes to power settings are required on the tested machine.

## Check the numbers without a GPU

From the repository root, use Python 3.11 or later. These checks use only the standard library and the recorded data.

```sh
python -B -m unittest discover -s validation/energy -v
```

The tests integrate [every saved trace](../../evidence/energy/samples.json) and compare with the [per-trial and pooled results](../../evidence/energy/results.json). Each sample is a pair of seconds since the start of that trial and total system watts. Repeated readings are expected. The sensor updated roughly once a second on this machine even though the polling interval was about 100 ms.

For each interval multiply its actual duration by the mean of the two endpoint readings. Sum the intervals to get joules. Pool total work, joules and elapsed time across trials before computing rates.

```text
Average watts       = joules / seconds
Joules per output   = joules / completed outputs
Outputs per Wh      = 3600 × completed outputs / joules
```

## Rerun on a Mac

Use a fresh destination for each experiment. Individual workers reuse completed results in that destination. Keep AC power, display brightness, power mode, cooling and background apps consistent. Let charging finish and keep other GPU jobs idle. The tool reads the power sensor only on demand, without administrator access. If the sensor is unavailable, stale or returns invalid samples, report the run as unavailable. Never substitute a power rating.

1. Use the environment described in the [vision replay guide](../round19/README.md). The HED and interpolation runs reuse its pinned sources and comparison packages. Cache the HED source, input and weights using the [real-model setup](../../REAL_MODELS.md). The benchmark checks the three files against [the lock](../../real.lock.json).
2. For BasicVSR++, install NumPy, OpenCV and torchvision alongside PyTorch. Use the [checkpoint fetcher](../../fetch_video.sh) and save the [REDS4 archive](https://github.com/JingyunLiang/VRT/releases/download/v0.0/testset_REDS4.tar.gz) under `.cache/reds4.tar.gz`. The benchmark checks both hashes against [the prior run](../../evidence/performance/reds4.json).
3. Run the following commands sequentially. The last command creates a new directory for the report. Weights, intermediate tensors and process logs stay local.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -B validation/energy/meter.py
python -B validation/energy/reds.py outputs/energy-replay
python -B validation/energy/resident.py outputs/energy-replay
python -B validation/energy/score.py outputs/energy-replay outputs/energy-report
```

The meter samples as a separate thread in each fresh worker. Runs with fewer than five power changes, gaps over 450 ms or duration under eight seconds fail validation. The final output of each repeated inference window is retained for verification. HED requires bitwise agreement with the first native MPS result. Interpolation requires matching input hashes, layer counts, and maximum absolute output error below 0.00001 against the first source run. Each REDS4 clip must reproduce the recorded mean PSNR within 0.001 dB. Averaging over intervals mitigates sampling noise, but does not calibrate the sensor against a wall meter.
