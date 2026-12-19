# KeyVeil — Phase 0 experiment

KeyVeil is an offline experiment for replacing typing sounds in streamer VODs. It detects transient events, attenuates the original sound around them, and adds seeded synthetic taps. The `add` mode leaves the original sound in place and adds taps as a comparison. Work on a copy and listen to the result before publishing.

This is not a security or privacy guarantee. Event timing remains audible, and screen content may reveal what was typed. Detection can miss keyboard sounds or affect speech, game effects, and other transients; replacement can damage overlapping audio. Waveform changes do not demonstrate that typed content cannot be inferred. Real-world listening and privacy evaluation are still needed.

## Install

Use Python 3.10 or later in a virtual environment. From a checkout of this repository, run

```sh
python -m pip install .
```

## Review missed sounds (Phase 0.6)

Record A–F once each using the [recorder](recorder/README.md). Optionally append G (held presses), H (three intensity blocks) and I (new speech with typing) as additional session directories before `--out`. Keep the output private. The review page embeds original audio.

```sh
python -m keyveil.audit local-data/A local-data/B local-data/C local-data/D local-data/E local-data/F --out local-data/audit1
python -m keyveil.review06 local-data/audit1
```

Open `local-data/audit1/index.html` to listen around missed presses and releases. A–F use leave-one-session-out evaluation. The fixed Phase 0.3 model uses only A–F for training when evaluating G–I. Compare raw and offset-adjusted timing scores separately. Nearby speech, adjacent events and background noise can contribute to a peak. A timing match alone cannot establish which sound produced it.

## Evaluate transient detectors (Phase 0.5)

Use one session per scenario with the same files as Phase 0.3. Each detector trains on the five other sessions. All renders use the 97% peak blend. Keep the output private.

```sh
python -m keyveil.evaluate05 local-data/A local-data/B local-data/C local-data/D local-data/E local-data/F --out local-data/eval1 --models original contextual dense fusion
python -m keyveil.listen local-data/eval1/contextual
```

The original detector is the Phase 0.3 model. Contextual adds local spectral and activity features. Dense uses more candidates and augmented training audio. Fusion tests agreement between the detectors during typing runs.

In `metrics.json`, compare pooled press and release matches within ±20 ms for A–D, then check E and F separately for false alarms. The candidate ceiling counts possible matches before rejection and can include coincidental peaks. A false alarm within 20 ms of a matched prediction is a possible duplicate. Outside-window RMS measures changes more than 25 ms from any label. It cannot isolate speech quality.

## Compare attenuation strengths (Phase 0.4)

Use the same six session directories as in Phase 0.3. Keep the output private because the listening page embeds the original recordings.

```sh
python -m keyveil.sweep local-data/A local-data/B local-data/C local-data/D local-data/E local-data/F --out local-data/sweep1
python -m keyveil.blind local-data/sweep1
```

Open `local-data/sweep1/index.html` and compare speech and tap quality before revealing the settings. The five peak low-pass blends (0%, 50%, 80%, 97%, 100%) share the same predicted events and synthetic taps. Even 0% adds taps. High-band energy changes are measured before adding taps. Spectral similarity and audio differences outside labeled windows cannot establish how much typed information remains.

## Compare press and release replacement (Phase 0.3)

Use one recorder directory per scenario with `capture.wav`, `capture.json` and `analysis.json` in each. From the checkout, run

```sh
python -m keyveil.experiment local-data/A local-data/B local-data/C local-data/D local-data/E local-data/F --out local-data/run1
python tools/summarize_experiment.py local-data/run1
python -m keyveil.listen local-data/run1
```

Open `local-data/run1/index.html` locally. It embeds all original and processed audio. Each fold trains on the other five recordings. The comparison matches both presses and releases within ±20 ms. Coverage counts either predicted class, while the confusion table checks which class was predicted. The high-band metric measures energy above 1.8 kHz before adding taps. It cannot establish privacy or speech quality.

## Record and review a session (Phase 0.2)

The [private recorder](docs/serve.md) collects microphone audio plus separate press and release timestamps. Select slow, normal or fast typing (A–C), typing while speaking (D), speech alone (E), or other noise (F). Use non-sensitive material. Timing and audio can reveal private information even without key names.

After a microphone recording, inspect the four detectors and play short excerpts around false positives, missed presses and possible release sounds. Release candidates remain false positives in the press score. The browser uses the current recording for playback. Stored sessions are not served over HTTP.

To repeat the timing analysis locally, run `python -m keyveil.session capture.wav capture.json`. A delay estimated from the evaluated recording is exploratory. Use the fixed-offset benchmark below for independent comparisons.

## Compare onset detectors (Phase 0.1)

Run the same audio through the existing DSP, spectral flux, an adaptive energy threshold and a small neural network trained on synthetic clicks. The comparison does not change the default recording processor.

```sh
python -m keyveil.detectors local-data/demo
python -m keyveil.benchmark local-data/demo/capture.wav --truth local-data/demo/capture.json --out local-data/report
```

Open `local-data/report/index.html` locally. Choose new directories for each run. Omit `--truth` for unlabelled WAV recordings. Counts alone cannot establish accuracy. The HTML contains audio and should stay private.

Browser keydown timestamps can precede or follow recorded sounds. Estimate the difference on a separate session. Use a positive offset when the sound arrives later. `--offset-ms N` (default `0`) adds N ms to each keydown timestamp in both sessions. The report preserves the original labels and records the offset. Shifted events must stay inside the recording. For a control with no key presses, the report shows the false-positive count and rate per minute.

An optional fifth detector, `calibrated`, learns from a separate labelled session. Pass both files; the session must differ from the input, and the same or an identical copy of the audio is rejected:

```sh
python -m keyveil.benchmark local-data/eval/capture.wav --truth local-data/eval/capture.json --offset-ms 45 \
  --calibration-wav local-data/cal/capture.wav --calibration-truth local-data/cal/capture.json --out local-data/report2
```

It calls `keyveil.calibrated.detect_calibrated(audio, sr, calibration_audio, calibration_sr, calibration_events_s)`, which returns sorted seconds. Audio is normalized float32 `(frames, channels)` and the offset-shifted events are passed already aligned. The module is imported only when calibration is requested; the four default detectors are unchanged.

To collect a labelled session, run `python -m http.server 8765 --bind 127.0.0.1 --directory recorder` and open [the recorder](http://127.0.0.1:8765/). Use non-sensitive input. Browser keydown times approximate acoustic onsets and may include device latency. Keep the exported WAV and JSON together under `local-data/` and substitute their paths above.

For a microphone on another computer, follow the [private recording server guide](docs/serve.md). The server page announces automatic saving before capture. Microphone recordings and timing labels are uploaded to your configured host when recording ends. The static recorder keeps its original download-only behavior.

## Process a recording

```sh
python -m keyveil input.wav output.wav --seed 0
python -m keyveil input.mp4 output.mp4 --mode replace --seed 0
python -m keyveil input.wav additive.wav --mode add --seed 0
```

`replace` is the default. WAV to WAV and MP4 to MP4 are supported; processing uses the first audio track, which must be mono or stereo. MP4 output copies the video stream and contains one processed audio track. Existing output files are not overwritten. Keep the original for comparison.

For an iPhone Voice Memo, export M4A and process it directly:

```sh
python -m keyveil input.m4a output.wav
```

## Synthetic example

The generator requires NumPy and SciPy and can run independently of the package. Choose a new or empty output directory:

```sh
python demo.py /tmp/keyveil-demo
```

After installing KeyVeil, generate a fresh example and run both CLI modes with the same seed:

```sh
python demo.py /tmp/keyveil-comparison --compare
```

The demo reports RMS waveform change in known synthetic click windows and in the remaining background. These are signal measurements, not a privacy score; they do not assess detection accuracy or protection against inference.

## Research context

[Anand and Saxena](https://fc16.ifca.ai/preproceedings/21_Anand.pdf) studied active masking with sounds including fake keystrokes. [Earlier work on keyboard transient suppression](https://ieeexplore.ieee.org/document/7177995/) used a separate reference microphone. KeyVeil compares adding taps with attenuating and replacing transients in a finished mix. See the [experiment plan](https://github.com/JuheonHwang/keyveil/issues/1).

## Practical limits

WAV output uses 32-bit floating-point samples. Allow space for two temporary copies of the decoded audio plus the export. Processing in blocks can affect detection near boundaries. MP4 exports omit subtitles, chapters and other audio tracks. Review a short excerpt first, especially if the microphone and game audio are on separate tracks.

To run the integration tests, install with `python -m pip install '.[test]'` and run `python -m pytest -q`.

## License

[Apache-2.0](LICENSE)
