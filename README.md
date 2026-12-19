# KeyVeil — Phase 0 experiment

KeyVeil is an offline experiment for replacing typing sounds in streamer VODs. It detects transient events, attenuates the original sound around them, and adds seeded synthetic taps. The `add` mode leaves the original sound in place and adds taps as a comparison. Work on a copy and listen to the result before publishing.

This is not a security or privacy guarantee. Event timing remains audible, and screen content may reveal what was typed. Detection can miss keyboard sounds or affect speech, game effects, and other transients; replacement can damage overlapping audio. Waveform changes do not demonstrate that typed content cannot be inferred. Real-world listening and privacy evaluation are still needed.

## Install

Use Python 3.10 or later in a virtual environment. From a checkout of this repository, run

```sh
python -m pip install .
```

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
