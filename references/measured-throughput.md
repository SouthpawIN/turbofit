# Measured throughput (this machine)

Numbers below came from real runs on `omarchy` (RTX 3090 ×2, 377 G RAM) with output files
kept as evidence. Anything not listed here is unmeasured — see `benchmark-leaderboard.md`,
where every tier still reads `TPS: pending`.

## Qwen3.8-Flash-Next IQ2_XS (strata, GPU 0)

Model: `Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-0000{1,2}-of-00002.gguf`, `--ple-gguf`, `--kv int8`,
`--spec 4 --spec-minp 0.5`, `--resident-experts`, `-gc 32768`.

| Run | Completion tokens | Wall | tok/s |
| --- | --- | --- | --- |
| 1 | 400 | 50.79 s | 7.9 |
| 2 | 400 | 46.75 s | 8.6 |
| 3 | 400 | 19.48 s | 20.5 |
| 4 | 123 | 17.03 s | 7.2 |

Range 7.2–20.5 tok/s, median 8.6, mean 11.0.

**The GPU is not the idle party.** Sampling `nvidia-smi` every second *during* decode gave
97–100% utilization with 23,545 MiB resident on GPU 0. A single instantaneous reading taken
while the engine was between requests reports ~13% and is meaningless — sustained sampling
during a live generation is the only valid measurement.

The 2.5× spread between runs (7.9 vs 20.5 on identical prompts of identical length) is
unexplained. Candidate causes worth testing, none confirmed:

- speculative-decoding acceptance rate varying with the sampled text (`--spec-minp 0.5`)
- expert-cache behaviour on the 2-bit MoE, where the hot working set may or may not fit
  alongside the 23.5 GiB of resident weights
- back-to-back runs competing with each other; run 3 was the only one started cold

Until that spread is characterised, these figures should be quoted as a range, never as
"8 tok/s" or "20 tok/s".

## Soprano 1.1 80M TTS (audio.cpp, GPU 1)

| Variant | Audio produced | Wall | Realtime factor | Source |
| --- | --- | --- | --- | --- |
| Q8_0 | 6.464 s | 0.390 s | 16.6× | `audiocpp_cli --metrics`, `rtf=0.0603` |
| Q8_0 | 4.672 s | 0.371 s | 12.6× | independent build verification |
| Q8_0 (server) | 3.200 s | 0.433 s | 7.4× | `X-AudioCPP-RTF: 0.135302` |
| BF16 | 3.776 s | 2.470 s | 1.5× | Hermes `text_to_speech` wall time |

Q8_0 is the variant to ship: it is ~11× faster than BF16 in wall time with no audible
difference. All outputs verified as real speech via `ffprobe` (pcm_s16le, 32 kHz, mono) and
`volumedetect` (mean ≈ −23.6 dB, peak ≈ −5.5 dB), not silence.

## Method

Benchmarks are claimed only when three things exist: the output artifact (WAV/JSON), the
engine's own counters (`usage.completion_tokens`, `rtf`), and a wall clock measured outside
the engine. Prompt length is held constant per comparison, and generation length is at least
400 tokens so first-token latency stops dominating the average.
