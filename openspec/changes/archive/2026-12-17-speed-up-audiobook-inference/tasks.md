# Tasks

## 1. Sampling Defaults

- [x] 1.1 Change the `--nfe-step` default (and helper function defaults) from `64` to `32`; verify no flag uses 32 steps and `--nfe-step 64` overrides it.

## 2. Reference Caching and Sequential Chunk Inference

- [x] 2.1 Extract run-scoped reference preparation after `preprocess_ref_audio_text` (mono, target sample rate, RMS normalization, single `mel_spec` computation) and pass it into generation instead of reloading audio per file; verify a run processes multiple files using one prepared reference mel (e.g. via a temporary call counter) and produces audio.
- [x] 2.2 Generate each chunk sequentially with a helper that reuses the prepared `cond_mel`, replicates upstream text pinyin conversion, short-chunk speed adjustment, and duration calculation, calls `model_obj.sample`, and decodes the generated mel with Vocos; verify a multi-chunk input produces waves in order with expected lengths and no trailing padding.
- [x] 2.3 Remove the experimental `--chunk-batch-size` option and batched/OOM-retry code so generation is sequential; verify `--help` has no batch option and `--chunk-batch-size` is rejected as an unknown argument.

## 3. Documentation and Integration Verification

- [x] 3.1 Update `README.md` with `--nfe-step` default 32, `64` for maximum quality, and a corrected performance note that chunks are processed sequentially (batching was not faster on RTX 4070); verify documented commands match `python main.py --help`.
- [x] 3.2 Benchmark one representative chapter at default (`--nfe-step 32`) vs `--nfe-step 64` into separate output directories, recording wall time and peak VRAM; verify default completes faster with valid non-empty WAVs.
- [x] 3.3 Run a regression check on a short input comparing output duration/order and confirming `--skip-existing` skips an existing output and Ctrl+C after a completed chunk writes a `.partial.wav`.

## Workflow follow-up

- Review the benchmark/quality results and archive the change after implementation is accepted.
