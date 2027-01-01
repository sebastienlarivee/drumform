# Adapting Drumform

## A small, runnable fine-tune

Start with a folder of isolated kicks you have permission to use. Try a consistent small kit first. Reserve a few sounds for listening before training. Use a single drum type per adapter. The code uses the folder contents and selected instrument only. No captions or naming convention are required.

Start from the [code checkout](../README.md#run-from-source) and place your WAVs directly inside `my-kicks`. The first run downloads the public weights automatically. For offline use, [prefetch the bundle](../docs/model-format.md#locating-the-bundle) or set `DRUMFORM_MODEL_DIR`. Use new output paths for each run.

```sh
uv run --locked python training/finetune.py kick ./my-kicks kick-kit.safetensors --steps 100 --batch 4
uv run --locked drumform render kick base.wav --seed 1090
uv run --locked drumform render kick adapted.wav --seed 1090 --adapter kick-kit.safetensors
```

For a quick check, replace `--steps 100 --batch 4` with `--device cpu --batch 1 --steps 2`. To use a CUDA device, add `--no-default-groups --group cu126` after `--locked` on each command and pass `--device cuda` to the trainer. The script holds encoded examples in memory. Start with a small folder. The adapter is a separate file. Keep the base weights unchanged.

1. The reader decodes mono or stereo WAV, resamples to 44.1 kHz and places the first crossing of 1% peak amplitude at sample 256. Check alignment manually with noisy recordings or quiet lead-ins.
2. The encoder measures the class-relative controls and constructs the same time, treble and bass fields used by the body. It sees the first 32,768 samples. Use clean, isolated hits without loop points.
3. Training adapts the selected instrument's 704-dimensional embedding and a shared 64-dimensional timbre code. The known-style flag is set. Only those 768 numbers are exported. This approach avoids needing a dataset of residual style labels.
4. At inference, use `--adapter` or `Engine(adapter=("kick", "kick-kit.safetensors"))`. Its tag delta changes the selected instrument embedding. Its style code supplies a fixed timbre. Compare several seeds at matched settings, check for copied training sounds and listen for loss of variety. The default base command samples its own style. The adapter sets a fixed style, so omit `--style-seed`.

This adapter targets the mono body. It will not learn new words or a kit's stereo image and long tails. A two-step run checks the training and loading path. Judge the kit by listening to held-out examples across several seeds.

## How the original backbone was trained

[Architecture diagram](../docs/architecture.png) · [Signal path](../docs/model-format.md#from-a-phrase-to-a-wav)

The example above is a small adaptation. The original training run optimized the whole network. The architecture in [model.py](../src/drumform/model.py), [signal transforms](../src/drumform/dsp/) and the [velocity loss](../src/drumform/learning.py) are included so you can replace the dataset and conditioning pipeline.

| Setting | Original body run |
| --- | --- |
| Examples | 35,488 hits across six drum classes |
| Sampling | Weighted draws with replacement, random polarity, 32 hits per update |
| Updates | 64,000, totaling 2,048,000 draws |
| Input | 256 frames, angular flow with 52 channels |
| Network | Widths 704 and 320, 16 blocks per stream, bidirectional exchange after blocks 4, 8 and 12 |
| Controls | Class plus 11 mono controls, optional 64-value residual with a presence flag |
| Masking | Drop all continuous conditioning with probability 0.08, independently hide residual style with probability 0.60 |
| Optimizer | AdamW, peak learning rate 0.00022, 200-step linear warm-up, betas 0.9 and 0.99, weight decay 0.01, gradient norm limit 1 |
| EMA | Interpolate toward training weights with coefficient max(0.0025, 2 / (step + 1)) |
| Run seed | 835743 |
| Sampling at inference | 32 rotations, fixed seeded noise streams |

For each example, mix clean fields and independent Gaussian noise with sine and cosine weights at a uniformly sampled angle between zero and π/2. Predict the velocity along this path. The first 50 channels carry time and spectral fields. The signed low-frequency and temporal channels get extra loss weight near the attack. The loss adds 0.1 times the residual error on hidden-style rows and 0.05 times the bass profile error.

The model bundle includes the scales needed to transform your own audio. The original dataset and labeling pipeline are private. The text system and specialist models were trained separately.
