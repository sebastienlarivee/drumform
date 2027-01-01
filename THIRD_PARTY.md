# Third-party components

The [MIT license](LICENSE) covers the original Drumform code. The Python package depends on separately installed projects. Their own licenses and notices apply. [pyproject.toml](pyproject.toml) declares the runtime dependencies and [uv.lock](uv.lock) records the resolved distributions.

| Use | Projects |
| --- | --- |
| Native app and DAW plug-ins | [drumform.cpp](https://github.com/betweentwomidnights/drumform.cpp), [ggml](https://github.com/ggml-org/ggml), [iPlug2](https://github.com/iPlug2/iPlug2), [VST3 SDK](https://github.com/steinbergmedia/vst3sdk). Full notices ship in `Licenses.txt` with each build. |
| Optional Electron window | [Electron](https://www.electronjs.org/), [Chromium](https://www.chromium.org/), [Node.js](https://nodejs.org/) |
| Inference and training | [PyTorch](https://pytorch.org/) |
| Numerical processing | [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [threadpoolctl](https://github.com/joblib/threadpoolctl) |
| WAV I/O and resampling | [SoundFile](https://github.com/bastibe/python-soundfile), [libsndfile](https://github.com/libsndfile/libsndfile), [Python-SoXR](https://github.com/dofuuz/python-soxr), [libsoxr](https://sourceforge.net/projects/soxr/) |
| Tokenization and model files | [Tokenizers](https://github.com/huggingface/tokenizers), [SafeTensors](https://github.com/huggingface/safetensors), [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) |

The optional [MCP adapter](mcp/README.md) uses the [Model Context Protocol TypeScript SDK](https://github.com/modelcontextprotocol/typescript-sdk) and [Zod](https://github.com/colinhacks/zod). See its [package lock](mcp/package-lock.json) for exact versions and licenses.

The source distribution contains no bundled Python runtime, native audio libraries, Electron binary, GPU runtime or model weights. For a binary redistribution, review the notices in the exact packages shipped, including their bundled native libraries.

The separate Drumform v1 model bundle contains [MinishLab Potion Base 8M](https://huggingface.co/minishlab/potion-base-8M/tree/bf8b056651a2c21b8d2565580b8569da283cab23) embeddings and tokenizer. That bundle includes the upstream attribution and MIT notice in its own `THIRD_PARTY.md`.

## Studio fonts

Studio includes Latin WOFF2 files for Manrope (variable) and IBM Plex Mono (Medium). Both use the SIL Open Font License 1.1. The font files and their copyright and license notices ship together in the package.

- [Manrope notice](src/drumform/studio/web/manrope-LICENSE.txt)
- [IBM Plex Mono notice](src/drumform/studio/web/plex-mono-LICENSE.txt)
