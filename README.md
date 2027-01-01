# Basalt for DeepSeek V4.1 Flash 1214

[한국어](./README.ko.md) · [Model](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt) · [Engine](https://github.com/DAWNCR0W/basalt-deepseek-1214) · [Windows x64](https://github.com/DAWNCR0W/basalt-deepseek-1214/releases/tag/v0.8.0-ds1214.3) · [Benchmark data](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/blob/main/benchmarks.json)

This is a public fork of [jesdga95/basalt 0.8.0](https://github.com/jesdga95/basalt/tree/bb70ebecd4fa0a0413aceaa42922f36b3fe810b7) at commit [`bb70ebecd4fa0a0413aceaa42922f36b3fe810b7`](https://github.com/jesdga95/basalt/tree/bb70ebecd4fa0a0413aceaa42922f36b3fe810b7). The CUDA kernels, expert loader, prefill scheduler and serving policies are tuned together for **[dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt)**. The Windows build targets one SM 120 GPU. The upstream README is preserved [here](README.upstream.md).

## Response recovery · v0.8.0-ds1214.3

**Upgrading?** Extract the [Windows x64 engine ZIP](https://github.com/DAWNCR0W/basalt-deepseek-1214/releases/tag/v0.8.0-ds1214.3) into a fresh directory and point the launcher at your existing model folder. Upgrade the executable and Python server together. Reuse the pack, experts, ranking profile and vision projector. Defaults remain a 41 GiB resident budget and three slots with 262,144 tokens each. The launcher accepts overrides.

- **Tools.** The server checks completed calls and their results for cycles. It filters redundant reads while allowing changed results, independent calls and legitimate polling.
- **Reasoning and answers.** The server watches for stalled reasoning and near-duplicate sentences. When there is room, it can discard a suspect span before transmission and try one correction within the remaining budget. A repetition retry can raise the repeat penalty. Published text cannot be retracted.
- **Language.** Short confirmations and pasted logs can inherit a Korean preference. Prose checks flag unexpected language switches and emoji runs, with exceptions for translations, quotations, code and structured output.
- **Output limits.** A correction instruction consumes context space. Only generated tokens count against the requested output budget. Actual exhaustion still reports a length limit.

**Validation.** Scripted generation with the real 1214 tokenizer passed 90 recovery checks, 111 API checks and 18 preservation checks across Chat Completions, Responses and Messages, including streaming. Detection can miss a loop or flag a legitimate pattern. A retry can add latency. Live loop rates, language drift and PP/TG have not been measured for this version. The performance and quality results below describe earlier builds.

## Image input · v0.8.0-ds1214.2

**Already have the text model?** Download the [new Windows build](https://github.com/DAWNCR0W/basalt-deepseek-1214/releases/tag/v0.8.0-ds1214.3). Keep the existing `.basalt`, `.basalt.experts` and `.prof` files in the new launcher's `models` directory. Add just the [972 MB BF16 projector](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/resolve/main/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-3bebb5f2e-ACQH58F.basalt.mmproj.gguf) alongside them. The four files total 120.57 GB. For a fresh installation, follow **Run it** below.

~~~powershell
uvx --from huggingface_hub hf download dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt "DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-3bebb5f2e-ACQH58F.basalt.mmproj.gguf" --local-dir models
uv run --frozen python run_1214.py --check
~~~

The server checks the [Unsloth BF16 projector](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/mmproj-BF16.gguf) by SHA-256 at startup. `--vision dynamic` is the default. The [engine](https://github.com/DAWNCR0W/basalt-deepseek-1214/blob/v0.8.0-ds1214.3/src/models/deepseek41/vision_companion.hpp) loads the encoder on the GPU when an image arrives and releases its weights and temporary buffers after encoding. Text requests keep the same weights, CUDA kernels and prefill settings. Images use up to 1,024 context tokens each and can add latency or displace cached experts. `--vision off` skips the companion and starts with the original three files.

**Image check on ds1214.2 with an RTX 5090** with three slots configured at 262,144 tokens each. Chat Completions read blue, yellow, red in order. Responses read red, green, blue from a different PNG. Both prompts asked for the colors without naming them. A subsequent text calculation returned 391 for 17 × 23. These checks cover basic input handling. OCR quality, detailed visual reasoning and the change in sustained PP/TG remain unmeasured.

## Previous text release throughput · v0.8.0-ds1214.1

**8,164–8,889 prompt tokens/s and 54.5–114.9 generated tokens/s** on two uncached inputs around 61K tokens. These are observations from the installed TC7S8-1280 / ACQH58F pair **after the final reasoning patch**, with the same native code as the .1 Windows release. The ZIP shortens three diagnostic paths. RTX 5090, Ryzen 9 9950X3D, 3 slots configured × 262,144 tokens, FP8 KV, spec 3.

| Input tokens | Generated tokens | PP (tokens/s) | TG (tokens/s) |
|---:|---:|---:|---:|
| 178 | 1,004 | — | 62.8 |
| 10,786 | 396 | 2,400 | 30.9 |
| 61,064 | 266 | 8,889 | 54.5 |
| 61,224 | 1,791 | 8,164 | 114.9 |

These are all four successful requests with zero cached input in the sample. A dash means the server omitted PP. In two sessions, 17 of 19 sampled requests ended normally. The other 13 completions reused a prefix and had median TG **103.1 tokens/s** (49.4–138.7). Two cancellations are excluded. TG counts reasoning and accepted speculative tokens. Output length, content, speculative acceptance and competing requests varied. Three configured slots do not imply three simultaneous generations.

There is no post-patch matched M141 run or 256K speed result. The comparisons and near-limit trials below use earlier builds. [Numerical record](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/blob/main/benchmarks.json)

## Run it

Unpack the [Windows build](https://github.com/DAWNCR0W/basalt-deepseek-1214/releases/tag/v0.8.0-ds1214.3) and open its directory, or build the fork below. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), a recent NVIDIA driver for CUDA 13, CUDA 13 cuBLAS and the x64 MSVC runtime. Keep `cublas64_13.dll` and `cublasLt64_13.dll` beside the executable or on PATH. The archive omits weights, the Python environment and NVIDIA DLLs. Allow at least 121 GB of free SSD space plus download and runtime overhead.

~~~powershell
uv sync --frozen --python 3.12
uvx --from huggingface_hub hf download dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt --local-dir models
uv run --frozen python run_1214.py --check
uv run --frozen python run_1214.py --slots 3 --context 262144
~~~

**Two-card text inference.** In the model entry of `profile-1214.json`, set `gpu` to `"0,1"` and `gpu-mode` to `"peer"`. Use one slot and disable vision. The main card keeps the wider experts. Decode runs resident narrow experts on the peer, while prefill stages their weights on the main card. This can increase prompt latency. Split, tensor and extra peers remain unavailable for this pack.

**3 × 262,144 is a preset.** Set `--slots 1 --context 131072` for one 128K session, for example. The server accepts 1–64 requested slots. This pack declares a 1,048,576-token context ceiling and the engine accepts at least 1,024 tokens per slot. Input, reasoning and answer share that window. The KV pool grows on demand. Available memory can reduce concurrency or prevent startup. Full 1M inference and 64-way concurrency have not been benchmarked.

The default endpoint is `http://127.0.0.1:8080/v1`, model ID `deepseek-1214`. Set `--port`, `--resident-gib` (default 41) or `--api-key-file` as needed. Without a key, local clients can connect without authentication. Keep the key file outside the repository. The launcher reads its bundled profile and passes absolute file names to the server. Keep the model files, ranking and BF16 companion together under their original names.

### Send a PNG

Start the server first. The example uses its default loopback address, alias and unauthenticated local mode. For a protected endpoint, add an Authorization header with a Bearer token. Chat Completions accepts `image_url` with a nested `url`. Responses takes a data URL directly in `input_image` as shown below.

~~~python
from base64 import b64encode
from pathlib import Path
import json
from urllib.request import Request, urlopen

image = b64encode(Path("example.png").read_bytes()).decode("ascii")
body = {
    "model": "deepseek-1214",
    "reasoning": {"effort": "none"},
    "input": [{"role": "user", "content": [
        {"type": "input_text", "text": "Describe the image."},
        {"type": "input_image", "image_url": "data:image/png;base64," + image}
    ]}],
    "max_output_tokens": 256
}
request = Request("http://127.0.0.1:8080/v1/responses", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=180) as response:
    print(json.load(response)["output"])
~~~

## Engine changes for this exact pair

**Pack + I/O**  The loader resolves the separate expert table. Aligned direct reads, RAM staging and the GPU expert tier fetch only the routed blocks that miss faster caches. The ranking profile guides initial placement.

[src/models/deepseek41/pack.cpp](src/models/deepseek41/pack.cpp) · [src/core/file_reads.cpp](src/core/file_reads.cpp)

**Engram**  An index locates variable-width rows and the high-precision override set. Prefetch and the row cache avoid expanding the whole table into RAM.

[src/models/deepseek41/engram_tcq.hpp](src/models/deepseek41/engram_tcq.hpp) · [src/models/deepseek41/engram_hq.hpp](src/models/deepseek41/engram_hq.hpp)

**Prefill (PP)**  The prefill path groups expert work, starts reads ahead of the current computation and uses tiled CUDA matrix kernels for the packed formats. Stage reuse and prefix caching reduce repeated work on follow-ups.

[src/models/deepseek41/prefill_ffn_ahead.cpp](src/models/deepseek41/prefill_ffn_ahead.cpp) · [src/prefill/expert_grid.cu](src/prefill/expert_grid.cu)

**Decode (TG)**  CUDA kernels consume trellis-coded expert rows. The joint scheduler groups work across active slots and the profile enables a speculation window of three. Layer and expert calibration target this layout.

[src/kernels/cuda/trellis_mapped.cuh](src/kernels/cuda/trellis_mapped.cuh) · [src/program/serve/batch_round.cpp](src/program/serve/batch_round.cpp)

**Generation**  Native cycle detection and a passage-level guard cover both reasoning and final answers. Korean prose handling has exceptions for code, translation and explicit multilingual tasks. A stall can trigger an early transition or stop.

[src/program/serve/cycle_guard.hpp](src/program/serve/cycle_guard.hpp) · [serve/models/deepseek_repeat.py](serve/models/deepseek_repeat.py)

**API**  Reasoning ceilings are low 1,024, medium 4,096, high 8,192 and xhigh 16,384. Omitted effort uses the profile default (xhigh). Smaller budgets, task rules and answer space can lower the ceiling. Off stays off. Responses uses temporary process-local references for replay and omits raw reasoning.

[serve/models/deepseek_prompt.py](serve/models/deepseek_prompt.py) · [serve/api/local_replay.py](serve/api/local_replay.py)

## What changed in speed and quality

The larger comparison build was **1214 Uncensored M141-2fd90fbc0-Q5K**, a local Basalt conversion. Its two files total 293.64 GB. The new pair is **59.27% smaller**. The original 48 numbered checkpoint shards total 510.30 GB, so the two text weight files save 76.56% on disk against that distribution. The official checkpoint and the unconverted OpenUncensored checkpoint were not timed or scored here.

### Matched inputs, historical systems

PP measures prompt processing. TG measures generated tokens. Both are tokens per second, higher is faster.

| Input / output tokens | M141 PP | TC7S8 PP | PP × | M141 TG | TC7S8 TG | TG × | Client time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32,729 / 256 | 2,276.5 | 7,600.6 | **3.34×** | 25.7 | 68.9 | **2.68×** | 24.45 → 8.11 |
| 261,443 / 512 | 6,967.7 | 11,935.7 | **1.71×** | 29.5 | 66.1 | **2.24×** | 55.05 → 29.71 |

Both runs used the same RTX 5090, Ryzen 9 9950X3D, about 62 GiB usable RAM, SSD and Windows. One active request, zero cached prompt tokens, FP8 KV, 41 GiB resident budget, greedy code review, thinking and speculation off. We reconstructed each request and verified both hashes after accounting for the session ID. Both found all three checkpoints. There is one sample per condition.

The baseline used one slot, 10 workers and the older 0a51d4732615 build. The compact run used three configured slots, 14 workers and v834prof before the final gain tuning. Engine changes and settings contribute to these ratios. They cannot isolate compression gains or predict exact release speeds. No randomized repeats or power-limit records are available.

### Quality cost on the development set

| Metric | M141 Q5K | TC7S8 with calibration | Change |
|---|---:|---:|---:|
| Next-token top-1 ↑ | 74.27% | 72.38% | −1.89 pp |
| Next-token top-5 ↑ | 92.76% | 91.99% | −0.76 pp |
| Mean negative log likelihood ↓ | 1.0873 | 1.2089 | +0.1216 |

446 segments and 55,967 scored positions across Korean (29,722), programming (9,013) and math (17,232). Deltas use unrounded values. These teacher-forced next-token scores informed selection. There is no blind task-accuracy or overall capability percentage.

### Pre-patch long requests with the .1 native engine

| Active | Input tokens | PP (tokens/s) | TG per request (tokens/s) | First visible / total (s) |
|---:|---|---:|---|---|
| 1 | 65,474 | 8,224 | 84.5 | 23.61 / 30.31 |
| 1 | 128,911 | 10,135 | 94.7 | 27.98 / 31.16 |
| 3 | 253,521 + 253,659 + 253,676 | ≈9,452 combined | 19.4 / 29.9 / 59.2 | — |
| 3 | 251,702 + 251,856 + 251,839 | ≈9,058 combined | 17.3 / 25.8 / 61.3 | — |

Same native code as the .1 release, v951pa, 3 × 262,144, speculation setting 3, cold inputs, before the final API budget patch. These prompts differ from the comparison above. TG includes reasoning. Concurrent PP is the sum of inputs divided by time to the last engine first token, rounded by the server. Individual TG overlaps other prefills. Adding those TG values would overstate throughput.

[benchmarks.json](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/blob/main/benchmarks.json) · [provenance.json](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/blob/main/provenance.json)

## How the model was made

- **Lineage.** [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) supplies the MXFP4 experts and 107 restored tensors. 62 edited FP8 projections from [OpenUncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored/tree/227cd315e7a74007dae6a19f609dade894184dfa) were converted with E8M0 scales to Q8_0. Compatible sections came from [AtomicChat](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF). The manifest pins each source revision. “Uncensored” identifies the source variant. Generated content can still be inaccurate or harmful.
- **Routed experts.** 40 layers × 384 identities, six selected per token plus a shared expert. Activation-based channel selection reduces the original 2,304-wide feed-forward projections to 1,280 for 368 experts in each layer. The other 16 retain 1,792 channels in layers 0–19 and 2,304 in layers 20–39. Projected residual compensation adjusts gate/up and down paths before TC7 Viterbi coding with paired 8-bit scales. This compression is lossy.
- **Engram.** Indexed variable-rate TCQ7 packs 768,022,850 rows of 256 values. Reconstruction loss, energy and estimated use guide rate selection. 8,388,608 high-frequency rows receive Q5_K overrides. The model uses mixed formats. TC7S8 describes the expert codec, not a uniform bit depth.
- **Files.** Main pack 55,985,997,916 bytes, matching .basalt.experts 63,611,338,752 bytes, plus a 61,460-byte routing profile. The separate BF16 vision file adds 972,208,288 bytes. There are no separate MTP weights. The profile is specific to this pair. Other revisions can have incompatible layouts.

## Earlier reliability results and remaining limits

On 24 Korean writing and stress cases with the compact model, v874 → v951pa reduced language-mixing flags from 15 to 0 and incomplete responses from 15 to 0. Mean reasoning fell from 5,134 to 996 tokens. Mean time to visible text fell from 124.31 to 49.51 seconds on 17 timed cases per build. Mean total time across all 24 went from 147.54 to 59.23 seconds. 18/24 passed the full checklist and 12/24 also met the requested length band. Six separate programming and multilingual checks passed.

Forced UI and repeated-passage probes reduced their repetition counters from 4 to 2 and 15 to 2. Both still reached the length limit. One of six near-256K cases showed language drift. Missing details and arithmetic errors remain possible. These checks are heuristic. The last API budget patch passed 18 scripted HTTP checks using the real tokenizer. The reliability suite above predates the final API patch. Post-patch throughput is reported at the top.

## Verification and source

Run these from the engine directory. The first command reads both large files for SHA-256. The other two use short-lived loopback mock servers. The image check uses real tokenization and simulated image embeddings.

~~~powershell
uv run --frozen python run_1214.py --check --verify
uv run --frozen python check_1214.py
uv run --frozen python check_1214_vision.py
~~~

[SHA256SUMS](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/blob/main/SHA256SUMS) · [profile-1214.json](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/blob/main/profile-1214.json) · [Basalt 0.8.0 @ bb70ebecd4fa0a0413aceaa42922f36b3fe810b7](https://github.com/jesdga95/basalt/tree/bb70ebecd4fa0a0413aceaa42922f36b3fe810b7)

### Build the native engine

Use CMake 3.30+, a CUDA-compatible Visual Studio C++ toolchain and CUDA Toolkit 13.0. The supplied executable was built for SM 120 with CUDA 13.0.88. Three absolute diagnostic paths were shortened in the Windows copy. The ZIP contains the same executable used for the image checks.

~~~powershell
git clone --branch v0.8.0-ds1214.3 https://github.com/DAWNCR0W/basalt-deepseek-1214.git
cd basalt-deepseek-1214
cmake --preset release -DBASALT_MODELS=deepseek41 -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_BUILD_BENCH=OFF
cmake --build --preset release --target basalt
~~~

[Changes since Basalt 0.8.0](https://github.com/DAWNCR0W/basalt-deepseek-1214/compare/bb70ebecd4fa0a0413aceaa42922f36b3fe810b7...v0.8.0-ds1214.3) · [Build guide](https://github.com/DAWNCR0W/basalt-deepseek-1214/blob/v0.8.0-ds1214.3/docs/building.md) · [MIT](LICENSE) · [Third-party notices](THIRD_PARTY_LICENSES)
