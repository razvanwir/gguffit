# gguffit

Estimate how much VRAM a GGUF / Ollama model needs — weights plus KV
cache — for each context length, and find the largest context that fits
your GPU.

The weights are usually not the problem. The KV cache is: it grows
linearly with context, and at 32k–128k tokens it can be larger than the
model itself. gguffit does that math before you load the model and watch
it spill to CPU.

Python 3.9+, standard library only. No dependencies.

## Install

```sh
pipx install git+https://github.com/razvanwir/gguffit.git
```

Or from a clone:

```sh
git clone https://github.com/razvanwir/gguffit.git
cd gguffit
pip install .
```

Or just run it from the repo: `python3 -m gguffit ...`
(on Windows, `py -m gguffit ...`).

## Usage

### From a GGUF file

Reads the GGUF header and metadata (architecture, layer count, KV heads,
head dimension, quantization) directly from the file. Tensor data is
never loaded, and large metadata arrays such as the tokenizer vocabulary
are skipped, so it is fast even on multi-GB models.

```sh
gguffit model.gguf --vram 12
```

Weights are taken from the file size, which includes the tokenizer and
metadata — that is what actually ends up in memory.

Split models (`model-00001-of-00003.gguf`, `model-00002-of-00003.gguf`,
...) work too: point gguffit at any shard and it sums the sizes of all
shards in the same directory, reading the metadata from the first
shard. If a shard is missing, it errors and names the missing file
instead of estimating from a partial set.

### Without a file

Estimate from parameter count and quantization, before downloading:

```sh
gguffit --params 8b --quant q4_k_m --vram 12
```

```text
estimate for 8B params, q4_k_m
  layers: 32, kv heads: 8, head dim: 128 (preset for ~8B class (estimate; override with --layers/--kv-heads/--head-dim))
  weights: 4.52 GiB (estimated from 8b params at q4_k_m)
  overhead reserve: 0.50 GiB

  context    KV f16  total f16  total q8_0  total q4_0
     2048     0.25G      5.27G       5.15G       5.09G  fits
     4096     0.50G      5.52G       5.28G       5.16G  fits
     8192     1.00G      6.02G       5.55G       5.30G  fits
    16384     2.00G      7.02G       6.08G       5.58G  fits
    32768     4.00G      9.02G       7.14G       6.14G  fits
    65536     8.00G     13.02G       9.27G       7.27G  over
   131072    16.00G     21.02G      13.52G       9.52G  over

On 12 GiB with f16 KV cache: max context ~57205 tokens.
Recommended Ollama num_ctx: 32768
```

The `fits`/`over` marker in the table refers to the selected
`--kv-type` (f16 by default), not to every column: at 65536 the
q8_0/q4_0 totals fit in 12 GiB while the f16 total does not, so the
row still says `over`.

So an 8B Q4_K_M model on a 12 GB card: 32k context fits comfortably with
the default f16 KV cache. 64k does not — but with a quantized KV cache
it does:

```sh
gguffit --params 8b --quant q4_k_m --vram 12 --kv-type q8_0
# On 12 GiB with q8_0 KV cache: max context ~107680 tokens.
# Recommended Ollama num_ctx: 65536
```

In Ollama, a quantized KV cache needs flash attention and
`OLLAMA_KV_CACHE_TYPE=q8_0` (or `q4_0`) set in the environment.

### Reserving VRAM for the desktop

The card is rarely empty when you load a model: the desktop, a browser
and other apps already hold some VRAM. `--reserve-gb` subtracts that
amount from the `--vram` budget before the fit check and the
max-context calculation, so the recommendation is for the VRAM that is
actually free:

```sh
gguffit --params 8b --quant q4_k_m --vram 12 --reserve-gb 1.5
#   desktop reserve: 1.50 GiB (subtracted from the VRAM budget)
# On 12 GiB (10.5 GiB usable after the 1.5 GiB desktop reserve) with f16 KV cache: max context ~44917 tokens.
# Recommended Ollama num_ctx: 32768
```

The table totals are unchanged — they are what the model itself needs;
only the `fits`/`over` markers and the recommendation use the reduced
budget. JSON output reports both figures as `reserve_gib` and
`usable_vram_gib`. This is separate from `--overhead`, which covers the
model runtime's own CUDA context and compute buffers. Check your
current desktop usage with `nvidia-smi` (or your driver's equivalent)
and pass roughly that figure.

## Options

| Option | Meaning |
| --- | --- |
| `--vram GIB` | VRAM budget, e.g. `12` for a 12 GB card. Enables the max-context and `num_ctx` recommendation. |
| `--params 8b` | Parameter count for the no-file estimate (`800m`, `7.6b` also work). |
| `--quant q4_k_m` | Quantization for the no-file estimate (default `q4_k_m`). |
| `--kv-type f16\|q8_0\|q4_0` | KV cache type for the recommendation (default `f16`). The table always shows all three totals. |
| `--contexts 4096,8192,32768` | Context lengths shown in the table. |
| `--overhead GIB` | VRAM reserved for CUDA context and compute buffers (default `0.5`). |
| `--reserve-gb GIB` | VRAM already used by the desktop / other apps, subtracted from the `--vram` budget before the fit and max-context calculation (default `0`). |
| `--layers`, `--kv-heads`, `--head-dim` | Override the model shape (useful when metadata is missing or the preset is wrong for your model). |
| `--json` | Machine-readable output. |
| `--quiet` | One `key=value` verdict line instead of the table, e.g. `fits weights=4.52GiB kv=f16 vram=12GiB max_context=57205 recommended_num_ctx=32768`. Without `--vram` it reports the weights only. |

For a script or a quick check, `--quiet` skips the table:

```sh
gguffit --params 8b --quant q4_k_m --vram 12 --quiet
# fits weights=4.52GiB kv=f16 vram=12GiB max_context=57205 recommended_num_ctx=32768
```

## How the estimate works

```text
KV cache bytes = 2 (K and V) * layers * kv_heads * head_dim
                 * context * bytes_per_element
```

Bytes per element: f16 = 2, q8_0 = 34/32, q4_0 = 18/32 (block
quantization overhead included). Architectures with different key/value
head dimensions are handled via `attention.key_length` /
`attention.value_length` metadata when present.

For the no-file mode, weights are `params * bits_per_weight / 8` using
typical average values (q4_k_m ≈ 4.85, q5_k_m ≈ 5.69, q8_0 = 8.5, …),
and the layer/KV-head shape comes from a preset for the model size
class. Both are approximations — pass `--layers/--kv-heads/--head-dim`
if you know the real shape, or just point gguffit at the actual file.

## Honest limits

This is an estimate, not a measurement:

- Real usage also includes the CUDA context, compute buffers and memory
  fragmentation. The `--overhead` reserve (0.5 GiB by default) covers
  typical values, but runtimes and drivers differ. Leave headroom.
  VRAM held by the desktop and other apps is not counted unless you
  pass it via `--reserve-gb`.
- Vision projectors, LoRA adapters, multiple parallel sequences
  (`OLLAMA_NUM_PARALLEL` > 1 multiplies the KV cache) and speculative
  decoding draft models are not counted.
- Sliding-window attention models use less KV cache at long context
  than this formula predicts; gguffit reports the full-attention figure.
- Units are GiB (1024³ bytes). A "12 GB" card has 12 GiB, so `--vram 12`
  is right for it.
- If the weights alone exceed the budget, gguffit says so; partial GPU
  offload math is out of scope.

## Known issues

- Architectures whose KV cache is not plain per-layer K+V are
  estimated with the standard formula and will be wrong, usually
  high: MLA (DeepSeek-style latent attention), hybrid SSM/attention
  models, and sliding-window models at long context (also listed
  under Honest limits).
- MoE models are counted as if all experts live in VRAM. Runtimes
  that offload inactive experts to RAM will use less.
- Not yet tested against a real multi-GB GGUF from every major
  architecture family; the parser is tested on synthetic GGUF files
  built in the test suite.

## Tests

```sh
python3 -m unittest discover -s tests -v
```

The tests build a synthetic GGUF file in code (including a
vocabulary-sized metadata array) and check the parser, the KV math
against known values, and the CLI output and error messages.

## License

MIT
