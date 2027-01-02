# Diffusion Operations Guide (`superalloy` + `diffusion-alloys`)

Export, inspect, serve, and query signed Apple Silicon Metal 4 diffusion ingots with zero Python runtime dependencies at serve time.

---

## 1. Prerequisites

- **Apple Silicon Mac** running macOS with Metal 4 support (e.g., M5 Pro / M5 Ultra).
- **Zero-Python serving binary:** `superalloy` (built from `JMNI-labs/superalloy` `main`, `superalloy-cli`).
- **Export environment (build time only):** Python 3.13 with `numpy`, `superalloy` (`smelt` + `superalloy_crucible`), `diffusion-alloys`, and a sibling `grain` checkout.
- **Source checkpoint:** Downloaded locally from Hugging Face (e.g., `~/.cache/superalloy/models/Qwen-Image-2.1-Turbo`).

---

## 2. Export a Signed Multi-Bucket Ingot (`Qwen-Image-2.1-Turbo`)

Exporting compiles all Metal 4 shaders into a prebuilt archive, packs quantized DiT + text-encoder weights alongside lossless BF16 sensitive layers and the 64-channel 16× RGBA VAE, and signs the output directory ingot:

```bash
PYTHONPATH=/path/to/superalloy:/path/to/diffusion-alloys \
diffusion-alloys export-ingot \
  --recipe qwen_image_21_turbo \
  --grain-root /path/to/grain \
  --checkpoint ~/.cache/superalloy/models/Qwen-Image-2.1-Turbo \
  --output ~/.cache/superalloy/ingots/qwen-image-2.1-turbo \
  --arm w8a8_rot \
  --text-arm w8a8_two_rot \
  --buckets 1024x1024,1280x768,768x1280,512x512 \
  --compact auto
```

Notes:
- `--act-rms <path/to/act_rms.npz>` (optional, recommended for `w8a8_rot`): supplies calibrated activation RMS statistics for per-channel smoothing and automatic BF16 promotion of extreme activation-outlier layers.
- All resolution buckets specified in `--buckets` share a single copy of the model weights (`~14.8 GiB` total for all 4 buckets combined).
- If `--signing-key-hex` is omitted, a local Ed25519 keypair is generated and its trust bundle is written to `<output>/dev_publisher.json`.

### Optional: Re-sign with a Production Key

```bash
superalloy sign \
  --key ~/.config/superalloy/signing/JMNI-Labs/signing-key.pem \
  --development false \
  ~/.cache/superalloy/ingots/qwen-image-2.1-turbo

cp ~/.config/superalloy/signing/JMNI-Labs/publisher.json \
  ~/.cache/superalloy/ingots/qwen-image-2.1-turbo/publisher.json
```

---

## 3. Inspect an Ingot (No GPU Allocation)

Verify the Ed25519 signature, supported resolutions, step bounds, and storage footprint without allocating GPU memory:

```bash
INGOT=~/.cache/superalloy/ingots/qwen-image-2.1-turbo
superalloy inspect "$INGOT" \
  --trust-file "$INGOT/dev_publisher.json" \
  --json
```

---

## 4. Serve Directly (`superalloy run`)

Launch the zero-Python HTTP server (raise `ulimit -n 8192` over non-interactive SSH):

```bash
ulimit -n 8192
INGOT=~/.cache/superalloy/ingots/qwen-image-2.1-turbo
superalloy run "$INGOT" \
  --trust-file "$INGOT/dev_publisher.json" \
  --host 127.0.0.1 \
  --port 8000 \
  --memory-limit 48G \
  --served-model-name qwen-image-2.1-turbo
```

Check readiness and advertised capabilities:

```bash
curl -s http://127.0.0.1:8000/v1/models | jq .
```

Stop the server cleanly with `SIGTERM` (`Ctrl-C` or `kill <pid>`) to release unified memory immediately.

---

## 5. Generate Images

A running image diffusion ingot exposes **both** standard OpenAI Images endpoints and direct-in-chat generation on the same port.

### Option 1 — Direct-in-Chat (`POST /v1/chat/completions`)

Send a normal chat prompt; the server returns an inline markdown image (`![Generated image](data:image/png;base64,...)`) in standard JSON or SSE streaming format:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen-image-2.1-turbo",
    "messages": [
      {"role": "user", "content": "Editorial studio portrait of a watchmaker inspecting a brass chronograph, 85mm f/1.4"}
    ],
    "seed": 1337
  }'
```

### Option 2 — OpenAI Images API (`POST /v1/images/generations`)

Pick any resolution bucket compiled into the ingot (`1024x1024`, `1280x768`, `768x1280`, `512x512`) and decode the returned PNG/WebP/JPEG:

```bash
curl -s http://127.0.0.1:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen-image-2.1-turbo",
    "prompt": "Minimal graphic concert poster with bold cream typography reading MIDNIGHT BLUE QUARTET on deep indigo",
    "size": "1024x1024",
    "steps": 8,
    "seed": 42,
    "output_format": "png"
  }' | jq -r '.data[0].b64_json' | base64 -d > out.png
```

Supported parameters:
- `size`: any resolution listed in `/v1/models` (`1024x1024`, `1280x768`, `768x1280`, `512x512`).
- `steps`: iteration count within the ingot's declared bounds (`8` for `Qwen-Image-2.1-Turbo`).
- `seed`: optional `uint64` seed for deterministic reproduction.
- `output_format`: `png` (default, RGBA8), `webp`, or `jpeg`.
