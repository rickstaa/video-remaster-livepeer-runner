# video-remaster-livepeer-runner

Frame interpolation and upscaling for AI-generated video, running on the [Livepeer](https://github.com/livepeer/go-livepeer) live runner.

The network has 41 video generation capabilities and no video post-processing. Every short generated clip wants the same finishing pass, so this sits downstream of traffic that already exists rather than competing with it.

It is an ordinary aiohttp service. An orchestrator running the live runner hosts it, and clients call it through the orchestrator with the [livepeer-gateway](https://github.com/livepeer/livepeer-python-gateway) SDK.

## Endpoints

| Endpoint            | Does                                        | Body                                        |
| ------------------- | ------------------------------------------- | ------------------------------------------- |
| `POST /interpolate` | Raise frame rate with RIFE v4.26            | `video`, `factor` (1 to 4)                  |
| `POST /upscale`     | Upscale to `target_height` with Real-ESRGAN | `video`, `target_height` (max 2160), `tier` |
| `POST /remaster`    | Both, one pass                              | all of the above                            |
| `GET /health`       | Status and live GPU capacity                |                                             |

`video` is a base64 mp4. The response is raw mp4 bytes with `Content-Type: video/mp4`, plus `X-Output-Width`, `X-Output-Height`, `X-Output-Fps` and `X-Output-Frames`.

Two quality tiers. `fast` is `realesr-general-x4v3` (1.2M params); `quality` is `RealESRGAN_x2plus` (16.7M), the default. Both stay resident, so the tier is a per-request choice.

## Running one (orchestrator operators)

The image is published to Docker Hub, so there is nothing to build:

```sh
docker pull rickstaa/runner-video-remaster:latest
docker compose up -d
```

`compose.yml` declares both `image` and `build`, so `up` pulls the published
image and `up --build` builds locally under the same tag. Point `APP_IMAGE` at a
different tag or namespace to pin a version.

The image is amd64 only and needs an NVIDIA GPU with the container runtime
installed; weights are baked in, so a cold start does not download anything.

## Quickstart, offchain and free

```sh
docker compose up -d --build
uv run --extra client client.py --input tests/fixtures/clip.mp4 --output remastered.mp4
```

Confirm the orchestrator advertises the runner and the price is what you expect:

```sh
curl -sk https://localhost:8935/discovery | jq
```

## Measured performance

One RTX 3090, fp16, from [`bench/BENCHMARK-RESULTS.md`](bench/BENCHMARK-RESULTS.md). Per 5s 24fps 1080p clip:

| step                     | time  |
| ------------------------ | ----- |
| interpolate to 48fps     | 2.1s  |
| upscale to 4K, `fast`    | 29s   |
| upscale to 4K, `quality` | 140s  |
| peak VRAM, `fast`        | 278MB |

Three settings that came out of that benchmark and are not negotiable: `channels_last` (18 to 22% faster, half the VRAM), tile 512 (1024 triples VRAM and is 30% slower at 1080p), and upscaling **before** interpolating, so the expensive model only sees the original frame count.

## Pricing

Registered `single-shot` with `unit="hour"`, so the orchestrator meters per second of GPU wall clock and a 31s job bills 31s.

Metered rather than `fixed` because a 4K quality upscale costs roughly 40x a 720p interpolation. A fixed price would overcharge short jobs and lose money on long ones. Inputs are bounded (60s, 1080p, 1800 frames) so the worst case stays quotable despite the meter.

Offchain runs at `PRICE=0`. Going paid layers the on-chain overlay on the same image:

```sh
cp .env.example .env      # fill in keystores, accounts, PRICE
docker compose -f compose.yml -f compose.onchain.yml up -d --build
uv run --extra client client.py --input tests/fixtures/clip.mp4 --signer http://localhost:7936
```

The application image is identical between the two. Only `PRICE` and the orchestrator's flags change.

## Registration

Dynamic, via `register_runner` plus heartbeat, not a static `runners.json`.

The reason is partial failure. `LiveRunnerRegistration._payload()` is rebuilt on every heartbeat, so when one GPU retires the app re-advertises reduced capacity within about 5s and keeps earning on the healthy card. A static runner's capacity is fixed at orchestrator start and its health is one binary poll: it either accepts jobs onto a dead card or goes dark entirely.

`_capacity` and `_status` are private attributes on the SDK's registration object. Mutating them works because they are read fresh each heartbeat, but it is not a documented contract, so pin the SDK commit.

## Security

The app **never fetches a caller-supplied URL**. The orchestrator is a transparent reverse proxy (`go-livepeer/server/ai_http.go:843`), so a URL in the request body would be fetched by this container, inside your network, next to the orchestrator's secret. On a permissionless network that hands an anonymous caller a request origin behind your perimeter. Base64 input removes the whole class by construction rather than by filtering.

Layered on that:

- `ffprobe` gates duration, resolution, frame count and codec before anything is decoded.
- Decoding runs in a subprocess under `RLIMIT_AS` and `RLIMIT_CPU`, so a decode bomb kills one job, not the box.
- The app container sits on an `internal` compose network with **no route off the box**. Weights are baked into the image so nothing needs fetching at runtime.
- No keystore is ever mounted into the app container.

## Layout

```
runner.py              endpoints + register_runner
client.py              discover -> call
video_remaster/
  probe.py             ffprobe input gate
  media.py             ffmpeg decode/encode subprocesses, audio mux
  models.py            model registry, tiling, RIFE + Real-ESRGAN ops
  pipeline.py          decode -> GPU -> encode, streamed
  gpu.py               one worker per device, retires a failed card
model/warplayer.py     backward-warp shim RIFE's IFNet imports
bench/                 benchmark harness and results
tests/test_smoke.py    HTTP contract test, no orchestrator needed

compose.yml                offchain: orchestrator + app
compose.onchain.yml        on-chain overlay: signer + paid orchestrator
compose.orchestrator.yml   copied verbatim from runner-app-examples
compose.onchain.base.yml   copied from runner-app-examples
```

The two `compose.*.base`-style files are vendored from [runner-app-examples](https://github.com/livepeer/runner-app-examples) so this repo stays standalone while the orchestrator and payment wiring stay identical to upstream. Re-copy them when upstream changes rather than editing locally.

## Development

```sh
uv venv && uv pip install -e .
bash scripts/fetch_weights.sh
python tests/test_smoke.py tests/fixtures/clip.mp4
```

`tests/test_smoke.py` needs a GPU, so it runs locally, not in CI.

CI only builds and publishes the image (`.github/workflows/images.yml`): on
pull requests it builds without logging in, and on `main` and `v*` tags it
publishes. Publishing needs the repo secrets `CI_DOCKERHUB_USERNAME` and
`CI_DOCKERHUB_TOKEN`, plus the variable `DOCKERHUB_NAMESPACE` to publish
somewhere other than `rickstaa`.

## Status

Offchain end to end is verified on an RTX 3090: the app registers, `/discovery` advertises it, `client.py` gets a remastered clip back through the orchestrator, and the app container is confirmed to have no egress (outbound TCP, DNS and the cloud metadata endpoint all fail).

The SDK is pinned to [#53](https://github.com/livepeer/livepeer-python-gateway/pull/53) (`rs/live-runner-payments`), which is still open. Metered pricing requires it: on `ja/live-runner` the client makes a single upfront payment, and the orchestrator releases the session mid-job with `insufficient balance` once that tranche runs out. That branch also carries [#51](https://github.com/livepeer/livepeer-python-gateway/pull/51) and [#52](https://github.com/livepeer/livepeer-python-gateway/pull/52), so raw bytes from `call_runner` work too. Repoint at `ja/live-runner` once #53 merges.

Two known gaps. The SDK sends request bodies as JSON only, so input is base64 with 33% inflation; a raw request body is the symmetric follow-up to #51 and #52. And nothing currently routes agent traffic to a live runner app, which is a coordination question rather than an engineering one.
