# GPUs

This project has one card, an RX 9060 XT: everything on this page about more than one card is inherited and untested here.

Three settings say how a run uses its cards. The engine never picks a mode or a cut for you: `gpu-mode` decides, `gpu-share` sets
the proportions, and a mode the model cannot run, or a card that would hold nothing, is refused with the reason before the load.

They mean the same in the server (`"gpu"`, `"gpu-mode"` and `"gpu-share"` in a model entry, or `--gpu`, `--gpu-mode`, `--gpu-share`),
in `wavefire` itself and in `wavefire-bench`. The server also supports `gpu-mode pool`.

| Setting | Values | Default |
| --- | --- | --- |
| `gpu` | a number (`0`), a list (`0,1`, `1,0,2`) or `all` | GPU 0 alone; one warning at start names the other visible cards (only when `gpu` is unset) |
| `gpu-mode` | `peer`, `split`, `pool` (server); `tensor` parses but every model refuses it | none; required when `gpu` names two or more cards, an error with one |
| `gpu-share` | one positive number per card, in the order of `gpu` (`3,1`) | by the mode ([shares](#shares)); an error with one card |

- Cards are numbered as the driver numbers them. The first card listed is the main card; `all` is every visible card in order, so
  GPU 0 is the main card.
- On AMD cards (HIP), `wavefire` itself runs the first visible cards in order: `gpu 1` or `gpu 1,0` is refused with the
  `HIP_VISIBLE_DEVICES` (or `ROCR_VISIBLE_DEVICES`) value to start it with instead. The server and `wavefire-bench` set
  `HIP_VISIBLE_DEVICES` for the engine they start.
- Every card must be RDNA 4.
- A number past the visible cards or a card listed twice stops the start with an error.
- **Idle cards:** with `gpu` unset and more cards visible, every model warns once at start (`GPU 1 (RX 9060 XT) unused; to use
  more cards set gpu (0,1 or all) and gpu-mode`), in the CLI, the server and the bench. It is a warning, not an error. Naming a
  card (`gpu 0`) is a choice and prints nothing.
- **Refused values:** `gpu: auto`, a `gpu` list without a `gpu-mode`, and per-card tuning flags are errors, with the
  valid forms in the message.

```
gpus: peer; RX 9070 XT (nvidia-smi 0) main, share 0.80; RX 9060 XT (nvidia-smi 1) peer, share 0.20 (bandwidth)
```

The start prints this line before the load and each card's part after it. `--gpu-plan` prints the choice as JSON, with the mode and
the shares, and checks the model's modes without loading it.

## Modes

- **peer:** the main card runs every layer and decodes; the other cards help. What they do depends on the model: hold and compute
  experts of a mixture of experts, read the last layers of a long prompt, or both.
- **split:** the layers are divided between the cards in order; each card holds its layers' weights and their KV cache and
  recurrent state, and a window or prompt chunk crosses from one card to the next. The cut follows the shares.
- **tensor:** every layer sharded across the cards. The name is reserved; no model runs it.

| Model | peer | split | tensor |
| --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md#memory) | up to 4 cards: experts and prompt layers | up to 8 cards | refused |
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md) | as Flash-Next, not measured | up to 8 cards | refused |
| Muse Glimmer 1.5 | refused | up to 8 cards | refused |

A mode a model refuses is an error that names the modes it runs, for example `gpu-mode peer: Muse Glimmer 1.5 does not run it; it runs
split`. More cards than a mode takes is refused with the most it takes. One mode per run.

## Request pooling

With `wavefire serve --gpu 0,1 --gpu-mode pool`, the server runs one single-GPU engine per selected card. In a config file
set `"gpu": "0,1", "gpu-mode": "pool"` in the model entry. `gpu: all` uses every visible card. Each card needs room for
its own model and KV cache. The slot limit `max-running` applies per replica. Pool mode has no
`gpu-share` setting.

Clients use the same model alias for every request. The server sends each request to the replica with the fewest
outstanding requests when it has no affinity. A session ID keeps the conversation on the last replica that served it.
Without a session ID, the server prefers the replica with the longest recently seen prompt prefix. Both preferences
yield when the preferred replica has at least two more outstanding requests than the least busy replica. Each response
is generated on one GPU, so higher throughput comes from concurrent requests. `/metrics` reports the aggregate generation rate and each replica's
GPU and state. When the router switches to another configured model, it waits for requests on every replica to finish.

## Shares

Shares are normalized to sum to 1 and stay fixed for the run. What a share divides depends on the mode:

| Mode, part | What the share divides | Default without `gpu-share` |
| --- | --- | --- |
| split | each card's bytes: its layers' weights plus their KV and state at the context and slots, and what the card holds whatever its layers; the cut is the layer nearest the shares. Without `gpu-share`, a part that does not fit moves layers onto a card with room. With `gpu-share`, a part that does not fit is refused | free VRAM at start |
| peer, experts | the experts the main card does not hold, dealt hottest first to the peers; the main card fills first. Flash-Next and Qwen4-35B-A3B then deal copies of the main card's coldest experts until the peers' room is gone | free VRAM of the peers |
| peer, prompt layers | the layers of a long prompt's chunk: the main card reads the first part, each card the next by share | memory bandwidth |
| peer, the main card's hot share | only with `gpu-share`: Flash-Next interleaves the hottest experts between the main card and a peer by share | off: the main card keeps the hottest |

A part that still does not fit its card is refused with the numbers (what it needs, what is free); lower that card's `gpu-share`,
`max-context` or `max-running`. A split cut that already fits is left as the share of every byte. Without `gpu-share`, one that does
not fit moves layers onto a card with room before the refusal. A peer that would hold nothing (the main card holds every expert,
or its room is gone) is refused too, with `use gpu 0`. Flash-Next and Qwen4-35B-A3B refuse a peer only when its room is gone: beside a
main card that holds every expert a peer holds copies only.

## Peer mode

- **Experts.** Each peer holds experts the main card does not and computes their rows in
  every decode window, following the conversation like the main card's cache. The rows are the main card's kernels' rows, so where an
  expert sits does not change them. The experts are dealt one by one, hottest first.
- **Prompt rows.** A peer also computes its experts' share of each prompt chunk: any chunk on a peer as fast as the main card,
  chunks up to 2,559 rows on a slower one (a slower card costs a longer chunk more than the experts it saves the main card's link).
- **Prompt layers.** A long fresh part of a prompt is read as a pipeline over the cards while no other
  conversation decodes: the main card reads the first layers of a chunk and hands it on, a peer reads the next layers while the cards
  before it read the next chunks, and the main card reads the last chunk whole. Decode never uses the stage.
  - Flash-Next's cuts come from the shares over layers 2 to the last. With two cards and no `gpu-share`, the share's cut is the most
    layers the stage reads: after each long read the cut moves toward the main card when the stage was the pipeline's long pole
    (a `prompt split:` line says so), so a card slower than its memory bandwidth suggests does not hold the read back. A given
    `gpu-share` is kept exactly. A part shorter than a chunk, a chunk under 4,096 tokens, a
    chunk short enough to be read routed-only on a slower peer, and a prompt that arrives while other slots decode stay on the main
    card.
  - A peer's weights, prompt state and buffers go into its tier's last slots for the read, so outside a prompt decode does not change.
  - A loaded control vector is copied to every stage card.
- **Per-operation splits (Flash-Next).** A peer whose memory is faster than the main card's takes a share of each GDN mixer and of the
  head ([the GDN split](../precision/qwen38-flash-next.md#gdn-split-across-two-cards)).
- **Copies of the main card's experts (Flash-Next, Qwen4-35B-A3B).** A peer fills the room left after the experts the main card
  does not hold (all of it, beside a main card that holds every expert) with copies of the main card's experts, coldest first. The
  elastic KV takes the main card's coldest slots as a context grows, in steps of any size; an expert with a copy stays on a GPU,
  where without one it would be read from RAM, and its rows are computed on the peer in the next window. A copy serves no route
  while the main card holds its expert, so an idle peer costs a window nothing, and it is the first to give its slot to an expert
  the adaptive rounds or the KV move to the peer. When the KV gives its cells back, the main card takes experts a peer holds into
  its slots again, at a lower weight than ones nothing holds. The start line says how many there are (`peer GPU 1: N experts, ...
  M of them copies`). Copies come from the RAM copy, so there are none with `peer-exclusive`. A peer shared with another service
  needs a larger `peer-reserve-mib`, since the start fills the card to it.
- **Tuning:** `peer-reserve-mib` (default 600) is the VRAM a peer keeps free beside its experts and prompt buffers; `peer-exclusive`
  keeps the peer's experts out of RAM when RAM is short; `gpu 0` keeps everything on the main card.

What a peer does and does not change:

- **Rounding:** a peer's prompt reads differ from one card's at summation-order rounding, the
  same as any reordering of the experts' sum. `--diag-main-card-bits` makes Flash-Next's other cards compute the main card's bits,
  and the prompt stages are then bitwise ([diagnostics](diagnostics.md)).

## Split mode

Each card runs a block of layers, one after another, with the window handed to the next card once. The cut is made at start by the
shares, before any weight is placed; every card holds only the dense weights of its own layers, and its leftover VRAM goes to that
model's experts or caches.

- **Flash-Next:** the experts no card holds are read from one pinned RAM copy that all stages share, and each card's adaptive swaps stay
  within its own layers.
- **Flash-Next and Qwen4-35B-A3B:** with a layer split on two cards and two or more chats decoding, the engine runs two chains of windows. One
  chat's window can run beside the other chain's. A single chat runs as before. The pipeline is on by rule, with no flag. It
  starts only when every expert of both cards fits in VRAM with its reserve. If they do not fit, the start log says
  `pipe batch: off: experts would leave VRAM`, and the split runs as before. A new chat's prompt read drains the pipeline first.
  In reproducible mode the second chain is not built, and the pipeline is off. The batch line reports it: `pipelined N (chain A a, chain B b)` counts the windows run
  through the pipeline, and `drains D (K for upkeep)` counts the drains, K of them from upkeep, which runs every 256 jobs.
  Measured on Qwen4-35B-A3B only, on two 16 GB cards: the batch identity check gave identical tokens at 2 and 4 slots. When the KV needs room for an expert slot, the second chain gives its VRAM back, and the pipeline stays off until a restart (the log line `pipe batch: off: chain B gave its VRAM to the KV` reports it).
- A split costs a fixed part of a window per crossing: use it for a model or context that does not fit one card, and a peer where one card is much larger or faster.

## Two 16 GB cards

`gpu "0,1"` with `gpu-mode "peer"` on two cards of 16 GB has each card hold experts in what its VRAM has left. The
engine sizes the second card to leave room for its prompt buffers (about 200 MiB, computed) and `peer-reserve-mib` more (default
600 MiB, at least 128). If the start prints `prefill peer: the peer's buffers do not fit`, raise `peer-reserve-mib` (a display or
another program may be using the card) and its experts shrink by the same amount. `peer GPU 1: N experts` says how many it holds, and on
Flash-Next and Qwen4-35B-A3B how many of them are copies of the main card's experts.

