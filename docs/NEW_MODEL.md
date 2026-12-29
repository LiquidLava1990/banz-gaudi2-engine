# A new model: from the checkpoint on disk to the first right chat

`M` = model folder, `N` = models/NAME.json (the spec), `P` = pack folder, `F` = models/card_ready/NAME.json (the form).
Steps 1 to 8 need no card. Do not go past a step whose check fails. `-I` or `-E -s` as written: the other one breaks imports.
"Muse-Glimmer" = what the step took for the first model that came this way (dense, 52 layers, 12-24 to 12-25 2026), read from
folder, commit and log times. Several people worked side by side, so the times do not add up to the total.

| # | Step | Command | Go on when | Muse-Glimmer |
|---|---|---|---|---|
| 1 | Every config key has a home | `python3 -I tools/banz_forge_keys.py M` | exit 0; for a REFUSED key read the reference code, then add a rule with its reason to `tools/forge_config_keys.json` | 40 min with 2 and 3 |
| 2 | Close the open questions | `python3 -I tools/banz_forge_ready.py M` | no `open` line (see below) | not asked then: cost step 9 twice |
| 3 | Judge the parts, write the spec | `python3 -I tools/banz_forge_ready.py M --set PATH=VALUE --out N` | no SET or SCHEMA line, no UNKNOWN but the weight windows (step 5 proves those), and `N` is written, not `NAME.draft.json`; BUILD and MISSING rows are the work of step 6 | seconds |
| 4 | Memory plan | `python3 -E -s tools/banz_forge_fit.py M` | weights and the token floor fit a card count step 3 takes | seconds |
| 5 | Pack | `python3 -E -s tools/banz_pack.py --model M --spec N --tp 1 --pack --out P --jobs 4`, then `--verify P`. FP8 as Muse-Glimmer: add `--quant-dense-fp8 --quant-lm-head --quant-dense-decoder --dense-fp8-scale per_nblk128`; text only: `--exclude-vision` | verify exit 0; with `--inspect` first, `sharded=` is not 0 above 1 card | 67 min with the tool, 5 min to write |
| 6 | Build what step 3 calls BUILD | one part at a time, test red then green; kernels on the simulator | step 3 again: the row says TAKES | kernels 37, wire 83, norm 37, runner 75, chat 93, server 43 min |
| 7 | Reference | dense form: `tools/banz_ref_dense_window.py --truth M --pack P --tokens-json T --forms act8 kv4 bf16` | same greedy tokens as the reference code | in step 5's 67 min |
| 8 | Ready for a card | `python3 -I tools/banz_card_ready.py F` | last line `READY FOR A CARD` | about 1 min; did not exist then |
| 9 | Layers on the card | session job: every layer from the engine's own stream, then step 7's tool with `--step-check DUMP` | `STEP CHECK PASS` | 41 s wrong (rope order), then 17 s right |
| 10 | Chats on the card | session job: server and runner with the form's arguments, one graded chat first | the graded chat is right, then 2, 4, 8, 16 | 300 s lost (no `--spec`), 10 s empty (0 free memory) |

From the first spec (12-24 23:52) to all layers right on a card (12-25 09:16) it took 9 h 25 min. Each of the three failed card
runs is one step 8 now stops (planted again and caught), the first already by step 2.

## Step 2: open questions
No config key and no tensor name says these: rope order, the gate's form, how norm weights are stored (around 1 or 0) at each
place, whether the embedding is normed, whether query and key are normed. The tool guesses none. It prints each one with file,
line and function of the model's reference code and writes only `NAME.draft.json`, its open fields `UNKNOWN`, which no reader takes.
1. Read the function it names.
2. Write the answer into `tools/forge_open_facts.json` under `answers`, model type first, with the function and the line of
   code that proves it. The tool looks the line up again on every run; when it is gone, the question is open again.
3. In the same file, `meaning` names the reference's functions for step 8's kernel part; a model whose code has other call
   shapes gets a small wrapper (kernels/tests/meaning/meaning_latent.py); `left_out` names a part the model has not.
4. A difference between the forged and a served spec needs a written reason under `differences`.

## Step 8: the form and its five parts
Copy the nearest form in `models/card_ready/` (dense: `muse_glimmer.json` and the spec beside it; experts:
`deepseek_v41.json`, `qwen4_moe.json`), then change the paths. `--only PART` runs one part, `--cpus` picks the cores,
`--work` keeps the logs. The live runners' forms add: `env_file`, `env` and `source` (a session's settings), `mounts`, `lib`,
`elfs`, `args_from_script`, `dry_args` and `dry_pass`, `no_card` (the runner's line at the missing card), `resident` (big host
tables that must be in memory already).

| Part | What it proves | Time | Fault it would have stopped |
|---|---|---|---|
| spec | no open question; equal to the spec to be served but for reasons | 4 s | rope order |
| kernels | rope, norms, activation, softcap mean what the reference code means (simulator) | 19 s | rope order |
| layers | each layer from the engine's own stream, limits from the model's own rounding | 50 s | rope order; a limit that rounding alone breaks |
| start | the real server starts the staged runner, which stops only at the missing card | 2 s | start without `--spec` |
| chat | a chat through both, only the step replaced (`--stand-in`); odd arguments refused | 4 s | 0 free memory; a stand-in that takes any argument |

After a change to the command run it with `--plants`: it puts each fault in and wants it red for its own reason.
A query scale 10 % off passes every layer's own limit; the mean over the layers has its own (0.94 times the rounding, right is
0.88), so it is red too. The host rehearsal of 4 layers and 4 tokens has less rounding, so its form has its own limit
(`mean_times` 0.35: right 0.22, planted 0.53). For a new model take both numbers from its own right and planted run.

**A model with experts** (form: `layers` with `reference`): the engine's host stream cannot run it. `add_ffn` in
engine/src/core/decoder/decoder_routes.cpp writes the dense FFN only, and `run` in engine/tests/functional_port.hpp has no
model of a router, expert or index attention kernel ("no model of this kernel"). So the layers part takes one router, one
expert layer with its shared expert and one index attention by themselves: the staged kernels in the simulator on the pack's
bytes, against the model's own code on the checkpoint's (kernels/tests/meaning/expert_layer.py). Picks must be equal, values
stay in the limits of the reference's own rounding. A pack that rounds the experts a second time (Qwen4's: up to 2.7 % off the
checkpoint) says so in the form with a limit and the reason (`repacked`). The matrix engine's products are host math, the index's picks come from
the reference. A new attention kind needs a rig of its own beside `expert_latent.py` and `expert_grouped.py`.
Its faults: wrong router norm, wrong expert scale, shared expert left out, experts swapped, chat memory read one row off.

## What only a card shows
- Speed, alone and with many chats.
- Free memory after a real load (derived for Muse-Glimmer: about 66 GiB).
- The matrix engine's own rounding.
- Right answers from real logits over whole chats.
- Sums over several cards.

After the first right chat, in this order: chats side by side, prefix reuse, drafter, pictures, sampling with the softcap.
