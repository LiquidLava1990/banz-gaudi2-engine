# The step foundry

A machine that improves a model's step by itself. It takes the recorded list of launches of one real step (core/player), changes it by
rules that hold for any model, judges each form with the step player and keeps what wins. No model in the loop, no new kernels.

- **A step** is a list of launches with the memory each one reads and writes (`step_graph.hpp`). What a kernel touches comes from a table
  (`kernel_spans.cpp`); a kernel nobody wrote down is a wall: nothing passes it.
- **The rules** (`step_rules.hpp`, text form in `variant.hpp`): `room N` gives every buffer of a layer memory of its own, taken again N layers
  later; `order tight` starts each launch at the earliest level its memory allows, `order path` by the longest path of the measured times;
  `waits memory` lets a group wait only for what it shares memory with; `split`, `late`, `join`, and the player's own changes (kernel builds,
  boxes, cuts, places on chip, stream forms, submits). A stack is written `room 2 + order tight + waits memory`.
- **Proof**: `waits_hold` goes over the finished chains by pairs of launches, apart from the code that made them. A form it cannot prove is illegal.
- **The judge** is the player's (`play.hpp`): the base and the form over other tokens first, then byte for byte against today's step, 20 runs a
  side in turns, over its own spread. A clear loser is stopped after 6 runs. A planted lost launch, alone and in a stack, has to be called.
- **The search** (`forge_search.hpp`): begins with today's list and the changes that won alone, goes on from the best few, adds, takes out,
  joins two good ones; a ranker learnt from its own table only orders the tries. The table is a file, a later start goes on from it.
- **The result** is a file (`step_file.hpp`) of kernel names and buffer names, no address. A fresh start plays it with `file PATH`; a launch that is
  missing, left over or without a needed wait refuses it.

    banz_step_player --spec S --pack P --elfs E --tokens T --steps 12,48,p4096 --foundry DIR --key KEY --seconds 1380 [--known FILE] [--dry]

`DIR/time.<step>.txt` is the first output: where the time of today's step goes with nothing left over, each job, each wait with who causes it, and
`unknown` as a line of its own. `DIR/table.jsonl` is the table, `DIR/best.<step>.txt` the best form. `[BEST]`, `[PATH]` and the two tables at the end say what each rule gave, which
rule was refused how often and which launches hold the longest path. SIGTERM ends it after the form at hand.

A new kernel: add its line to `kernel_spans.cpp` from the head of its source, then `core_step_player_forge*` holds its parts against whole launches.

## The engine runs a file

`BANZ_CORE_DECODER_STEP_FORMS=<folder>` (`core/decoder/step_forms.hpp`; unset: today, byte for byte). The folder holds the `*.txt` files and, for a file
that names a kernel build, `builds/<tag>/<kernel>.o`. Every step size prepared at the start is recorded and held against each file:

- **Match**: each line of the file has to find a launch of the same kernel, grid, box, weights and operand sizes, and each launch of the file's is taken once and
  whole. What the server chose does not count (tokens the chat memory, its page tables and the rope table hold), nor does the name of a buffer that shares its
  memory in turns. Launches the file does not know (a drafter's) go in between at the first place their inputs allow, and are counted as `own=`.
- **Proof**: `waits_hold` over the finished chains, by pairs of launches, and `places_hold` over the moved buffers. Names only say which launch is meant;
  every launch runs with the step's own addresses.
- **Lines**: `[STEP_FORM] rows=48 logits=48 file=best.48.txt launches=.. own=.. waits=.. submits=.. room=.. MiB, places and waits proved`, or one line
  `as today: <why, file by file>`. A form is applied whole or not at all. Rooms are kept as long as the rank, 1 GiB at most.
- **Sizes without a file** take the rules a file was made by (its `says` line), worked out on their own launches, with the same proofs: `rules=<file>`. The
  nearest file goes first: a prompt piece's for a prompt piece, else by the number of rows. A rule for a launch the step does not have is skipped and named
  (`not in this step: ...`); a drafter's launches stand as walls where no rule knows them.
- `BANZ_CORE_DECODER_STEP_FORMS_CHECK=1`: at the start each form runs beside today's chains over the same rows, after a run over other tokens, and is used only
  when logits and chat memory are the same, byte for byte (`checked: equal bytes, today 34.91 ms, form 33.10 ms`). `fast`: and when it is not slower.
- **Files of what a server runs**: the player under the server's own switches, `--depth` near its chats' lengths and steps named by rows and chats:
  `--steps 16c1,48c3,128c8,p4096 --depth 4200` are 1, 3 and 8 chats that check 15 drafts each, and a prompt piece. The player has no drafter; its launches come in
  between when the engine loads the file.
- Sizes met after the start run as today (`met after the start`): making a form takes a part of a second. `BANZ_CORE_DECODER_WARM` says up to how many tokens
  sizes are prepared.
