# The timing desk and its search

`seat.py stand KIT WORK` keeps the desk open on test card 4 whenever no queue line wants a card, and gives the card up within 15 s
when one does. `search.py METHOD.json --desk WORK/jobs --table TABLE.jsonl --planted` makes forms, drops those that break a rule, has
the rest timed 20 times in turns with a control, keeps the best eight, changes them, goes on. No model is asked. The table keeps every
form: nothing is timed twice, and a form that hung is never sent again. `--count` says how many forms a file allows, `--best TABLE`
the best so far, and the desk's `--dry` walks everything without a card (its times are only counts of launches).

## What a person or a model writes: one file in tools/desk/methods

| part | what to write |
|---|---|
| `name`, `says` | what the work is, one sentence |
| `facts` | the numbers of the work: rows, widths, room. Say where they come from |
| `choices` | what is open, each with its values; `when`: only then does it mean anything |
| `rules` | pairs of words and an expression that must hold: room on chip, what the kernels are proven for |
| `control` | one legal form, best the one live runs today; it is timed beside every form |
| `score` | weights of `card_ms`, `order_ms`, `plan_ms` (the last two are the host's) |
| `job` | `writes.<kernel>`: which tensors each kernel writes; `runs`; `control.us`, the recorded time, or `first` when there is none |

**Kind `reads`**: rows that read keys. The desk builds the launches itself and checks that each row reads exactly its keys.

**Kind `list`**: any other work, as launches in `list`:
- `buffers`: name, bytes, `card` or `chip`, filling. `let`, `unit`, `whole`: names worked out for all, for each unit, for `once` steps.
- `phases` of steps. A step is one launch line with {expressions}; `when` it exists, `of` which units, `lead` units ahead,
  `serves: "group"` when all parts of a group use it, `once` for all rows together.
- Never write waits: they follow from what each launch reads and writes. More banks give more launches in flight.
- `"like": "other"` takes another file and changes parts of it.

## What is refused, and what is not seen
- Refused before the card: too much memory, a read before its write, a read of what another unit wrote over, a missing wait, a missed key.
- Not seen: whether the numbers are right (inputs of a list are noise) and what a choice costs elsewhere (card memory for kept
  weights). A winner is a plan to build and prove in the engine, not a result for live.
- `control.us=first` only guards against drift; get a recording before a time is quoted against live.
- A time counts only with its control within `control.percent` (5) of its bar; else no verdict, and one more try later.
