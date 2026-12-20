# Arena improvement loop: first results

Tested on 20 December 2026 on an RTX 5050 Laptop GPU. Arena networks improved significantly on Zip and Tango by fine-tuning the packaged network on a training pool five times larger. Repeating the puzzles the parent got wrong (mining) added nothing measurable on top of that.

The new networks are local runs. They haven't replaced the packaged weights in `artifacts/arena/`.

## Results

Every score is the share of puzzles solved in neural mode. In this mode, the network picks every move, the rules only block illegal ones, and there is no backtracking. Each test set has 500 puzzles. *Wins* are puzzles only the candidate solves, and *losses* are puzzles only the parent solves. The p-value is an exact two-sided McNemar test on those puzzles.

| Puzzle | Network | Held-out test | Wins / losses vs parent | Fresh test |
|---|---|---|---|---|
| Zip | Packaged parent | 72.2% | | 68.0% |
| Zip | Fine-tuned, 10,000-puzzle pool, mined | **78.4%** | 54 / 23, p = 0.0005 | **78.0%** |
| Zip | Fine-tuned, 10,000-puzzle pool, no mining | 77.6% | 48 / 21, p = 0.002 | 78.2% |
| Tango | Packaged parent | 84.6% | | 89.0% |
| Tango | Fine-tuned, 14,000-puzzle pool, mined | **92.8%** | 53 / 12, p < 0.001 | **94.8%** |
| Tango | Fine-tuned, 14,000-puzzle pool, no mining | 92.4% | 48 / 9, p < 0.001 | 95.2% |

The *held-out test* is `data/<kind>/test.jsonl` from `build_datasets.py`, which these runs were tuned against. The *fresh test* is a second set of 500 puzzles generated afterwards with `scripts/fresh_test.py`. It shares no puzzle with the training pool or the held-out test, and it was used only for this final check.

On the held-out Zip test, the mined and unmined candidates differ by 23 wins to 19 losses (p = 0.64), which is a tie.

## What did not work

| Zip run (parent 72.2% on 500, 70.3% on 300) | Result |
|---|---|
| Retrained from scratch on the original 2,000 puzzles plus mined failures | 66.7% on 300, rejected |
| Same, without mining | 66.3% on 300, rejected |
| Fine-tuned on the original 2,000 puzzles plus mined failures, lr 3e-4 or 1e-4 | 73.4% and 73.6% on 500, but 30 wins against 23–24 losses (p ≥ 0.41) |
| Same, without mining | 71.0% on 500 |

The two fine-tuned runs passed the original gate, which accepted any higher score. That is why mined runs must now also pass the McNemar test at `--alpha` (0.05 by default).

## Reproduce

From `reasoning_harness/`, with the project installed and CUDA available. Each fine-tuning run takes about 50 seconds on the GPU. Building the data and mining the failures take a few minutes more.

```sh
python scripts/build_datasets.py --out data --kinds zip                    # held-out test
python scripts/build_datasets.py --out runs/big --kinds zip --scale 5 --test 1
mkdir -p data/zip-big && mv runs/big/zip/train.jsonl data/zip-big/train.jsonl
model-workflow arena --run runs/zip-next --data data/zip-big/train.jsonl --test data/zip/test.jsonl \
  --mine-from artifacts/arena/zip --warm-start --lr 3e-4 --steps 3000 --limit 500
python scripts/fresh_test.py zip data/zip/fresh.jsonl data/zip-big/train.jsonl data/zip/test.jsonl
python scripts/compare_nets.py data/zip/fresh.jsonl parent artifacts/arena/zip/weights.pt \
  candidate runs/zip-next/model/weights.pt
```

For Tango, use `--kinds tango` and the Tango paths. The first 2,000 Zip and 2,800 Tango puzzles in each larger pool match the original training sets, because training seeds start at 1.

## Caveats

- Each configuration ran once, with seed 0. Variation between seeds wasn't measured.
- The parents were trained on CPU with bf16 autocast. These candidates were fine-tuned on CUDA. The comparison is between the networks as shipped, not between training recipes at equal hardware.
- A Zip or Tango candidate is about 1.7 MB, so the default 300 MB size gate isn't a constraint for Arena.

## Next

- Promote the two fine-tuned networks into `artifacts/arena/`, after regenerating their per-kind benchmark reports. This is a decision for the owner.
- Mining adds nothing measurable at this pool size. Two options are to drop it for Arena, or to test it where data is scarce, such as Sudoku and Wend, whose network-only solve rates are 20.7% and 22.0%.
- Apply the same fine-tuning to Patches (72.3%) and Queens (90.3%).
