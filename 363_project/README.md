# Which BERT heads help it choose “is” or “are”?

Consider “The key near the cabinets [MASK] missing.” The correct verb is **is** because the subject, *key*, is singular. The closer noun, *cabinets*, is plural. I wanted to know whether the BERT heads that pay the most attention to the subject are also the ones that help it choose the correct verb most. I expected the relationship to be stronger when the two nouns disagreed in number.

## Sentence design

I used frozen BERT-base-uncased, which has 12 layers with 12 attention heads each. Each sentence had one masked verb. For each noun pair, I varied the number of the subject and the nearby noun independently. For example, *key/cabinet* and *keys/cabinets* match in number, while *key/cabinets* and *keys/cabinet* conflict. Everything else in the sentence stayed fixed.

The dataset contains 200 sets of four sentences, or 800 sentences total. I used 100 sets to select heads for the second experiment. The 100 held-out sets used different nouns and sentence frames.

## Experiment 1. Does attention to the subject predict how much a head helps?

For each sentence and head, I measured two things:

- **Subject attention.** At `[MASK]`, what fraction of this head’s attention went to the subject noun? In the example above, this is the weight from `[MASK]` to *key*.
- **Contribution to verb choice.** How much did the correct verb’s lead shrink when I set this head’s output at `[MASK]` to zero? I used the masked position because that is where BERT predicts the verb. The head continued to operate at every other word.

I measured the verb’s lead, or **margin**, by subtracting the other verb’s raw score from the correct verb’s raw score. Those scores are called *logits*. For example, suppose *is* leads *are* by 4 logits in the intact model and by 1 after silencing a head. The head’s removal cost 3 logits of margin. BERT still chose *is*, but removing the head weakened that choice.

I ranked the 144 heads twice on the 200 held-out matching sentences: once by their average attention to the subject, and once by their average margin drop. I compared those rankings using **Spearman’s rank correlation** and repeated the comparison on the 200 held-out conflicting sentences. A high positive correlation would mean that heads paying more attention to the subject also tended to help the correct verb more. My hypothesis predicted a higher correlation under conflict.

## Experiment 2 (graduate component). Can a head’s output transfer subject number?

I selected the three heads whose removal caused the largest average margin drop on development sentences with conflicting nouns. Then I tested each head on the held-out sentences. For example, I gave “The rope by the gates [MASK] old” one head’s output at the mask from “The **ropes** by the gates [MASK] old.” If that output carries plural information that BERT uses, its score for *are* should rise relative to *is*. Reversing the swap should move the score toward *is*.

Two controls help interpret a shift. First, I swapped in a different subject of the **same number**, such as *cable* for *rope*, to see what changing the word alone would do. Second, I repeated the swaps at **three randomly chosen heads from the same layer** as each selected head to see whether other heads at that depth had a similar effect.

## What the experiments found

| Held-out result | Matching nouns | Conflicting nouns |
| --- | ---: | ---: |
| Sentences where BERT preferred the correct verb | 199 of 200 | 190 of 200 |
| Spearman correlation between subject attention and margin drop | 0.041 | 0.069 |

Both correlations were close to zero. Knowing which heads paid the most attention to the subject gave little guidance about which ones helped the correct verb most. The correlation was 0.028 higher under conflict, but the paired 95% bootstrap interval for that difference ranged from −0.029 to 0.059. The data therefore leave open whether conflict strengthens the relationship across sentence frames.

![Each dot represents one head. Rings mark the three heads selected on development sentences.](results/attention_vs_drop.png)

The swaps showed a consistent direction. All 1,200 opposite-number swaps at selected heads (3 heads × 400 sentences) moved the score toward the donor’s verb. The average shift was **1.797 logits**, compared with **0.004** at the random heads. Same-number donors at the selected heads averaged **−0.013** on the same scale. Moving the score need not change the winner: at layer 9, head 5, all 400 opposite-number swaps moved the score as predicted, and 32 changed a correct choice to an incorrect one.

## Run the project

Use Python 3.12. Open a terminal in the folder containing this README. On macOS or Linux, create an environment and install the dependencies once:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**To reproduce the tables and figures from the included model outputs**, run:

```bash
python analyze.py
```

This runs offline after setup. It prints the main estimates and writes the tables and two figures to `results/`. The two figures are [attention versus margin drop](results/attention_vs_drop.png) and [the effects of swapping head outputs](results/patch_effects.png).

**To rerun BERT itself**, use a new output folder for both commands:

```bash
python experiment.py --out rerun
python analyze.py --out rerun
```

The first command downloads the [pinned BERT checkpoint](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) on first use. To use a local copy, add `--checkpoint PATH` to that command. The reference run used a CPU, four threads, 32-bit floating point and dropout disabled. Run `python experiment.py --help` for device and thread options.

## Where to look in the code

| File | What it does |
| --- | --- |
| [stimuli.py](stimuli.py) | Defines the nouns and sentence frames. `generate()` makes one row for each sentence. |
| [experiment.py](experiment.py) | Runs BERT, removes one head at a time, chooses heads using development data and runs the held-out swaps. `donor_rows()` shows exactly how each recipient gets its two donors. |
| [analyze.py](analyze.py) | Computes intact accuracy, compares the two head rankings, summarizes the swaps and draws the figures. `main()` runs these steps in order. |
| [requirements.txt](requirements.txt) | Lists the Python packages and versions used for the reference run. |

## Reading the results files

Start with [summary.json](results/summary.json) for the main estimates and intervals. To trace one prediction, open [baseline.csv](results/baseline.csv), choose a held-out sentence (split `test`), and look up its row number in [patches.csv](results/patches.csv). There, `row` identifies the recipient and `source_row` identifies the donor. Both count from zero, excluding the header. A positive `shift` always means the score moved toward the verb for the opposite of the recipient’s number.

| File under `results/` | Contents |
| --- | --- |
| `stimuli.csv` | All 800 sentences. A number code of 0 means singular and 1 means plural. The intervening noun is called the *attractor* in the code. |
| `baseline_cells.csv` | Accuracy counts and average margins for each subject/attractor number combination. |
| `heads.csv`, `within_layer.csv` | Each head’s mean subject attention and margin drop, plus rank correlations within each layer. |
| `selection.json` | The three selected heads and their random controls. This file uses Python indices starting at 0. The report, CSV head labels and `summary.json` count from 1. |
| `patch_heads.csv` | Signed and absolute shifts for each selected head and its controls, including the fraction of recipients whose prediction flipped from correct to incorrect. |
| `subgroups.csv`, `patch_subgroups.csv` | Results broken down by subject number, phrase length and individual sentence frame. The swap file also includes matching versus conflicting recipients. |
| `raw/dev-00.npz` through `raw/test-09.npz` | One file per frame. Each contains the intact score for *are* minus the score for *is* (`log_odds`), subject attention (`attention`) and the margin drop after ablation (`drop`). The last two arrays have dimensions 40 sentences × 12 layers × 12 heads. |

Each selected head has three randomly sampled controls from its own layer (seed 363). The 95% intervals use 5,000 bootstrap samples (seed 364). Each sample draws ten held-out frames with replacement, keeping all sentences and heads from a frame together. The intervals describe variation across these frames for this model and vocabulary.

## Related research

- [Devlin et al. (2019), BERT](https://aclanthology.org/N19-1423/)
- [Clark et al. (2019), What Does BERT Look at?](https://aclanthology.org/W19-4828/)
- [Lin, Tan and Frank (2019), Open Sesame](https://aclanthology.org/W19-4825/)
- [Finlayson et al. (2021), Causal Analysis of Syntactic Agreement Mechanisms](https://aclanthology.org/2021.acl-long.144/)
