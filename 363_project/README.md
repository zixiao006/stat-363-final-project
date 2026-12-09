# Which BERT heads help it choose “is” or “are”?

Consider the sentence “The key near the cabinets [MASK] missing.” The correct verb is **is** because the subject, *key*, is singular. The closer noun, *cabinets*, is plural. This STAT 363 project asks whether the attention heads that give the most weight to *key* also help BERT choose *is*, and whether that relationship gets stronger when the nouns disagree.

## How the experiment works

The model is BERT-base-uncased, with 12 layers and 12 attention heads per layer. Its weights stay fixed. Each sentence has one masked verb. The **margin** is the model’s score for the correct verb minus its score for the other verb. A positive margin means that BERT prefers the correct verb.

Each noun pair appears in four sentences. For the example above, the subjects are *key* and *keys*, and the nearby nouns are *cabinet* and *cabinets*. Changing only one noun at a time separates the effect of subject number from the effect of the nearby noun. The 200 sets give 800 sentences in all. The first 100 sets are used to choose heads. The other 100 use different nouns and sentence frames and are held out for evaluation.

1. **Remove one head’s output.** For each of the 144 heads, record how much attention the masked position gives to the subject. Then set that head’s output at the mask to zero and measure how far the correct verb’s margin falls. Rank the heads by attention and by margin drop. Spearman’s correlation measures how closely those rankings agree.
2. **Swap one head’s output.** Choose the three heads whose removal caused the largest average margin drop on development sentences with conflicting nouns. On a held-out sentence such as “The rope by the gates [MASK] old,” replace one selected head’s output at the mask with its output from the *ropes* version. Does the score move toward *are*? Reverse the swap to test movement toward *is*. Two controls repeat the swap using a different subject of the same number, or using random heads in the same layer.

## What the experiment found

| Held-out result | Matching nouns | Conflicting nouns |
| --- | ---: | ---: |
| Sentences where BERT preferred the correct verb | 199 of 200 | 190 of 200 |
| Rank correlation between subject attention and margin drop | 0.041 | 0.069 |

Subject attention was a weak guide to which heads helped. The observed increase under conflict was 0.028. Its paired 95% bootstrap interval ranged from −0.029 to 0.059, leaving the direction of the difference uncertain. Each dot below represents one head. The rings identify the three heads chosen on the development sentences.

![Subject attention versus the change in verb margin after removing each head](results/attention_vs_drop.png)

The swap gave a clearer result. Every opposite-number swap at a selected head moved the score toward the donor’s verb (3 heads × 400 recipients = 1,200 swaps). The average shift was **1.797 logits**, compared with **0.004** at the random heads. A shift can occur even when BERT still prefers the original verb.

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

Start with [summary.json](results/summary.json) for the main estimates and intervals. To trace one prediction, open [baseline.csv](results/baseline.csv), choose a sentence, and look up its row number in [patches.csv](results/patches.csv). There, `row` identifies the recipient and `source_row` identifies the donor. Both count from zero, excluding the header. A positive `shift` always means the score moved toward the verb for the opposite of the recipient’s number.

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
