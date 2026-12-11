# Scalable product duplicate detection with LSH

Code for the paper on scalable duplicate detection of TVs offered by four webshops (Amazon,
Newegg, Best Buy, TheNerds). The title of each product is parsed into a set of normalised
`attribute:value` tokens (brand, size, resolution, …, plus `title:` tokens for the remaining
words that mix letters and digits). Tokens that most products share are dropped. Parsing the
key-value pairs into the same kind of tokens was tested too, but made the results worse. MinHash and Locality-Sensitive Hashing (both implemented from scratch, no
LSH library) then select candidate pairs, and a classifier decides which candidates are
duplicates. Everything is evaluated with bootstrapping (10 bootstraps, out-of-sample test sets),
on pair completeness, pair quality, F1\* and F1 against the fraction of comparisons. It is
compared with the LSH representations of MSMP [6] and MSMP+ [7].

## 1. Running the code

**Requirements:** [uv](https://docs.astral.sh/uv/) (it installs the right Python, 3.12+, and
the exact package versions from `uv.lock`).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                                # macOS / Linux
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows
```

**Setup** (from the repository root):

```bash
git clone https://github.com/the-quma/text_mining_and_recommender_systems.git
cd text_mining_and_recommender_systems
uv sync

# Download the dataset into data/ (it is not in the repository)
mkdir -p data
curl -L -o data/TVs-all-merged.zip https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip
unzip data/TVs-all-merged.zip -d data/      # must give data/TVs-all-merged.json
```

**Run** (one command, about 15 minutes; all output goes to `results/`):

```bash
uv run python -m text_mining_and_recommender_systems.main
```

Then, for the paper (`report/main.tex`), make its figure and compile it:

```bash
uv run python -m text_mining_and_recommender_systems.paper_figures   # writes report/figures/
cd report && latexmk -pdf main.tex                                    # needs a LaTeX installation
```

Optionally, to inspect the loaded data (one row per offer, one column per key):

```bash
uv run python -m text_mining_and_recommender_systems.data
```

`main` runs every experiment of the paper in order, on the same 10 bootstraps. Its outputs:

| Step | What it does | Output in `results/` |
|---|---|---|
| 1 | Token statistics: tokens per product, and the mean Jaccard similarity of duplicate and other pairs before and after removing common tokens | `token_statistics.csv` |
| 2 | Full method (LSH + classifier, tuned on train, scored on test) on our title tokens, and on the tested alternatives: key-value tokens only, key-value + title tokens | `runs_title.csv`, `runs_features.csv`, `runs_features_title.csv` |
| 3 | The same with the LSH input of MSMP and MSMP+ (the classifier uses our title tokens) | `runs_msmp.csv`, `runs_msmp_plus.csv` |

**Choosing the representation.** `main` always runs all three, so the comparison in the paper
needs no extra steps. To build token sets yourself, `token_sets` in `tokens.py` takes two flags:

```python
from text_mining_and_recommender_systems.data import load_data
from text_mining_and_recommender_systems.tokens import token_sets

df = load_data()
title_only = token_sets(df)                                       # our method (default)
features_only = token_sets(df, use_title=False, use_features=True)
features_and_title = token_sets(df, use_title=True, use_features=True)
```

To run the full method on one of them, pass the sets to `run_full_method(df, sets)` in `main.py`.

Each `runs_*.csv` has one row per bootstrap and LSH setting (bands × rows), with pair
completeness, pair quality, F1\*, precision, recall and F1. Results are reproducible: all
randomness (bootstrap samples, MinHash hash functions) uses fixed seeds.

## 2. Files

All code is in `src/text_mining_and_recommender_systems/`.

| File | Purpose |
|---|---|
| `main.py` | Runs all experiments (see the table above) and writes the CSVs to `results/`. |
| `data.py` | Loads the JSON into a DataFrame: one row per offer (indexed by model ID), with every key of `featuresMap` as its own column. |
| `constants.py` | The dataset path and `FEATURE_MAP` (tested alternative, not in the final method): for every key, the parser that turns its value into tokens (or `None` if the key is not used). Keys for the same property in different shops share a parser, so their tokens match. |
| `feature_parsers.py` | The parsers used by `FEATURE_MAP` (tested alternative); `title_parser.py` reuses a few. They normalise units, numbers and wording into tokens such as `hdmi:3`, `size:46` or `vres:1080`. |
| `title_parser.py` | Our representation: parses the title into tokens such as `brand:lg`, `size:46`, `vres:1080`, `refresh:120`, plus `title:` tokens for the remaining words that mix letters and digits, such as `title:un46es6580`. |
| `tokens.py` | Builds one token set per product from the title (and optionally the key-value pairs), and removes tokens that occur in more than a given fraction of the products. |
| `minhash.py` | MinHash: compresses each token set into a signature with random hash functions `(a·x + b) mod p`. |
| `lsh.py` | LSH: splits the signatures into bands and returns every pair that matches in at least one band. |
| `evaluation.py` | The gold-standard duplicate pairs (from the model IDs), and the mean Jaccard similarity of duplicate and other pairs. |
| `bootstrap.py` | Bootstrap train/test splits. |
| `classify.py` | Decides whether a candidate pair is a duplicate: not if both come from the same shop or have different brands; otherwise if the Jaccard similarity of their token sets reaches a threshold tuned on the training set. |
| `duplicate_detection.py` | One bootstrap of the full method: tunes the common-token cut-off and the Jaccard threshold on the training set, then scores pair completeness, pair quality, F1\*, precision, recall and F1 on the test set. |
| `baselines.py` | Re-implementation of the LSH input of MSMP [6] (title model words) and MSMP+ [7] (title and value model words), for the comparison in step 3. |
| `paper_figures.py` | Makes the figure of the paper (PC, PQ, F1\* and F1 of MSMP, MSMP+ and ours) from the CSVs in `results/`, sized for the LNCS page. |

## 3. Notes

- The `modelID` is only used to evaluate (and, within training sets, to tune). It is never
  used to find duplicates.
- The comparison in step 3 uses only the *LSH representations* of MSMP and MSMP+. MinHash, LSH,
  the bootstrap splits and the classifier are ours and identical for all three, so only the LSH
  input differs. The original papers use MSM as the final step, which is not re-implemented here.
- Development tools: `uv run ruff check src`, `uv run ruff format src` and `uv run pyright src`.

## References

[6] I. van Dam, G. van Ginkel, W. Kuipers, N. Nijenhuis, D. Vandic, F. Frasincar. Duplicate
detection in web shops using LSH to reduce the number of computations. SAC 2016, pp. 772–779.

[7] A. Hartveld, M. van Keulen, D. Mathol, T. van Noort, T. Plaatsman, F. Frasincar,
K. Schouten. An LSH-based model-words-driven product duplicate detection method. CAiSE 2018,
LNCS 10816, pp. 149–161.
