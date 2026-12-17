# TabFM-Logit

Code for the NeurIPS 2026 paper **Embedding Foundation Model Predictions in Discrete-Choice Models with Structural Guarantees** (Yingshuo Wang, Xian Sun, Yanhang Li, Zhichao Fan, Zexin Zhuang). [arXiv:2606.26432](https://arxiv.org/abs/2606.26432)

**TabFM-Logit works with any tabular foundation model.** The [table of tested models](#foundation-models-tested) grows as new ones come out.

Tabular foundation models such as TabPFN and Mitra predict discrete choices accurately, but their predictions can violate the economic logic that choice models need: demand that rises with price, negative or implausible willingness-to-pay, probability on unavailable alternatives. TabFM-Logit embeds a foundation model's predicted choice probabilities **q** inside a multinomial logit:

```
V_k(x) = V_k^struct(x) + g_k(q(x))
```

- **Stage 1** fits the structural coefficients of the multinomial logit by maximum likelihood, to convergence, with sign constraints on time and cost, and with g held at zero.
- **Stage 2** freezes them and fits the small correction network g on the foundation model's predictions, which are computed once and held fixed (early stopping on validation NLL).

<p align="center">
  <img src="docs/figures/method.png" width="820" alt="TabFM-Logit architecture. The foundation model's predicted probabilities q are computed once and held fixed, then passed through a small network g (Stage 2). Its output is added to the multinomial logit's sign-constrained utility (Stage 1), and a softmax over the available alternatives gives the choice probabilities.">
</p>

Because q is precomputed, g contributes nothing to any attribute derivative. Trade-off ratios such as the value of time are therefore exactly those of the multinomial logit, and cost monotonicity and zero probability on unavailable alternatives hold by construction. The foundation model contributes accuracy on observed choices.

This repository contains the model, the behavioral audit, every baseline and ablation, and one script per table or figure of the paper.

## Results at a glance

| | Accurate | Demand falls as price rises | Trade-offs you can read off |
|---|---|---|---|
| Multinomial logit (MNL) | ✗ up to 14 pp lower | ✓ never wrong | ✓ ratio of coefficients |
| Raw foundation model | ✓ up to +14 pp | ✗ wrong in up to 59% of cases | ✗ none, probing can be inconclusive |
| **TabFM-Logit** | ✓ almost the same as the raw model | ✓ never wrong | ✓ exactly the MNL's |

Accuracy gaps are on the row-level test splits (paper Table 1). The monotonicity column counts test cases in which an option's predicted probability fails to fall when its cost rises. The worst case is TabPFN on IoT-Wearables, which is monotone on only 40.8% of them.

**Responses to a price change keep the right sign.** Raise one option's cost by 10% and look at its predicted market share. The raw foundation model predicts that the share goes up in 4 of 14 scenarios. The MNL and TabFM-Logit never do (paper Table 3).

<p align="center">
  <img src="docs/figures/result1_price_response.png" width="720" alt="Top: when the price of IoT device 1 rises 10%, the MNL and TabFM-Logit predict its market share falls (by 4.78 and 4.01 points) while the raw TabPFN predicts it rises by 4.37 points. Bottom: across all 14 scenarios, the MNL and TabFM-Logit are wrong in 0 of 14 and the raw foundation model in 4 of 14.">
</p>

**Little accuracy is given up.** On respondents, households and subjects never seen in training, TabFM-Logit beats the MNL by 1.5 to 6.8 percentage points, with every 95% bootstrap interval above zero, and stays within 1.0 point of the raw foundation model (paper Table 2). The lines only connect the five dataset and model cells to guide the eye.

<p align="center">
  <img src="docs/figures/result2_accuracy.png" width="820" alt="Accuracy on people unseen in training for the MNL, the raw foundation model and TabFM-Logit across five dataset and foundation-model cells. TabFM-Logit tracks the raw foundation model closely and sits 1.5 to 6.8 points above the MNL.">
</p>

## Foundation models tested

TabFM-Logit uses a foundation model only through its predicted probabilities, so any model can be plugged in without changing the method. We add new tabular foundation models to this table as they are released. The guarantees hold for every one of them by construction, and the table shows what each adds in accuracy.

<!-- model-table:start (written by tabfm_logit/model_table.py) -->

**5 foundation models, 23 model and dataset cells.** TabFM-Logit beats the multinomial logit in 23 of 23, with the 95% interval above zero in 23. Demand falls as price rises in 100% of cases for TabFM-Logit with every model, against 41 to 61% for the raw models on IoT-Wearables.

Test accuracy (%) on people the model has not seen: raw model → **TabFM-Logit**, then the gain over the multinomial logit in points with its 95% interval.

| Foundation model | Released | Access | Swissmetro, new respondents | LPMC, new households | IoT-Wearables, new subjects | Raw model: demand falls as price rises (IoT-Wearables) |
|---|---|---|---|---|---|---|
| [TabPFN-4](https://priorlabs.ai/blog-posts/tabpfn-4)<sup>d</sup><sup>e</sup> | 2026-12 | hosted only | 73.0 → **70.9**<br>+6.2 [+3.2, +9.2] | 74.6 → **73.7**<br>+2.0 [+1.4, +2.5] | 67.8 → **67.1**<br>+4.4 [+2.1, +6.8] | 43% |
| [Mitra v2](https://arxiv.org/abs/2609.04540)<sup>b</sup> | 2026-09 | public weights | 72.3 → **71.8**<br>+7.1 [+4.0, +10.3] | 74.2 → **73.3**<br>+1.5 [+0.9, +2.1] | 66.9 → **66.5**<br>+3.7 [+1.8, +5.8] | 61% |
| [TabPFN-3.5](https://arxiv.org/abs/2609.17895) | 2026-09 | public weights, non-commercial license | 71.7 → **70.5**<br>+5.8 [+2.9, +9.0] | 74.2 → **73.5**<br>+1.8 [+1.3, +2.3] | 67.7 → **66.7**<br>+3.9 [+1.8, +6.2] | 41% |
| [Mitra](https://huggingface.co/autogluon/mitra-classifier)<sup>a</sup> | 2025-06 | public weights | 69.8 → **70.5**<br>+5.7 [+2.6, +9.2] | 73.8 → **73.2**<br>+1.5 [+0.9, +2.1] | 67.1 → **66.1**<br>+3.3 [+1.4, +5.2] | 46% |
| [TabPFN v2](https://doi.org/10.1038/s41586-024-08328-6)<sup>c</sup> | 2025-01 | public weights | 72.5 → **71.6**<br>+6.8 [+3.7, +10.1] | n/a | 67.0 → **66.4**<br>+3.6 [+1.7, +5.6] | 41% |
| *Multinomial logit, for reference* |  |  | 64.8 | 71.7 | 62.8 | 100% |
| *RUMBoost (boosted trees, no foundation model), for reference* |  |  | 67.5 | 73.9 | 65.5 | 100% |

<details><summary>Row-level splits, where the same people are in training and test</summary>

| Foundation model | Swissmetro | LPMC |
|---|---|---|
| TabPFN-4<sup>d</sup><sup>e</sup> | 79.2 → **77.5**<br>+14.0 [+11.6, +16.2] | 80.3 → **77.4**<br>+6.5 [+5.9, +7.1] |
| Mitra v2<sup>b</sup> | 77.2 → **76.6**<br>+13.1 [+10.8, +15.3] | 74.3 → **73.0**<br>+2.2 [+1.7, +2.6] |
| TabPFN-3.5 | 82.4 → **79.9**<br>+16.3 [+14.0, +18.6] | 81.5 → **78.6**<br>+7.7 [+7.1, +8.3] |
| Mitra<sup>a</sup> | 77.7 → **76.2**<br>+12.6 [+10.4, +14.8] | 74.2 → **72.9**<br>+2.1 [+1.7, +2.5] |
| TabPFN v2<sup>c</sup> | 76.2 → **74.9**<br>+11.3 [+9.2, +13.5] | n/a |
| *Multinomial logit, for reference* | 63.6 | 70.8 |
| *RUMBoost (boosted trees, no foundation model), for reference* | 67.4 | 73.7 |

</details>

<sup>a</sup> Fine-tuned on each context by AutoGluon's defaults, as in the paper.<br>
<sup>b</sup> In context, no gradient steps.<br>
<sup>c</sup> Not run on LPMC, whose context (about 69,000 rows) is outside its supported size.<br>
<sup>d</sup> Not downloadable when tested in December 2026. Anyone can run it with a Prior Labs account, and the data goes to their servers.<br>
<sup>e</sup> Cross-fitting folds on IoT-Wearables grouped by subject. The other rows use the paper's folds.<br>

Last updated 2026-12-17.

<!-- model-table:end -->

### Adding a model

1. Register the model in `tabfm_logit/fm/new_model.py`: one function that returns `fit(X, y) -> predict(Q)`.
2. Compute its predictions. On `iot_wearables`, add `--group-folds`.
   ```bash
   for ds in swissmetro_resp lpmc_hh swissmetro lpmc; do python -m tabfm_logit.fm.new_model --model NAME --dataset $ds --audit --resume; done
   python -m tabfm_logit.fm.new_model --model NAME --dataset iot_wearables --group-folds --audit --resume
   ```
3. Train TabFM-Logit on them (CPU, minutes):
   ```bash
   PARALLEL=6 bash scripts/train_new_model.sh NAME
   ```
4. Add the row:
   ```bash
   python -m tabfm_logit.model_table add --model NAME --name "Display name" --released YYYY-MM --url LINK --access "public weights"
   ```

To request a model, open an issue.

## Installation

The CPU steps (data, training, counterfactuals, tables) need Python 3.10 or later and:

```bash
pip install -r requirements.txt
```

The foundation-model steps (2, 3 and 5 below) run in a separate GPU environment (Python 3.12, CUDA). Install the packages in this order. TabPFN is installed without dependency resolution because its version pins conflict with AutoGluon's:

```bash
pip install "autogluon.tabular[mitra]==1.5.0"
pip install --no-deps "tabpfn==2.2.1"
pip install eval-type-backport "tabpfn-common-utils[telemetry-interactive]" pydantic pydantic-settings
pip install "scikit-learn==1.6.1"
```

Mitra and TabPFN download their model weights on first use; see their licenses. TabPFN predicts in context with no gradient steps. Mitra runs with AutoGluon's defaults, which fine-tune it on each context for up to 50 gradient steps before it predicts.

Models added after the paper have their own package versions, listed in `tabfm_logit/fm/new_model.py`. The RUMBoost baseline (`tabfm_logit/run_rumboost.py`) also needs its own environment: copy the `rumboost/` folder of [big-ucl/rumboost](https://github.com/big-ucl/rumboost) (commit 068070f) into it next to `lightgbm==4.5.0`, `torch`, `scikit-learn`, `pandas` and `pyarrow`.

## Data

The three datasets are public. Download them into `data/raw/` under these names:

| File | Dataset | Source |
|---|---|---|
| `swissmetro.dat` | Swissmetro stated-preference survey (Bierlaire et al., 2001) | [Biogeme data page](https://transp-or.epfl.ch/biogeme-3.2.8/data.html); also [here](https://raw.githubusercontent.com/timothyb0912/pylogit/master/examples/data/swissmetro.dat) |
| `lpmc.dat` | London Passenger Mode Choice (Hillel et al., 2018) | [Biogeme data page](https://transp-or.epfl.ch/biogeme-3.2.8/data.html) |
| `IoT_DCE_Wearables-PLOS_ONE.dta` | IoT-Wearables choice experiment (Johnson et al., 2020) | [UCL Research Data Repository](https://rdr.ucl.ac.uk/articles/dataset/Internet_of_Things_Discrete_Choice_Experiment_Wearables_data/11568759) |

`python -m tabfm_logit.data --dataset all` builds every split and warns if a raw file's SHA-256 differs from the file used in the paper (checksums in `tabfm_logit/data.py`). The splits are 70/15/15:

- **swissmetro, lpmc:** row-level splits, stratified by the chosen alternative.
- **iot_wearables:** split by subject.
- **swissmetro_resp, lpmc_hh:** the same rows split by respondent and by household, so that no person appears in more than one split.

## Reproducing the paper

Run from the repository root, in order. Outputs go to `results/`.

| Step | Script | Hardware | What it does |
|---|---|---|---|
| 1 | `scripts/1_prepare_data.sh` | CPU, minutes | builds all splits |
| 2 | `scripts/2_fm_predictions.sh` | GPU | Mitra and TabPFN predictions: one fit on train plus validation, cross-fitted (5 folds; group folds on the grouped splits), and restricted-context runs for ablation A4 |
| 3 | `scripts/3_audit_raw_fm.sh` | GPU | behavioral audit of the raw foundation models |
| 4 | `scripts/4_train.sh` | CPU, parallel | TabFM-Logit (10 training-bootstrap replicates per cell), its ablations, the feature-augmented MNL, monotonic neural network, TasteNet, knowledge distillation, fixed-q counterfactuals |
| 5 | `scripts/5_frontier.sh` | GPU | recomputed and partial q: refits each foundation model once and evaluates perturbed inputs (`--save-q` / `--load-q` split the GPU and CPU parts) |
| 6 | `scripts/6_paper.sh` | CPU, minutes | prints every table and quoted number, and writes the figure |

The full pipeline took roughly 20 GPU-hours and 30 CPU-hours. TabPFN is not run on LPMC, whose train+validation context is outside TabPFN's supported size range.

Where each result comes from (`paper/`):

| Paper | Script |
|---|---|
| Table 1, Section 5.1–5.2 numbers | `table1_headline.py` |
| Table 2 | `table2_grouped.py` |
| Section 5.2 intervals, Appendix F | `intervals.py` |
| Table 3 | `table3_counterfactual.py` |
| Table 4, Appendix H | `table4_frontier.py` |
| Section 6, Appendix B.1 and I tables | `ablations.py` |
| Figure 1 (ablation A4) | `figure_degradation.py` |
| Section 7 calibration, Appendix D | `calibration_appendix.py` |
| Section 5.2 baselines, Appendices E and G | `baselines_appendix.py` |
| Section 4 split statistics | `data_stats.py` |

The foundation-model predictions in the paper were produced with the GPU environment above, and training ran single-threaded on CPU. With `requirements.txt`, re-running the TabFM-Logit runs on cross-fitted q gives results identical to the paper's (checked on a sample of runs). Other runs, such as the TasteNet and monotonic-network baselines, can differ slightly across PyTorch versions and hardware. Every bootstrap interval uses 2,000 resamples from a generator seeded with 0.

**Correction (December 2026).** The feature-augmented MNL baseline is now fitted over its coefficients with bounds. The earlier fit stopped at a false zero of the cost coefficient in 7 of 50 replicates. Its cost coefficient reaches zero in 9 of 50 replicates, not 16, and three of its trade-off entries in Table 1 change (TabPFN on Swissmetro: undefined, IoT-Wearables: 14.3/7.1 for Mitra and 6.4/10.5 for TabPFN). Its accuracy, every TabFM-Logit result and the conclusions do not change. The NeurIPS proceedings and the arXiv versions up to v3 have the earlier values.

## Using TabFM-Logit on your own data

TabFM-Logit needs a structural specification and the foundation model's predicted probabilities for the training, validation and test rows. The specification is a module with `utilities(X) -> (N, K)`, `get_betas()` and `get_trade_off_ratio()`; see `tabfm_logit/baselines/mnl.py`. Training-row predictions should be cross-fitted, so no row's prediction comes from a model that saw its label.

```python
from tabfm_logit.adapter import train_two_stage

model = train_two_stage(
    "my_data", X_train, y_train, q_train, X_val, y_val, q_val,
    mnl=(MyMNL, n_alternatives), seed=0, bootstrap=False,
)
probs = model.predict_proba_np(X_test, q_test)
ratios = model.mnl.get_trade_off_ratio()   # identical to the Stage 1 multinomial logit's
```

To audit any predictor (monotonicity, finite-difference trade-off ratios, availability leak), use `tabfm_logit.audit.audit(predict_fn, dataset, X_test)` with a dataset configuration in `tabfm_logit/audit.py`.

## Repository layout

```
tabfm_logit/
  data.py               raw files -> splits
  adapter.py            TabFM-Logit model and two-stage / joint training
  train.py              training CLI for TabFM-Logit and its ablations
  audit.py              behavioral audit
  audit_fm.py           audit of a raw foundation model
  calibration.py        ECE and post-hoc calibrators
  counterfactual.py     fixed-q aggregate-share counterfactuals
  frontier.py           recomputed and partial q
  predictions.py        foundation-model prediction files
  fm/                   Mitra and TabPFN runners and refits; new_model.py for later models
  model_table.py        the table of foundation models in this README
  baselines/            multinomial logit, feature-augmented MNL, monotonic NN, TasteNet
  run_*.py              baseline training CLIs (feature-augmented MNL, monotonic NN, TasteNet, RUMBoost, distillation)
scripts/                the reproduction pipeline
paper/                  one script per table or figure
```

## Citation

```bibtex
@inproceedings{wang2026tabfmlogit,
  title     = {Embedding Foundation Model Predictions in Discrete-Choice Models with Structural Guarantees},
  author    = {Wang, Yingshuo and Sun, Xian and Li, Yanhang and Fan, Zhichao and Zhuang, Zexin},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

Apache 2.0 (see `LICENSE`).
