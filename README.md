# Meta-PPO: A Few-Shot Meta-Reinforcement Learning Framework for Personalized News Recommendation

**Authors:** Swathi Edem and B. V. Ram Naresh Yadav

This repository accompanies the Meta-PPO research manuscript. It contains Google Colab notebooks, saved experimental results, and reproducibility records for few-shot personalized news recommendation on MIND and EB-NeRD.

## Overview

Meta-PPO integrates fixed sentence-transformer article embeddings, attention-based user-history encoding, supervised click-based ranking initialization, first-order support-query adaptation of a fast user-projection layer, and clipped Proximal Policy Optimization (PPO).

The recommendation environment replays logged impressions. Actions can update the constructed click history but do not change the future logged candidate stream.

The evaluation compares PPO-only, Supervised+PPO, Meta-PPO without supervised initialization, and Full Meta-PPO, as well as controlled shared-embedding supervised baselines.

Additional analyses investigate:

- Few-shot support-set size
- Test-time adaptation
- Candidate-set capacity
- Reward sensitivity
- Computational efficiency
- User-history stratification
- Qualitative ranking improvements and failures

## Repository Contents

The links below reflect the current filenames. Notebook roles are identified by their contents rather than their filenames.

| Notebook | Purpose |
| --- | --- |
| [Meta_PPO_MIND.ipynb](notebooks/Meta_PPO_MIND.ipynb) | Main MIND implementation |
| [Meta_PPO_EBNeRD.ipynb](notebooks/Meta_PPO_EBNeRD.ipynb) | Main EB-NeRD implementation |
| [Meta_PPO_Additional_Experiments.ipynb](notebooks/Meta_PPO_Additional_Experiments.ipynb) | Additional reviewer experiments on both datasets |

### Experimental Result Directories

| Directory | Contents |
| --- | --- |
| [MIND](results/MIND/) | Main seed-level results, performance summaries, support-size analysis, and original statistical tests |
| [EB-NeRD](results/EB-NeRD/) | Main seed-level results, performance summaries, support-size analysis, and original statistical tests |
| [Reviewer Experiments](results/reviewer_experiments/) | Five-seed ablation, statistical analysis, sensitivity experiments, computational profiling, supervised baselines, and user-history stratification |
| Qualitative Analysis | Ranking improvement and failure cases; detailed user-level records are intended for private verification pending redistribution checks |
| [Reproducibility](reproducability/) | Environment information, checkpoint manifests, and experiment coverage |

## Datasets

The framework is evaluated using two publicly available news recommendation datasets.

### MIND

The Microsoft News Dataset provides news articles, user interaction histories, candidate impressions, and click labels.

Official website: https://msnews.github.io/

### EB-NeRD

The Ekstra Bladet News Recommendation Dataset provides Danish news articles, user histories, and impression-level interaction logs.

Official website: https://recsys.eb.dk/

The original datasets must be obtained from their official sources in accordance with their respective access and redistribution conditions.

## Dataset and Google Drive Configuration

The notebooks use the following default Google Drive layout. Users should modify the paths according to their local or Google Colab environment.

```text
MyDrive/
  news_dataset/
    mind/
      train/
        news.tsv
        behaviors.tsv

    ebnerd/
      articles.parquet
      train/
        history.parquet
      validation/
        history.parquet
      cache/
        train_user_impressions.pkl.gz
        val_user_impressions.pkl.gz

  news_research/
    mind_meta_ppo_corrected/

    ebnerd_meta_ppo_corrected/
      shared/
      paper/

    meta_ppo_reviewer_revision/
```

The EB-NeRD implementation expects prepared impression caches or compatible prepared subset files.

These impression caches must be generated from the original logged data before a fresh execution. The current notebook does not provide a complete raw-behavior-to-cache preparation pipeline.

Cached article embeddings and article-index mappings must correspond to the same article catalogue and sentence-transformer encoder.

Do not load untrusted pickle or PyTorch checkpoint files.
### Configurable Paths

The implementation notebooks support configurable
Google Drive paths through environment variables.

By default, the notebooks use the following locations:

```python
METAPPO_DRIVE_ROOT = "/content/drive/MyDrive"

METAPPO_NOTEBOOK_DIR = (
    "/content/drive/MyDrive/"
    "Meta-PPO-News-Recommendation/notebooks"
)
```

Place all three implementation notebooks in the
specified notebook directory.

To use alternative locations, execute the following
configuration cell before the relevant experiment:

```python
import os

os.environ["METAPPO_DRIVE_ROOT"] = (
    "/content/drive/MyDrive"
)

os.environ["METAPPO_NOTEBOOK_DIR"] = (
    "/content/drive/MyDrive/"
    "Meta-PPO-News-Recommendation/notebooks"
)
```

The dataset and experimental output directories
are resolved relative to the configured Google
Drive root.
## Software Requirements

The implementation was developed using Python, PyTorch, and Google Colab with GPU acceleration.

The principal Python libraries include:

- PyTorch
- NumPy
- pandas
- sentence-transformers
- scikit-learn
- SciPy
- statsmodels
- tqdm
- matplotlib
- nbformat
- pyarrow
- fastparquet
- psutil

The notebooks contain installation cells for their required dependencies.

The export environment and package versions are documented in:

[requirements_export_runtime.txt](reproducability/requirements_export_runtime.txt)

These versions describe the environment used during the reproducibility export rather than a verified historical training environment.


Install the required Python dependencies using:

```bash
pip install -r requirements.txt
```

For Google Colab execution, the notebooks include
the relevant package installation cells.
A GPU-enabled runtime is recommended for training.


## Proposed Methodology

The Meta-PPO framework consists of the following stages.

### Stage 1: Semantic Article Representation

News articles are represented using precomputed sentence-transformer embeddings.

The article representations are retained across the supervised learning, meta-learning, and reinforcement learning stages.

### Stage 2: Supervised Initialization

The recommendation model is initialized using impression-level click labels.

Weighted binary cross-entropy is employed to learn candidate relevance before reinforcement learning optimization.

### Stage 3: Few-Shot Meta-Learning

Each user is treated as a separate adaptation task.

Chronological user interactions are divided into support and query sets.

The support interactions are used to adapt the fast user-projection layer, while the query interactions are used to calculate the outer-loop meta-learning loss.

Only the fast projection parameters are updated during individual user adaptation.

### Stage 4: PPO Optimization

The adapted user representation is used for impression-level candidate scoring.

PPO optimizes the recommendation policy using rewards derived from logged click feedback.

The reward values are:

- Clicked article: +1.0
- Unclicked article: -0.05

The environment advances through chronological logged impressions.

### Stage 5: Held-Out Evaluation

The trained models are evaluated on user-disjoint held-out interaction data.

Recommendation performance is measured using HR@5, NDCG@5, MRR@5, and impression-level AUC.

## Main Experimental Configuration

| Parameter | Configuration |
| --- | --- |
| Main training seeds | 11, 22, 33, 44, 55 |
| Main evaluation seed | 2026 |
| Article embedding dimension | 384 |
| User latent dimension | 128 |
| Number of attention heads | 4 |
| Maximum user history length | 50 |
| Meta-training support size | 5 |
| Meta-training query size | 5 |
| MIND candidate capacity | 10 |
| EB-NeRD candidate capacity | 20 |
| Supervised optimization steps | 2,000 |
| Supervised learning rate | 2e-4 |
| Meta-learning epochs | 5 |
| Inner-loop gradient updates | 1 |
| Inner-loop learning rate | 1e-2 |
| Outer-loop learning rate | 1e-4 |
| PPO training episodes | 7,000 |
| PPO learning rate | 5e-5 |
| Discount factor | 0.99 |
| GAE parameter | 0.95 |
| PPO clipping coefficient | 0.2 |
| PPO optimization epochs | 3 |
| PPO minibatch size | 64 |
| Maximum training trajectory | 200 steps |
| Main evaluation users | 1,000 per dataset |
| Maximum evaluation trajectory | 50 steps |

The original main notebooks specify three ablation seeds.

The additional reviewer experiments extend the component-wise ablation analysis to five independent training seeds.

The unclicked-reward sensitivity analysis uses three training seeds.

The candidate-size sensitivity analysis uses three evaluation seeds for each of five independently trained models.

## Execution Instructions

### Step 1: MIND Experiments

Open the following notebook in Google Colab:

[Meta_PPO_MIND.ipynb](notebooks/Meta_PPO_MIND.ipynb)

1. Select a GPU runtime.
2. Mount Google Drive.
3. Configure the dataset and output paths.
4. Execute the data preparation and embedding-generation cells.
5. Use the debug configuration for an initial execution check.
6. Select the paper configuration for the complete experiments.
7. Retain the generated checkpoints and evaluation results.

The debug and paper configurations are selected using:

```python
RUN_MODE = "debug"
```

or:

```python
RUN_MODE = "paper"
```

### Step 2: EB-NeRD Experiments

Open the following notebook:

[Meta_PPO_EBNeRD.ipynb](notebooks/Meta_PPO_EBNeRD.ipynb)

This notebook contains the main EB-NeRD implementation.

1. Select a GPU runtime.
2. Mount Google Drive.
3. Configure the dataset paths.
4. Ensure that the required impression caches or prepared subsets are available.
5. Generate or load the corresponding article embeddings.
6. Execute the required training and evaluation sections.
7. Retain the trained model checkpoints and experimental results.

The paper-mode outputs are stored under:

```text
news_research/ebnerd_meta_ppo_corrected/paper/
```

### Step 3: Additional Experiments

Open the following notebook:
[Meta_PPO_Additional_Experiments.ipynb](notebooks/Meta_PPO_Additional_Experiments.ipynb)

This notebook contains the additional experiments conducted on MIND and EB-NeRD.

Update the source notebook paths and configuration variables before execution.

The relevant configuration variables include:

```python
MIND_NOTEBOOK
EBNERD_NOTEBOOK
SOURCE_NOTEBOOK
SOURCE_PATHS
```

Execute the required experiment sections in dependency order.

Some experimental sections are intended to run separately in fresh Google Colab runtimes because of their memory requirements.

Existing compatible checkpoints can be reused for evaluation-only experiments.

The current notebooks contain original research paths and cached-artifact dependencies. A clean end-to-end execution from the raw datasets has not been independently verified.

## Experimental Evaluation

The following evaluation metrics are employed.

| Metric | Description |
| --- | --- |
| HR@5 | Measures whether at least one clicked article appears within the top five recommendations |
| NDCG@5 | Measures ranking quality while assigning greater importance to higher-ranked relevant articles |
| MRR@5 | Measures the reciprocal rank of the first relevant article within the top five positions |
| AUC | Measures discrimination between clicked and unclicked candidate articles |

## Main Experimental Results

The main performance comparisons are available in the following directories:

- [MIND Results](results/MIND/)
- [EB-NeRD Results](results/EB-NeRD/)

These directories contain individual training-seed results, aggregated performance summaries, support-size analyses, and original statistical test outputs.

For the revised five-seed ablation and paired statistical comparisons, refer to the additional reviewer experiment results rather than relying exclusively on the original three-seed ablation or original significance tests.

## Additional Experimental Analyses

| Experiment | Result Directory |
| --- | --- |
| Five-seed ablation and statistical analysis | [Results](results/reviewer_experiments/Five-seed%20ablation%20and%20statistical%20analysis/) |
| Test-time adaptation | [Results](results/reviewer_experiments/Test-time%20adaptation/) |
| Candidate-size sensitivity | [Results](results/reviewer_experiments/Candidate-size%20sensitivity/) |
| Unclicked reward sensitivity | [Results](results/reviewer_experiments/Unclicked%20reward%20sensitivity/) |
| Computational efficiency | [Results](results/reviewer_experiments/Computational%20efficiency/) |
| Controlled supervised baselines | [Results](results/reviewer_experiments/Controlled_supervised_baseline_results/) |
| User-history stratification | [Results](results/reviewer_experiments/User-history%20stratification/) |
| Offline evaluation protocol | [Results](results/reviewer_experiments/Offline%20evaluation%20protocol/) |

The archived scores reflect the original experimental evaluation implementation.

The NDCG implementation requires verification against the standard full-candidate ideal DCG definition, particularly for impressions containing multiple clicked articles. Affected metrics should be recomputed consistently before final release.

## Reproducibility

The repository includes saved experimental outputs and reproducibility records.

The available supporting files include:

| File | Description |
| --- | --- |
| [environment_manifest.json](reproducability/environment_manifest.json) | Software and export environment information |
| [requirements_export_runtime.txt](reproducability/requirements_export_runtime.txt) | Package versions in the export runtime |
| [checkpoint_manifest_sha256.csv](reproducability/checkpoint_manifest_sha256.csv) | Primary checkpoint verification records |
| [additional_checkpoint_manifest.csv](reproducability/additional_checkpoint_manifest.csv) | Additional experimental checkpoint records |
| [experiment_coverage.csv](reproducability/experiment_coverage.csv) | Recorded experiment coverage |

The checkpoint manifests describe artifact availability at the time of export.

They do not establish that all trained model checkpoints are distributed within this repository.

Missing checkpoints must be recovered from the original experimental storage or regenerated using the corresponding training configuration.

## Scope and Limitations

The experimental environment is based on offline impression replay.

The reported evaluation measures agreement with logged click feedback rather than causal improvements in actual online user engagement.

The complete Meta-PPO framework achieves higher reported mean ranking performance than PPO-only on both datasets. However, supervised initialization accounts for most of the observed performance improvement.

The incremental contribution of meta-learning remains statistically inconclusive under the reported experimental conditions.

Test-time gradient adaptation provides limited additional aggregate performance benefit.

Differences in sentence-transformer encoders, candidate-set capacities, and dataset characteristics restrict direct cross-dataset performance comparisons.

The use of five independent training seeds also limits the statistical power of paired non-parametric tests.

## Data Availability

The datasets used in this research are available from their respective official sources.

- MIND: https://msnews.github.io/
- EB-NeRD: https://recsys.eb.dk/

Users are responsible for complying with the corresponding dataset access and usage conditions.

## Code Availability

This repository contains the implementation notebooks, archived experimental results, and reproducibility records associated with the Meta-PPO research manuscript.

## License

The source code license is provided in the [LICENSE](LICENSE) file.

The source code license does not grant redistribution rights over third-party datasets or derived user-level interaction records.

## Citation

If you use this implementation in your research, please acknowledge the corresponding research manuscript:

Edem, S., and Yadav, B. V. R. N.

*Meta-PPO: A Few-Shot Meta-Reinforcement Learning Framework for Personalized News Recommendation.*

Research manuscript.

Publication details and DOI will be added when available.
