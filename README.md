# Fashion Product Classification with Neural Networks

**Deep Learning Project 1 · Team 7 · SRH University Leipzig**

**Team:** Bharadwaj Pulipati · Yaswanth Manikanta Godavarthi

Can a dense neural network (MLP) categorise fashion products from small grey-scale images better than classical machine learning, and is it worth the extra complexity for an online shop?

📄 **Full report:** [`report/final_report.md`](report/final_report.md)

---

## Results at a glance

| Model | Test accuracy | Training time (laptop CPU) | Model size | Products automated at 98% accuracy* |
|---|---|---|---|---|
| Logistic Regression | 84.5% | ≈ 25 s | 0.03 MB | 51% |
| Random Forest (200 trees) | 87.4% | ≈ 50 s | 243 MB | 66% |
| **Neural network (784-256-128-10)** | **89.0%** | **≈ 1 min** | **2.9 MB** | **71%** |

\* Only predictions above a confidence threshold are applied automatically; the rest go to a human.

**Key findings**
- The network is the most accurate model, but only **+1.6 points** over the Random Forest. Its bigger advantage is **automation**: more products can be categorised safely, because its confidence is close to honest.
- **Almost all errors are between tops** (Shirt, T-shirt/top, Pullover, Coat). 3 in 4 mistakes keep the product in the right shop department. Some confident mistakes look like **wrong labels** in the dataset.
- **Hidden dataset bias:** all shoes in Fashion-MNIST face the same direction. **Mirrored ankle boots are recognised 0% of the time.** A 3-pixel shift drops every model below 45%.
- A trustworthy pipeline mattered more than a big network: the first hidden layer, dropout and a learning-rate schedule produced almost all of the improvement; a wider network added nothing.

![Experiment ladder](results/figures/04_experiment_ladder.png)

---

## Approach

| Step | Notebook | What we did |
|---|---|---|
| 1. Understand the data | [`01_data_understanding`](notebooks/01_data_understanding.ipynb) | Class balance, example and average images, category similarity, PCA, pixel values, quality checks (duplicates, leakage), bias and limitations, preprocessing decisions |
| 2. Baselines | [`02_baselines`](notebooks/02_baselines.ipynb) | Most-frequent class, nearest average image, Logistic Regression, Random Forest (3 seeds); accuracy, F1, time, size |
| 3. Sanity checks | [`03_sanity_checks`](notebooks/03_sanity_checks.ipynb) | Label check, leakage check, expected vs. observed initial loss (2.303 vs. 2.302), gradient flow, learning check, **overfitting 16 images**, **shuffled labels**, detecting missing scaling |
| 4. Network development | [`04_mlp_development`](notebooks/04_mlp_development.ipynb) | 9 experiments, one change at a time (what / why / expected / happened), learning curves, final model with 3 seeds |
| 5. Evaluation, errors, risks | [`05_evaluation_error_analysis`](notebooks/05_evaluation_error_analysis.ipynb) | One-time test evaluation, cost, per-class metrics, confusion matrix, **mistake severity**, misclassified images, **confidence threshold**, **stress test** (lighting, noise, shift, size, mirroring) |

**Rules we followed for a fair comparison:** same split (50,000 train / 10,000 validation / official 10,000 test), same preprocessing for every model, all decisions made on validation data, the test set used exactly once, all randomness seeded.

### Final model
784 inputs → Dense 256 (ReLU, dropout 0.3) → Dense 128 (ReLU, dropout 0.3) → 10 softmax outputs · sparse categorical cross-entropy · Adam (lr 0.001, halved when validation loss stalls) · early stopping (patience 6, best weights restored) · 235,146 weights · validation accuracy 90.3% ± 0.13 over 3 seeds.

---

## Repository structure

```
dl-project1-fashion-mnist/
├── README.md
├── requirements.txt
├── data/raw/                   # optional: put the 4 official .gz files here (otherwise downloaded automatically)
├── notebooks/                  # run in order 01 → 05
├── src/fashion.py              # shared code: data loading, split, preprocessing, model builder, metrics
├── results/
│   ├── figures/                # all plots used in the notebooks, report and slides
│   ├── tables/                 # all result tables as CSV (baselines, sanity checks, experiments, test results)
│   └── models/                 # trained final networks (.keras)
└── report/final_report.md      # full write-up incl. deployment and risk assessment and final reflection
```

## How to run

```bash
git clone <this repository>
cd dl-project1-fashion-mnist
pip install -r requirements.txt
jupyter notebook          # open notebooks/ and run 01 → 05 in order
```

- Python 3.10 or newer; runs on a normal laptop CPU (no GPU needed). Total runtime about 30 minutes, mostly notebook 04.
- **The dataset is downloaded automatically** on the first run through `tf.keras.datasets.fashion_mnist` (about 30 MB, needs internet once). It is the official Fashion-MNIST data. To work offline, place the 4 `.gz` files from the [Fashion-MNIST repository](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion) in `data/raw/`; the code then uses them instead. Both give identical images and labels.
- All results are seeded; on different hardware the last decimals can differ slightly.

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research (MIT License): 70,000 grey-scale 28 × 28 images in 10 categories (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot).
