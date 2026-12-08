# Fashion Product Classification with Neural Networks — Final Report

**Deep Learning Project 1 · Team 7 · SRH University Leipzig**
Bharadwaj Pulipati · Yaswanth Manikanta Godavarthi

All numbers in this report come from the notebooks in `notebooks/` and the tables in `results/tables/`. Figures referenced below are in `results/figures/`.

---

## Summary

We classified 28 × 28 grey-scale product images (Fashion-MNIST, 10 categories) with dense neural networks and asked whether they are worth it compared with classical machine learning.

| Model | Test accuracy | Test macro F1 | Training time (CPU) | Model size |
|---|---|---|---|---|
| Most-frequent class | 10.0% (validation) | – | – | – |
| Nearest average image | 69.1% (validation) | – | < 1 s | 0.1 MB |
| Logistic Regression | 84.5% | 84.4% | ≈ 25 s | 0.03 MB |
| Random Forest (200 trees) | 87.4% (3 seeds: 87.5 ± 0.12) | 87.3% | ≈ 50 s | 243 MB |
| **Neural network (MLP 256-128)** | **89.0% (3 seeds: 89.2 ± 0.15)** | **89.0%** | **≈ 1 min** | **2.9 MB** |

**Main findings**
1. The network is the most accurate model, but the gain over a Random Forest is **modest (+1.6 points, 13% fewer mistakes)**.
2. Its real advantage is in **automation**: with a confidence threshold it can categorise **71% of products at 98% accuracy**, vs. 66% for the Random Forest and 51% for Logistic Regression.
3. Almost all remaining errors are **between the four tops** (Shirt, T-shirt/top, Pullover, Coat); some confident errors appear to be **label noise**.
4. A stress test shows a **hidden dataset bias**: all shoes in Fashion-MNIST face the same direction, and **mirrored ankle boots are recognised 0% of the time**. Every model also collapses when products are shifted by 3 pixels.
5. A trustworthy pipeline mattered more than architecture: the first hidden layer, dropout and a learning-rate schedule produced almost all improvements; a bigger network produced none.

---

## 1. Understanding the data (notebook 01)

- 60,000 training and 10,000 test images, **perfectly balanced** (6,000 / 1,000 per category). Each image is 784 grey values (0–255); about half of all pixels are pure background (0).
- **No technical quality problems:** no missing values, no duplicate images, no image shared between training and test.
- **Similar categories:** average images and a 2-D PCA projection show that footwear, bags and trousers form their own groups, while **Pullover, Coat, Shirt and T-shirt/top overlap heavily**. Shirt looks like a mix of the other three.
- **Limitations and possible bias:** studio-like catalogue images (centred, plain background, one product), very low resolution, no colour, one retailer, 10 coarse categories. Products outside these categories (hats, jewellery) cannot be recognised at all.
- **Preprocessing:** flatten to 784 values (required for dense networks), divide by 255 (a fixed constant: nothing is fitted, so no leakage is possible), stratified 50,000 / 10,000 train/validation split with a fixed seed. The **official test set is used only once**, in notebook 05.
- We added a **shop department** per category (Tops, Bottoms, Dresses, Footwear, Bags) to measure how serious a mistake is.

## 2. Baselines (notebook 02)

| Model | Validation accuracy |
|---|---|
| Most-frequent class | 10.0% |
| Nearest average image | 69.1% |
| Logistic Regression (C = 0.1, chosen from 0.01 / 0.1 / 1) | 86.4% |
| Random Forest (200 trees, 3 seeds) | 88.6% ± 0.1 |

Classical models already reach 86–89%. The non-linear Random Forest beats the linear model, and its mistakes concentrate on the tops (Shirt only 62% correct). **Conclusion:** a neural network was worth trying, because the remaining problem needs non-linear combinations of pixels, but we expected only a few points of improvement.

## 3. Sanity checks and pipeline verification (notebook 03)

| Check | Expected | Observed |
|---|---|---|
| Images and labels still match after preprocessing | labels match | ✅ |
| Overlap between train / validation / test | 0 images | ✅ 0 |
| **Initial loss** of the untrained network | −ln(1/10) = 2.303 | ✅ **2.302**; initial accuracy 10.1% |
| Gradients in every layer | finite, non-zero | ✅ all layers; 9% dead ReLUs in layer 1 |
| Network can learn | loss drops quickly | ✅ val accuracy 85% → 88% in 5 epochs |
| **Overfit 16 images** (no regularisation) | ≈ 100% | ✅ **100% after 5 epochs**, loss 0.0001 (but only 44% on validation) |
| **Shuffled labels** (extra) | ≈ 10% validation | ✅ 7.6% |
| Missing scaling is detectable (extra) | loss far from 2.303 | ✅ initial loss **91.9** with raw 0–255 inputs |

**Issues found and resolved:** unscaled inputs give a wildly wrong starting loss and worse training, so scaling lives in one shared function; results varied slightly between runs, so all seeds and deterministic TensorFlow operations are set (`set_seed`); the network memorises very easily (16 images, and even random labels start to be fitted), which made regularisation and strict validation-based selection a priority.

## 4. Neural network development (notebook 04)

One change per step, same split and seed. Validation accuracy = best epoch.

| Step | What changed | Expected | Validation acc. | What happened |
|---|---|---|---|---|
| 0 | No hidden layer (linear) | ≈ Logistic Regression | 86.7% | ✅ matches 86.4% → pipeline consistent |
| 1 | + 1 hidden layer (128, ReLU) | big jump, some overfitting | 89.5% | ✅ +2.8; overfits (train 95.6%) |
| 2 | 2 hidden layers (256-128) | small gain, more overfitting | 89.8% | ✅ +0.3; train–val gap 7.1 points |
| 3 | Sigmoid instead of ReLU | slower, lower | 89.6% | ⚠️ slower start, similar end → keep ReLU |
| 4 | + Dropout 0.3 | smaller gap, small gain | 90.2% | ✅ gap 7.1 → 1.8 points |
| 5a | Learning rate 0.01 | noisier, lower | 86.5% | ✅ much worse (−3.7), unstable |
| 5b | Halve LR on plateau | smoother, small gain | 90.8% | ✅ +0.55, best validation loss |
| 6 | Wider 512-256 | +0.2–0.4 | 90.7% | ❌ no gain at 2.3× the weights → keep 256-128 |
| 7 | + Early stopping | same accuracy, faster | 90.7% | ✅ 26 instead of 40 epochs, about ⅓ less time |

**Final model:** 784 → 256 → 128 → 10 (softmax), ReLU, dropout 0.3, sparse categorical cross-entropy, Adam (0.001) with learning-rate halving, early stopping (patience 6, best weights restored). 235,146 weights. Saved models (weights of the lowest-validation-loss epoch): **90.34% ± 0.13** validation accuracy over 3 seeds. Differences below about 0.3 points between configurations are therefore within noise.

**Justification of loss and output:** one label per image, 10 classes → softmax outputs with categorical cross-entropy; this also gives probabilities that we use for the confidence threshold.

## 5. Evaluation and decision making (notebook 05)

- **Test accuracy:** network 89.0%, Random Forest 87.4%, Logistic Regression 84.5% (table in the summary). The test result is 1.3 points below validation, a normal, small drop.
- **Metrics:** with a balanced test set, accuracy is a fair summary. For a shop, **per-category precision** (wrong products shown in a category) and **recall** (products missing from their category) matter, combined in macro F1. We added **mistake severity** (wrong department vs. right department).
- **Per category:** the network beats the Random Forest in every category, most on **Shirt (+6.3 F1)**. Shirt is still the weakest (recall 68%).
- **Computational cost:** training takes about 1 minute for the network and ≈ 50 s for the Random Forest on a laptop CPU; prediction < 0.1 ms per image for all models; network 2.9 MB vs. Random Forest 243 MB. The extra cost of the network is **development effort** (experiments, checks, framework), not running cost.
- **Confidence threshold:** the network's probabilities are close to calibrated. At a 98% accuracy target it automates **71%** of products (RF 66%, LR 51%).

**Is the added complexity justified?** For this shop scenario, **yes**: fewer and less serious mistakes, clearly more automation at the same quality, and lower deployment cost than the Random Forest. The accuracy gain alone would not be convincing.

## 6. Error analysis and critical interpretation (notebook 05)

- **Most accurate:** Trouser, Bag, Sandal, Ankle boot, Sneaker (F1 95–98%).
- **Most confused:** all 8 most frequent confusions are between tops (Shirt → T-shirt 125, Coat → Pullover 105, T-shirt → Shirt 97, Pullover → Coat 97).
- **Severity:** 3 out of 4 mistakes stay in the right department. The network makes the fewest wrong-department mistakes (265 vs. 312 RF, 434 LR).
- **Misclassified images:** mostly genuinely ambiguous tops at 28 × 28 pixels. **88 mistakes were made with > 95% confidence**; several of these look like **wrong or questionable labels** (an "ankle boot" that looks like a sandal, "trousers" that look like a dress).
- **Surprising findings:**
  - **Mirrored footwear is not recognised** (ankle boots 0%, sneakers 37%, sandals 40%): all shoes in the dataset face the same way, and the network learned that as part of the category.
  - A **3-pixel shift** drops accuracy to 38%, an **80% size** to 50%, for all models. Dense networks learn pixel positions, not shapes.
  - The network is the **most robust** model to darker images (−0.5) and noise (−3.4; RF −9.9).
- **Limitations:** no spatial invariance (flattened input), ambiguous tops, label noise, only catalogue-style images.

## 7. Deployment and risk assessment

**Scenario:** an online fashion retailer uses the model to categorise new products automatically.

**Consequences of wrong categories**
- *Minor mistakes* (shirt shown as T-shirt): customers can still find the product nearby, but filters and search become less reliable.
- *Major mistakes* (sandal shown as bag): the product is practically invisible and will not sell; it also looks unprofessional.
- Systematic errors (e.g. one brand's shirts always filed as T-shirts) could hurt specific suppliers.

**Dataset vs. real product images:** real uploads are colour, higher resolution, often worn by models, with backgrounds, different angles, crops and orientations. Our stress test shows the model fails badly on small shifts, size changes and mirrored shoes, so **real images must be preprocessed exactly like Fashion-MNIST** (cut out, centred, scaled, consistent orientation), or the model must be retrained on real shop images.

**Monitoring after deployment**
- Share of products sent to human review (if it rises, inputs have changed).
- Distribution of predicted categories vs. the expected catalogue mix.
- Average confidence and input statistics (brightness, product size).
- Regular **spot checks** of automatically accepted products, because confident mistakes are not caught by the threshold.
- Accuracy measured on the human-reviewed products.

**Possible sources of data drift:** new camera or photo studio, new styles and seasons (e.g. cropped tops, new shoe types), new suppliers with different photo conventions, new categories added to the shop.

**Retraining strategy:** collect the human-corrected products as new labelled data; retrain regularly (e.g. monthly or when monitoring flags drift); always compare the new model with the current one on a fixed, recent test set before switching; keep the old model for rollback.

**Fallback and human oversight**
- **Confidence threshold:** only predictions above the threshold are applied automatically (≈ 71% at 98% accuracy); the rest go to staff.
- Unknown product types (not one of the 10 categories) must be routed to humans; the model will always force them into a category.
- Staff can correct categories at any time; corrections feed back into retraining.

## Final reflection

- **Was deep learning justified?** Partly. A dense network is better than classical models here, but only modestly; its value comes from better-calibrated confidence and therefore more automation. For a simpler system, Logistic Regression would be a reasonable, transparent alternative.
- **Most important lesson:** a good test score hides a lot. The sanity checks (initial loss, tiny-batch overfitting, shuffled labels) gave us confidence in the pipeline, and the stress test revealed a dataset bias (shoe orientation) that the official test set can never show.
- **What contributed most to performance:** adding the first hidden layer (+2.8 points), then dropout and the learning-rate schedule (≈ +0.5 each). Bigger networks did not help.
- **Next steps with more time:** convolutional networks (built-in tolerance to shifts), data augmentation (mirroring, shifts, scaling), cleaning suspicious labels, calibrating the Random Forest for a fairer threshold comparison, and testing on real shop photos.
- **Before real deployment:** a test set of real product photos from the shop, a defined preprocessing step that matches the training data, the confidence threshold with human review, monitoring dashboards, and a retraining and rollback process.

## Reproducibility

- Install: `pip install -r requirements.txt` (Python 3.10+; TensorFlow ≥ 2.16).
- Run the notebooks in order `01` → `05` from the `notebooks/` folder. The official Fashion-MNIST data is downloaded automatically through Keras on the first run, or read from `data/raw/` if the four `.gz` files are placed there.
- All randomness is seeded (`RANDOM_STATE = 42`, `set_seed`). On different hardware or library versions, numbers can differ in the last decimal places.
- Runtime on a laptop CPU: about 30 minutes in total (notebook 04 ≈ 15 minutes).
