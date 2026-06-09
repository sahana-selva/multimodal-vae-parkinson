# MVAE-CMA: Multimodal VAE with Cross-Modal Attention Fusion for Parkinson's Disease

A multimodal deep learning pipeline for Parkinson's Disease detection and clinical staging. The model fuses voice biomarkers, gait force-sensor signals, and handwriting spiral drawings through variational autoencoders and a confidence-gated cross-modal attention mechanism, producing six simultaneous clinical predictions from a single unified representation.

---

## The Problem

Clinical diagnosis of Parkinson's Disease depends on in-person motor assessments, which are costly, infrequent, and inaccessible for many patients. Voice and handwriting biomarkers are non-invasive, low-cost, and can be collected remotely — but existing models use only one modality at a time and fail completely when that modality is unavailable at inference time.

Two gaps this project addresses:

1. A single model that works with one, two, or all three modalities at inference time — without retraining — by learning to weight available evidence through attention.
2. Joint clinical prediction beyond binary detection: severity staging, motor UPDRS regression, and 12-month progression prediction, all from the same fused representation.

---

## Architecture

```
Voice (22 features)  ---> VoiceVAE (MLP)           ---> z_voice (64-d) --|
Gait (16ch x 256)    ---> GaitVAE (CNN + BiLSTM)   ---> z_gait  (64-d) --|---> Confidence-Gated ---> Fused z (64-d) ---> 6 Prediction Heads
Spiral image (224^2) ---> HandwritingVAE (EffNet)  ---> z_hw    (64-d) --|    Cross-Modal Attention
```

Each modality is encoded by its own VAE into a 64-dimensional latent vector. A confidence-gated multi-head attention module fuses these vectors, weighting each modality by how informative it is given the others. If a modality is missing at inference, the gate suppresses its contribution automatically — no retraining or architecture change required.

Six prediction heads share the fused representation:

- Binary PD detection (Healthy vs Parkinson's)
- 3-class severity staging (Healthy / Mild / Severe)
- Motor UPDRS regression
- Subtype classification (exploratory — not included in paper tables)
- 12-month binary progression prediction
- Annual UPDRS change rate regression

---

## Datasets

| Dataset | Modality | Samples | Access |
|---|---|---|---|
| UCI Parkinson's Voice | Voice biomarkers (22 features) | 195 recordings, 31 subjects | Auto-downloaded |
| UCI Telemonitoring UPDRS | Real motor UPDRS scores | 5,875 records | Auto-downloaded, mandatory |
| PhysioNet GaitPDB | Gait force-sensor time-series | 93 subjects | Upload to Google Drive |
| Kaggle Spiral Drawings | Handwriting images | ~200 images | Requires kaggle.json API key |

The UCI datasets download automatically when Cell 2 is run. GaitPDB and the Kaggle spiral dataset are optional — the model falls back to synthetic tensors for any missing modality. All paper results explicitly note which modalities were real and which were synthetic.

---

## Results

All metrics are from 5-fold stratified cross-validation on the UCI voice dataset (195 samples, 31 subjects).

### Main CV Results (5-Fold Stratified)

| Metric | Mean | +/- Std |
|---|---|---|
| Accuracy | 0.9077 | 0.0261 |
| F1 Score | 0.9096 | 0.0259 |
| AUC | 0.9386 | 0.0251 |
| Sensitivity | 0.9113 | 0.0283 |
| Specificity | 0.8933 | 0.0947 |
| Severity Accuracy | 0.8564 | 0.0261 |
| Severity Kappa | 0.7758 | 0.0405 |
| UPDRS RMSE | 2.51 | 0.30 |
| Progression F1 | 0.8848 | 0.0651 |

### Conservative Estimate (Subject-Level GroupKFold)

| Metric | Mean | +/- Std |
|---|---|---|
| Accuracy | 0.8116 | 0.0824 |
| F1 Score | 0.8140 | 0.0844 |
| AUC | 0.7860 | 0.1405 |
| UPDRS RMSE | 4.10 | 1.69 |

The GroupKFold results ensure no subject appears in both train and validation sets, providing the more conservative and clinically meaningful estimate.

### Ablation Study

| Configuration | Accuracy | F1 | AUC |
|---|---|---|---|
| A. Voice only (no fusion) | 0.9128 | 0.9165 | 0.9352 |
| B. No VAE (plain MLP encoder) | 0.9333 | 0.9354 | 0.9645 |
| C. Concat fusion (no attention) | 0.9385 | 0.9400 | 0.9550 |
| D. Full MVAE-CMA (proposed) | 0.9487 | 0.9494 | 0.9693 |
| E. Voice + Gait only | 0.9590 | 0.9594 | 0.9613 |
| F. Voice + Spiral only | 0.9282 | 0.9304 | 0.9427 |
| G. MVSAE baseline (published) | 0.9333 | 0.9357 | 0.9564 |

### Missing-Modality Robustness

| Condition | F1 | Delta F1 |
|---|---|---|
| All modalities (full) | 0.7759 | — |
| Voice + Gait (no spiral) | 0.8440 | +0.0681 |
| Voice + Spiral (no gait) | 0.8416 | +0.0657 |
| Voice only | 0.8172 | +0.0413 |
| Gait + Spiral (no voice) | 0.5533 | -0.2226 |

---

## Key Design Decisions

**Scaler fit inside each CV fold.** Fitting StandardScaler on all 195 samples before the cross-validation split leaks test-fold mean and standard deviation into training features. The scaler is fit only on training fold samples and then applied to the validation fold.

**SMOTE and augmentation are train-fold-only.** Oversampling (SMOTETomek) and Gaussian noise augmentation are applied only to training samples within each fold. Validation sets always contain real, unaugmented samples.

**AUG_FACTOR is capped conservatively.** Aggressive augmentation on small datasets causes the model to memorise the base distribution and produce unrealistically high cross-validation scores. AUG_FACTOR is set to 4.

**Gate entropy regularisation.** Without this, the voice modality dominates the confidence gate from early training because it is consistently available and high-magnitude. An entropy penalty is maximised during training to keep all three modality channels utilised.

**Real UPDRS labels for regression.** The motor UPDRS regression head is anchored to the real telemonitoring distribution rather than a PCA-derived proxy. Healthy control samples are assigned UPDRS scores from the published normal range.

**Evaluation mode uses random modality sampling.** During evaluation, the dataset sampler picks gait and spiral samples randomly rather than matching the voice sample's class label. Class-conditioned sampling during evaluation would give the model a free signal from the modality selection itself.

---

## Notebook Structure

| Cell | Contents |
|---|---|
| Cell 0 | Clear checkpoints and outputs for a fresh run |
| Cell 1 | Install all Python dependencies |
| Cell 2 | Mount Google Drive and download datasets |
| Cell 3 | Exploratory data analysis — statistics, PCA, correlation heatmap, UPDRS distribution |
| Cell 4 | Complete MVAE-CMA architecture, training loops, CV pipeline |
| Cell 5 | XAI module — SHAP, LIME, GradCAM, t-SNE, attention plots |
| Cell 6 | Ablation study runner |
| Cell 7 | Checkpoint Manager |
| Cell 8 | Full pipeline run: CV, GroupKFold, final model, XAI, result tables |
| Cell 9 | Ablation study |
| Cell 10 | Missing-modality robustness experiment |
| Cell 11 | Attention shift analysis |
| Cell 12 | Zip and download all outputs |

Run order: Cell 0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12

All steps support checkpoint resume. If the Colab session disconnects mid-run, run Cell 7 at the start of the new session and then re-run from Cell 8. Completed folds and steps are loaded from cache automatically.

---

## Output Files

| File | Description |
|---|---|
| paper_table1_results.csv | 5-fold CV metrics |
| paper_table1_groupkfold.csv | Subject-level GroupKFold CV metrics |
| paper_table3_ablation.csv | Ablation comparison across 7 configurations |
| paper_significance_tests.csv | Paired Wilcoxon signed-rank tests |
| paper_table_missing_modality.csv | Performance under held-out modality conditions |
| paper_updrs_per_fold.csv | Per-fold UPDRS RMSE |
| tsne_latent.png | Fused latent space with cluster quality metrics |
| shap_voice.png | SHAP feature importance for voice features |
| lime_voice.png | LIME local feature importance |
| attention_weights.png | Cross-modal attention weight distributions |
| roc_curves.png | Mean ROC curve with 5-fold confidence band |
| severity_analysis.png | Severity staging analysis |
| progression_analysis.png | Progression prediction analysis |
| eda_pca.png | PCA scree and scatter plot |
| eda_correlation_heatmap.png | Feature correlation matrix |
| eda_updrs.png | Motor UPDRS distribution from telemonitoring data |
| eda_feature_statistics.csv | Mann-Whitney U test results for all 22 voice features |
| attention_shift_analysis.csv | Attention weights across modality conditions |
| attention_shift_analysis.png | Attention redistribution bar chart |
| attention_limitation_note.csv | Explanation of cross-dataset attention behaviour |
| latent_cluster_quality.csv | Silhouette and Davies-Bouldin scores for latent clusters |
| missing_modality_robustness.png | Degradation curve across modality conditions |
| mvae_cma_final.pt | Trained model weights |
| best_fold1.pt through best_fold5.pt | Per-fold best model weights |

---

## How to Run

1. Open the notebook in Google Colab.
2. Set the runtime to GPU (Runtime > Change runtime type > T4 GPU or better).
3. If using GaitPDB or spiral data, upload the files to Google Drive under `MyDrive/pdanalysis/dataset/`.
4. Run cells in order: Cell 0 through Cell 12.
5. Cell 12 downloads a ZIP of all outputs to your local machine.

For a fresh run from scratch, always run Cell 0 first to clear any prior checkpoints.

---

## Limitations

The three modality streams come from independent datasets (UCI voice, PhysioNet GaitPDB, Kaggle spiral drawings) with no shared subjects. As a result, the confidence-gated attention mechanism cannot learn patient-level correlations across modalities. The gate correctly learns that cross-dataset latent codes are less reliable as evidence for the UCI voice labels, and voice dominance increases rather than decreases when additional modalities are added. A co-registered dataset providing voice, gait, and handwriting for the same patients (such as PPMI) is the primary direction for future work.

The subtype classification head uses synthetically derived labels and is included as an exploratory component only. Its results are not reported in paper tables.

---

## Dependencies

All dependencies are installed automatically by Cell 1.

Core libraries: PyTorch, torchvision, scikit-learn, imbalanced-learn, pandas, numpy, scipy

XAI libraries: shap, lime, grad-cam

Additional: xgboost, lightgbm, matplotlib, seaborn, umap-learn, kaggle

System: graphviz (installed via apt-get)

---

## License

This project is released under the MIT License. See LICENSE for details.

---

## Acknowledgments

UCI Machine Learning Repository for the Parkinson's Voice and Telemonitoring datasets.

PhysioNet for the GaitPDB dataset.

Kaggle for the Parkinson's Drawings dataset by kmader.
