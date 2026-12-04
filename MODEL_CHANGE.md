# XGBoost final-classifier release

Experiment started 3 December 2026. The local dashboard and portable deployment package now use **XGBoost as the final six-class classifier**.

## Actual prediction pipeline

Photo -> fruit-bunch input screen -> EfficientNet-B0 + ResNet-18 + frozen DINOv2 -> original/horizontal-flip embedding average -> L2-normalize each block -> concatenate 2,176 features -> XGBoost -> six class scores and category.

SVM is not part of this grading path. The earlier SVM model is preserved for comparison and rollback. The original XGBoost baseline used 700 calculated features; this release instead uses learned features. The old SVM weights 0.45/0.45/0.10, C and gamma do not apply to the new tree classifier.

## Measured results

| Pipeline | Historical test accuracy | Correct / 2,103 |
| --- | ---: | ---: |
| Original 700-feature XGBoost | 79.27% | 1,667 |
| Previous fusion SVM | 89.35% | 1,879 |
| Current deep-feature XGBoost | 88.25% | 1,856 |

Current validation accuracy: **89.03%**. Historical test macro F1: **0.8775**. Balanced accuracy: **87.42%**. Test errors: **247**. Difference from SVM: **-1.09 percentage points**.

These results belong to different pipelines. The previous SVM's 89.35% must not be presented as this XGBoost model's score. Changing to XGBoost follows the requested final architecture; it does not establish superiority to the SVM. The greater-than-95% target has not been established by this release.

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| unripe | 95.99% | 78.63% | 0.8645 | 365 |
| partially_ripe | 77.10% | 90.41% | 0.8323 | 365 |
| ripe | 91.32% | 95.07% | 0.9315 | 365 |
| overripe | 89.59% | 96.71% | 0.9302 | 365 |
| damaged | 85.02% | 96.44% | 0.9037 | 365 |
| empty | 99.47% | 67.27% | 0.8026 | 278 |

## Selection and evaluation

The original 5,909 training, 1,988 validation and 2,103 historical test samples and declared recording groups are retained. Cached development features were checked against manifest signatures, checkpoint identities and the existing SVM reference ordering. Twelve XGBoost configurations were evaluated using training data with balanced sample weights. Selection uses validation accuracy, then macro F1. Each trial chooses its boosting-round count using validation mlogloss early stopping, with a maximum of 1,200 rounds and patience 60.

Selected maximum depth: **5**. Learning rate: **0.05**. Lambda: **10**. Boosting rounds: **78**. Fixed settings include subsample 0.9, feature subsample 0.8, minimum child weight 2, alpha 0.05, max_bin 128, seed 42 and multi:softprob. GPU fitting uses XGBoost 3.2.0. The selected number of rounds is refitted on all 7,897 development embeddings. All 2,103 test photographs were then processed using CPU backbones and CPU XGBoost. Selection was frozen before these predictions were calculated.

The backbone development and this classifier selection use the established project partitions. The historical holdout was previously inspected in other experiments. Samples include crops and source-dependent labels; inferred groups cannot establish independence of every bunch or recording. This is not an independent plantation evaluation. XGBoost class probabilities are uncalibrated and are not numerically interchangeable with the earlier normalized SVM decision scores. The 60% review threshold remains an interface rule.

## Verification and deployment status

Local dashboard verification: **PASS**, including 18 saved predictions, all six pages, demonstrations, single/batch input, invalid files, colour views, exports, navigation and isolated history checks. Portable verification: **PASS**, including 18 saved predictions, empty Torch cache, blocked outbound connections, unrelated working directory, public-history protection and model integrity. Both verifiers assert the active classifier is XGBClassifier with 2,176 inputs and no SVM reference set.

The portable check uses Windows Python 3.14.0, torch 2.14.1+cpu, XGBoost 3.2.0 and CPU inference. Linux/Python 3.14 dependency resolution passes with xgboost-cpu 3.2.0; this is dependency resolution rather than a Linux runtime test. Docker and cloud resource capacity have not been tested in this update. Original backbones, input-screen artifacts, colour references and historical SVM files retain their saved hashes.

**The public website has not been changed by this local release.** Review and push the deployment repository, then rebuild/reboot the existing Streamlit app and verify its model version. The deployment README contains the commands. Existing thesis and technical-report documents predating this release still describe the SVM and need revision before being used as the current model account.

## Launch and presentation wording

From the project root, run `./run_updated_dashboard.ps1`, then open http://127.0.0.1:8501/.

Suggested explanation:

> The current system uses EfficientNet-B0, ResNet-18 and frozen DINOv2 to extract image features. Their 2,176 combined features are classified by XGBoost. The previous SVM remains a comparison model and is not used for the current prediction. Validation accuracy is 89.03%; accuracy on the historical project test is 88.25% (1,856/2,103). Independent field evaluation remains necessary.

## Artifact locations

- Research run: `03_Models_and_Training_Results/Ripeness_XGBoost_Fusion_2026-12-03`.
- Active bundle: `03_Models_and_Training_Results/Current_and_Historical_Model_Bundles/ripeness_xgboost_v1`.
- Portable bundle: `10_Deployment/oilpalm-studio/models/ripeness_xgboost_v1`.
- Backup of prior source and records: `08_Archives_and_Backups/Before_XGBoost_Final_Classifier_2026-12-03`.
- Model format: native `xgboost_model.ubj`, with matching `feature_spec.json`, class order, reports and protocol.
