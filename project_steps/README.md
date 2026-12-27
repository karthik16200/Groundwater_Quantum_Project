# Project steps 1–33 — implementation and evidence index

This is the single navigation folder for the complete project history. Open a step folder for its purpose, implementation files, verified conclusion, and FILES.csv evidence map. Source code remains in src/, data in data/, saved models in models/, and results in their existing canonical folders; step folders link to those files without duplicating or relocating them.

**Project:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential  
**Study area:** Anantapur District, Andhra Pradesh, India  
**Scope:** Groundwater potential only. Historical vulnerability artifacts remain archived and out of scope.

| Step | Work | Verified state | Guide |
|---:|---|---|---|
| 1 | Project setup and environment | Environment evidence is retained in the logs; setup records are historical and remain useful for reproducing the original project. | [Step 01](STEP_01/README.md) |
| 2 | Real dataset acquisition | Use DATA_INVENTORY.csv and DATA_SOURCES.md to distinguish observed data, source products and derived layers. | [Step 02](STEP_02/README.md) |
| 3 | Automated dataset validation | The recorded QA outputs are the evidence for the original dataset gate; later audits add more complete cross-layer checks. | [Step 03](STEP_03/README.md) |
| 4 | GIS preprocessing and alignment | Current alignment decisions and the final stack geometry are recorded in the GIS integration and Review 3 reports. | [Step 04](STEP_04/README.md) |
| 5 | Terrain and hydrology feature derivation | Derived rasters are preserved; the accepted potential model stack is enumerated in the feature audit and Step 16 report. | [Step 05](STEP_05/README.md) |
| 6 | Target evidence and label definition | PERENNIAL/DRY is retained as a well-status proxy, not a direct groundwater-potential measurement. | [Step 06](STEP_06/README.md) |
| 7 | Well-status evidence and historical scope | Groundwater vulnerability is outside the active scope; historical files remain only in archive/ for provenance. | [Step 07](STEP_07/README.md) |
| 8 | Feature dataset and spatial split development | The later versioned Step 16 feature table and Step 17 spatial out-of-fold assessment are the accepted modelling baseline. | [Step 08](STEP_08/README.md) |
| 9 | Spatial validation design | Review 2 uses five spatial blocks with a 2 km buffer; Step 29 tests additional scales while excluding the legacy final test from design and tuning. | [Step 09](STEP_09/README.md) |
| 10 | Random Forest baseline | The Step 10 draft is marked superseded; use the Step 17 spatial evaluation for the verified comparison, not the old draft as a final result. | [Step 10](STEP_10/README.md) |
| 11 | Neural-network model comparison | Treat these as historical baseline outputs; the later shared spatial-CV experiment in Step 17 is the verified comparison used in Review 3. | [Step 11](STEP_11/README.md) |
| 12 | Model audit and class-sensitive evaluation | The audit explains why the rare DRY class requires balanced and class-specific evaluation. | [Step 12](STEP_12/README.md) |
| 13 | CGWB groundwater-depth regression | Depth is a distinct target from PERENNIAL/DRY. Early negative R-squared results are retained and not presented as potential-map validation. | [Step 13](STEP_13/README.md) |
| 14 | Project scope correction | Vulnerability and contamination-vulnerability work is out of scope and retained only in archive/ for historical provenance. | [Step 14](STEP_14/README.md) |
| 15 | Final GIS integration | The accepted potential stack and final prediction rasters are aligned to EPSG:32643 at 90 m; the map still lacks independent potential validation. | [Step 15](STEP_15/README.md) |
| 16 | Final feature dataset | The accepted table has 6,076 well-status proxy records and 201 separate CGWB depth records; well density is not used by the potential models. | [Step 16](STEP_16/README.md) |
| 17 | Spatial model comparison and optimization control | The saved out-of-fold metric table is the Review 2 baseline. The outcome is still a PERENNIAL/DRY proxy and does not independently validate the map. | [Step 17](STEP_17/README.md) |
| 18 | Scientific validation audit | The audit records proxy-target and spatial-sampling limits; later reviews extend rather than erase those limits. | [Step 18](STEP_18/README.md) |
| 19 | Data integration review | The integration gate accepted no new feature. Step 25 later tested CHIRPS and again rejected the incomplete rainfall draft. | [Step 19](STEP_19/README.md) |
| 20 | Consolidated model evaluation | No winner was declared from proxy-label metrics, and the final map was not rebuilt in this consolidation. | [Step 20](STEP_20/README.md) |
| 21 | Explainability, uncertainty and sensitivity | Distance to waterbody can dominate; architecture differences and location confounding prevent causal interpretation. | [Step 21](STEP_21/README.md) |
| 22 | Groundwater-potential map deliverables | The DNN map is a relative score 1-P(DRY) classified into equal-area quintiles; independent groundwater-potential validation is absent. | [Step 22](STEP_22/README.md) |
| 23 | Reproducibility and scientific audit | Review 2 outputs were preserved; the project audit documented and fixed its identified software/documentation defects. | [Step 23](STEP_23/README.md) |
| 24 | Review 3 gap analysis | The plan distinguished software defects from data limits and set acceptance criteria; Step 25–32 results are evaluated in the Step 33 integration report. | [Step 24](STEP_24/README.md) |
| 25 | Real-data improvement | CHIRPS v3 is real source data, but the draft has 423/6,277 missing samples and is excluded. No new predictor was accepted. | [Step 25](STEP_25/README.md) |
| 26 | Groundwater target and temporal analysis | Depth regression did not beat the training-mean baseline; depth and well-status proxy remain separate outcomes. | [Step 26](STEP_26/README.md) |
| 27 | Extended model benchmarking | HGB had the highest ROC-AUC but weak DRY average precision and recall; no model winner or new final map was established. | [Step 27](STEP_27/README.md) |
| 28 | Quantum-inspired optimization experiments | The paired QIEA-minus-random AP estimate is inconclusive; two seeds completed and the third remains excluded as incomplete. No quantum advantage is claimed. | [Step 28](STEP_28/README.md) |
| 29 | Advanced spatial generalization experiments | Performance varies with geographic separation and positive support. The geographic DRY-cluster holdout is infeasible because the training set contains zero DRY labels; no districtwide transfer claim is supported. | [Step 29](STEP_29/README.md) |
| 30 | Temporal groundwater-level analysis | May depth averaged 3.247 m deeper than November in paired station/year records. No adjusted regional seasonal trend was detected; rainfall had zero date-specific matches and no forecast was fitted. | [Step 30](STEP_30/README.md) |
| 31 | Hydrogeological explainability | Explanations vary across model families and are confounded by clustered DRY locations. They describe model association, not physical causation. | [Step 31](STEP_31/README.md) |
| 32 | Uncertainty and robustness analysis | All four raw OOF models have negative Brier skill. PR-AUC intervals are wide; raw scores are not calibrated confidence in groundwater potential. | [Step 32](STEP_32/README.md) |
| 33 | Final Review 3 integration | No accepted feature or target changed, so retraining was not warranted. The full suite passed 114 tests. Independent map validation remains a RED evidence gate. | [Step 33](STEP_33/README.md) |

## How to use this folder

1. Start with the step README and open its FILES.csv.
2. Follow each listed project-root path to the canonical implementation, source data, model, report, metric, map, or log.
3. Read the linked report for target definition, validation design, limitations, and whether an output is historical, rejected, or current.
4. A file manifest is a navigation aid, not proof that every experiment is complete; use saved outputs and reports to determine status.

**Current research gate:** the Step 22 map has no independent groundwater-potential validation. Step 25 accepted no new predictor, Steps 26–32 did not change the target, and the final models were therefore retained without retraining in Step 33. See [`../REVIEW3_COMPLETE_TECHNICAL_REPORT.md`](../REVIEW3_COMPLETE_TECHNICAL_REPORT.md) and [`../REVIEW3_REMAINING_ISSUES.md`](../REVIEW3_REMAINING_ISSUES.md).
