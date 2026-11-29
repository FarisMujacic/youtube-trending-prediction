# Proposed Academic Report Structure

This is a writing guide, not a results document. Replace prompts only with verified evidence from executed notebooks and logged experiments.

## 1. Abstract

Summarize the problem, eligible population, exact target, dataset, controlled feature-set comparison, model families, time-aware validation, principal actual results, and conclusion. Include numbers only after final evaluation.

## 2. Introduction

Motivate Trending persistence and early prediction, explain practical/academic relevance, delimit the already-Trending population, and state the original contribution. End with the research questions and paper structure.

## 3. Problem Definition

Define the unit of analysis, prediction moment, seven-calendar-day target, positive/negative classes, first-observed versus first-ever distinction, and intended use. Include a compact timeline/example table and clarify that the task is binary prediction, not causation.

## 4. Related Work

Synthesize verified literature by theme rather than listing papers. Compare data, targets, horizons, features, validation, and leakage controls. Explain what this study adds and avoid claims unsupported by reviewed sources.

## 5. Dataset Description

Report provenance/version/checksums, actual row/column/video counts, schema, date coverage, categories, repeated daily observations, missingness, duplicate structure, collection gaps, censoring, and source limitations. Include a data-flow diagram and concise descriptive table.

## 6. Exploratory Data Analysis

Present explained training-appropriate figures for categories, engagement distributions/skew, relationships, persistence, target balance, and category patterns. Every figure needs a question, readable labels/caption, observation, implication, and caveat.

## 7. Data Preprocessing

Describe parsing, ID checks, duplicate resolution, collection-calendar reliability, target-window eligibility, censoring exclusions, first-day row selection, and final sample flow. A flow table should show counts after each exclusion without hiding attrition.

## 8. Feature Engineering

Define every A and B feature, rationale, availability time, missing/disabled/zero handling, transformations, encoding/scaling, redundancy decisions, and the final leakage audit. Include a table showing B = A + engagement.

## 9. Methodology

Justify the baseline and three required algorithms, pipelines, imbalance treatment, random seeds, interpretation approach, and avoidance of future information. Include enough mathematical or algorithmic explanation for the team to defend each choice.

## 10. Experimental Setup

Report chronological cut dates, realized sizes/class distributions, purge gaps, time-aware CV folds, tuning spaces/budgets, selection metrics, threshold protocol, software versions, and hardware only if relevant. Demonstrate identical A/B conditions and untouched final test data.

## 11. Results

Show generated tables comparing the baseline and all six combinations. Include accuracy, precision, recall, positive-class F1, Average Precision, trapezoidal PR-AUC, ROC-AUC, PR curves, and confusion matrices. Label the two precision-recall summary metrics separately. Report B-minus-A differences and discuss development fold variability where appropriate.

## 12. Discussion

Answer each research question using results, explain practical meaning and error tradeoffs, compare with verified literature carefully, interpret whether early engagement adds information, and discuss unexpected or negative findings.

## 13. Limitations

Cover historical US-only data, conditioning on already-Trending videos, unknown platform selection, collection gaps, first-observed censoring, observational associations, measurement/disabled fields, temporal drift, sample exclusions, and uncertainty limits.

## 14. Future Work

Propose changes tied directly to limitations: newer/multi-country data, improved collection verification, alternative horizons or persistence/survival formulations, richer first-day content signals, calibration, drift monitoring, or external validation. Distinguish feasible extensions from speculative ideas.

## 15. Conclusion

Give a concise evidence-based answer to the primary question, restate the controlled contribution, and avoid stronger generalization or causal language than the study supports.

## 16. References

Use one consistent academic citation style. Include every cited dataset, paper, and software/documentation source, verify metadata and links, and ensure every in-text citation has a matching entry.

## Evidence checklist

- [ ] Dataset facts are calculated and traceable.
- [ ] Sample/exclusion flow is reported.
- [ ] All tables and figures have numbers, captions, and source notebooks/artifacts.
- [ ] Validation/tuning/test roles are unambiguous.
- [ ] Both experiments use the same protocol except predictors.
- [ ] Negative results and limitations are visible.
- [ ] No fabricated metric, citation, or completed-work claim appears.

