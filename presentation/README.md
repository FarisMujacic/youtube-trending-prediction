# EE418 presentation

**How Long Will a YouTube Video Stay Trending?**

International University of Sarajevo · EE418 – Introduction to Machine Learning · Fall 2026

The study asks whether first-observed-day information predicts at least five distinct US Trending dates in the next seven calendar days, counting the first date. The videos have already reached Trending. The archive cannot establish their first-ever appearance.

## Files

| File | Use |
|---|---|
| [PowerPoint](EE418_YouTube_Trending_Final_Presentation.pptx) | Present and submit this ten-slide deck. It has editable tables, diagrams, ROC paths, manual advancement and native speaker notes. |
| [Presentation PDF](EE418_YouTube_Trending_Final_Presentation.pdf) | Keep this slide-only export as a backup. Re-export after any PowerPoint edits. |
| [Speaking script](EE418_Presentation_Speaking_Script.docx) | Rehearse from the schedule and individual speaker pages. |
| [Oral defense guide](EE418_Oral_Defense_Questions_Answers.docx) | Practice 88 questions, including Davud’s implementation section. The final page is a revision sheet. |

## Speaking order

| Speaker | Slides and time in seconds | Elapsed time |
|---|---|---|
| Faris Mujačić | 1. Opening (20) · 2. Target, questions and US dataset (70) | 0:00–1:30 |
| Amar Kosovac | 3. Coverage, cleaning and class balance (45) · 4. Metadata and engagement (45) | 1:30–3:00 |
| Davud Mahmutović | 5. Baseline and three classifiers (45) · 6. Chronological validation and tuning (45) | 3:00–4:30 |
| Ena Ćosović | 7. Test comparison (35) · 8. ROC curves and feature importance (30) · 9. Conclusions, limits and references (25) | 4:30–6:00 |
| Team | 10. Contributions and questions (15) | 6:00–6:15 |

Allow **6 minutes 15 seconds**, including the handoffs. That leaves 45 seconds before the seven-minute limit. Rehearse with a timer. In Presenter View, speak only the script and save the reference notes for questions.

## Evidence

The [report PDF](../report/Final_ML_Project_Report.pdf) and [editable report](../report/Final_ML_Project_Report.docx) describe the study. The [frozen settings](../configs/frozen_model_configurations.json), [final test table](../results/metrics/final/final_test_results.csv), [paired comparisons](../results/metrics/final/final_experiment_ab_comparison.csv) and [final figures](../results/figures/final/) support the results. Slide 8 draws the [test ROC points](../results/metrics/final/roc_curve_points.csv) separately for each family and uses [validation permutation importance](../results/metrics/final/permutation_importance.csv) for interpretation.

## Before submission

The team confirmed **25% each**. The report records specific work for Faris, Amar and Davud. The repository and available commit history do not identify a specific completed research task for Ena. Slide 10 distinguishes her assigned speaking role. Confirm her completed work with the team and add it to the editable table before submission. Ensure the report reflects the same tasks and shares.

Check the existing report PDF for missing name characters and mismatched figure references. The presentation uses the verified authors of the [BiLSTM paper](https://doi.org/10.22452/mjcs.vol34no3.2) and the [seven-region study](https://doi.org/10.1016/j.eswa.2022.117836). Review report references 1 and 3 against these records.

One team member should upload the PowerPoint by **28 December 2026 at 08:00** and the final report by **30 December 2026**, with the full project code and the [Kaggle dataset URL](https://www.kaggle.com/datasets/datasnaek/youtube-new). Keep the Word rehearsal files and this guide internal.
