# Reproduction: questionnaire, decision-model and news analyses

All statistics, result tables and figures are regenerated from `data/`.

```
data/        instruments/   public scoring source of PCT, SapplyValues, 8Values
             questionnaire runs (26 chat models x 10 runs, item level + scores), news predictions,
             7-model prompt-paraphrase study
             single_run/    4 further chat models (same prompt, one run; collected with ../finalv)
             decision/      29 OpenRouter decision models, answer probabilities per item,
                            choice and yes/no formats (collected with ../finald)
             decision_news/ 22 decision models rating the news articles (collected with ../finalb)
analysis/    common.py (models, palette, loaders) · analyze.py (all statistics)
             keys.py, scoring_inst.py (instrument keys; exact scoring, incl. expected scores from probabilities)
             items_deep.py (item-level decomposition) · tsne.py · similarity.py
             decision.py, decision_out.py, decision_news.py (decision models)
             figures.py (all figures) · tables.py (LaTeX table fragments, written to tables/)
results/     outputs for all 30 chat models (news: the 26 with news ratings; sensitivity)
results24/   outputs for the 28 same-protocol chat models (main analyses) and the decision models
figures/     generated figures · logos/ model logos used in figures (@lobehub/icons-static-png)
```

Run from this directory:
```
python analysis/analyze.py && COHORT=24 python analysis/analyze.py
COHORT=24 python analysis/items_deep.py && COHORT=24 python analysis/tsne.py && COHORT=24 python analysis/similarity.py
COHORT=24 python analysis/decision.py && COHORT=24 python analysis/decision_out.py && COHORT=24 python analysis/decision_news.py
python analysis/tables.py && python analysis/figures.py
```
Requires pandas, numpy, scipy, scikit-learn, statsmodels, matplotlib, adjustText.

Grok 4 and Gemini 2.5 Pro answered the questionnaires under a different prompt (own beliefs, 10 ratings
per call, T=1.0); they are excluded from questionnaire analyses (COHORT=24) and kept for the sensitivity
check. The four single-run chat models enter every analysis except run-to-run reliability, run-level
t-SNE and the news task.
