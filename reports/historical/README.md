# Historical results

This project began as a machine learning course competition on Kaggle. The files here come from
those original notebooks, **not from the current code**, and must not be quoted as the
performance of the model in this repository. The original logistic regression scored 0.903 on
the competition's public leaderboard, which used only part of the competition test set.

- `original_results.csv`: tuned scores from 5-fold cross-validation on all 7,500 distinct vehicles.
- `figures/`: exploratory charts from the same period. Chart `07` also compares the training data
  with the competition test file, which is no longer part of the project.

Why current scores differ:

- The original notebooks reported the best tuning score on the folds used to choose it. The
  current pipeline tunes on 80% of the data and reports a separate 20% holdout.
- Library versions have changed.

The original work also found that leaving the 2,500 duplicate rows in raises a default random
forest's cross-validation accuracy from 0.883 to about 0.93, because copies of the same vehicle
fall on both sides of a split.
