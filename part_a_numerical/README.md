# Part A --- Numerical Data

## 1. Overview

Part A focuses on the numerical-data regression task. The goal is to
prepare the car dataset, understand its features through Exploratory
Data Analysis (EDA), train regression models, and evaluate how well they
predict the car `MSRP`.

The target variable is `MSRP`. The two models used in this part are:

-   **Linear Regression** --- a linear model that estimates the target
    using a weighted combination of the input features.
-   **K-Nearest Neighbors (KNN) Regression** --- predicts a car's price
    using the target values of its nearest examples in the feature
    space.

This README explains not only what was done, but also why the workflow
was designed this way.

## 2. Why are there two prepared dataset versions?

We keep two separate versions of the prepared data because EDA and model
training have different requirements.

### 2.1 EDA dataset --- `car dataset (EDA).csv`

This version is intended for understanding the original data and
producing plots.

-   Categorical columns remain in their readable/original form.
-   We do not apply the model-training encoding to this file.
-   Keeping categories readable makes plots and group-based analysis
    easier to interpret. For example, a chart can display actual vehicle
    styles or transmission types instead of encoded numeric
    representations.
-   This file is used for EDA and feature understanding, not as the
    final encoded input to the models.

### 2.2 Encoded dataset --- `car dataset (encoded).csv`

This version is intended for machine-learning training and evaluation.

Most machine-learning estimators require numerical input. Therefore,
categorical features are transformed into numerical representations in
this version. The encoded dataset also contains the `Dataset` column,
which identifies whether each row belongs to `Train`, `Validation`, or
`Test`.

Keeping these files separate prevents the encoding required by the
models from making the EDA dataset harder to read and explain.

## 3. Data cleaning

The original car dataset contains 11,914 rows and 16 columns.

The cleaning process handles missing values as follows:

  -----------------------------------------------------------------------
  Feature                             Treatment
  ----------------------------------- -----------------------------------
  `Market Category`                   Missing values are replaced with
                                      `Unknown`.

  `Engine Fuel Type`                  Rows with missing values are
                                      removed.

  `Engine HP`                         Missing values are imputed using
                                      the training-set median.

  `Engine Cylinders`                  Converted to pandas nullable
                                      integer type (`Int64`), then
                                      missing values are imputed using
                                      the training-set median.

  `Number of Doors`                   Rows with missing values are
                                      removed.
  -----------------------------------------------------------------------

Duplicate rows are then removed. This removes 715 duplicate records,
leaving 11,190 rows.

### Why use the median for numerical missing values?

The median is less affected by extreme values than the mean. This is
useful for car features such as horsepower, where the distribution can
contain unusually high values.

The imputation values are learned from the training data and then
applied to the other splits. This is important because validation and
test data must not influence preprocessing decisions learned during
training.

### Outliers

The IQR method identified 509 potential outliers in `Engine HP`. These
observations were retained rather than automatically deleted. An unusual
value is not necessarily an invalid value: high-performance cars can
naturally have much higher horsepower than ordinary cars.

## 4. Exploratory Data Analysis (EDA)

EDA is performed on the readable, non-model-encoded dataset.

The purpose of EDA is to understand:

-   Feature distributions and skewness.
-   Relationships between numerical features and `MSRP`.
-   Differences in `MSRP` across categories.
-   Correlations between numerical features.
-   Potential outliers and unusual patterns.

Plots such as histograms, box plots, bar charts, scatter plots, and
correlation heatmaps help reveal these patterns.

For example, `MSRP` is strongly right-skewed: most cars are concentrated
at lower prices, while a small number of luxury or exotic cars have very
high prices. These extreme prices are relevant when interpreting
regression errors, especially RMSE.

Categorical values are kept readable during EDA so that plots
communicate the actual meaning of each category.

## 5. Train, Validation, and Test splitting

After cleaning, the data is divided into three subsets:

  ------------------------------------------------------------------------
  Subset                      Approximate proportion Purpose
  --------------------- ---------------------------- ---------------------
  Train                                          70% Learn model
                                                     parameters and fit
                                                     preprocessing
                                                     transformations.

  Validation                                     15% Compare model
                                                     settings and select
                                                     hyperparameters.

  Test                                           15% Perform the final
                                                     evaluation after
                                                     model decisions have
                                                     been made.
  ------------------------------------------------------------------------

### 5.1 Shuffling and stratification

The split uses randomized shuffling with fixed `random_state` values so
that the experiment can be reproduced.

The target `MSRP` is continuous, so it is first divided into
approximately equal-frequency groups using `pandas.qcut` with up to 10
quantile bins. The resulting bin labels are used with `stratify` during
`train_test_split`.

This is a practical way to preserve a similar distribution of
target-price ranges across the subsets. Without stratification, random
splitting could place a disproportionate number of expensive cars in one
subset.

`duplicates="drop"` in `qcut` handles repeated bin boundaries. It drops
duplicate boundaries; it does **not** remove dataset rows.

The first split separates 70% for training and 30% temporarily. The
temporary 30% is then divided equally into Validation and Test, giving
approximately 70% / 15% / 15%.

### 5.2 What does each subset do?

-   **Train:** The model learns from these examples. Scalers and
    encoders that learn parameters are fitted using Train only.
-   **Validation:** Used to compare candidate settings, such as
    different values of `k` in KNN. It helps us make model decisions
    without using the Test set.
-   **Test:** Kept separate until final evaluation. It estimates
    performance on unseen data after the model and its settings have
    been selected.

The Test set should not be used to choose `k`, fit a scaler, fit an
encoder, or make other training decisions. Using it in those steps would
cause data leakage and make the final evaluation less trustworthy.

## 6. Encoding and preprocessing for model training

Categorical features are transformed into numerical features in the
encoded dataset so that the regression models can process them.

The preprocessing includes the encoders used by the project, such as:

-   **One-Hot Encoding** for selected categorical features, including
    `Transmission Type`, `Driven_Wheels`, `Vehicle Size`,
    `Engine Fuel Type`, and `Vehicle Style`.
-   **Target Encoding** for `Make` and `Model`, where the encoding is
    learned from the training data and its target values.
-   **MultiLabelBinarizer** for the multi-category `Market Category`
    feature.

The encoders are fitted on Train only, then applied to Validation and
Test. This prevents information from the validation or test targets from
leaking into the learned encodings.

The EDA dataset remains separate and readable; the encoded dataset is
the model-ready representation.

## 7. Linear Regression

Linear Regression models the relationship between the input features and
the target as a weighted sum:

`Predicted MSRP = b + w1*x1 + w2*x2 + ... + wn*xn`

The model learns the coefficients (`w`) and intercept (`b`) from the
training examples by minimizing the sum of squared prediction errors.

The project uses scikit-learn's `LinearRegression` estimator through a
small wrapper class. A `MinMaxScaler` is fitted on the training features
and then used to transform Validation and Test features. The same fitted
scaler must be reused for every later prediction; it must not be fitted
again on Validation or Test.

Scaling is not mathematically required for ordinary least-squares Linear
Regression in the same way it is important for distance-based KNN, but
the project applies it consistently in this Linear Regression
implementation.

### Linear Regression: from scratch vs. scikit-learn

A from-scratch implementation means writing the learning procedure
ourselves---for example, implementing the coefficient calculation or
gradient-descent updates, prediction, and loss calculation---rather than
calling a ready-made estimator.

With scikit-learn, the library provides the tested optimization and
estimator implementation through `LinearRegression`; our code handles
preparing the inputs, fitting the estimator, predicting, and evaluating
the results.

These are two ways to implement the **same model family**. They should
not be confused with KNN, which is a different algorithm with a
different prediction mechanism. Only describe a from-scratch
implementation as part of the submitted project if a corresponding
implementation file is actually present in Part A.

## 8. KNN Regression

KNN is an instance-based, distance-based regression algorithm. It does
not learn a single global linear equation. Instead, for a new example,
it finds the `k` closest training examples and uses their target values
to make a prediction.

The project uses scikit-learn's `KNeighborsRegressor` with:

-   `weights="distance"` so closer neighbors have more influence on the
    prediction.
-   Candidate odd values of `k` from 1 through 49.
-   Validation R² to select the best value of `k`.

The selected value is then used to fit the final KNN model on Train and
evaluate it on the held-out subsets.

### Why does KNN need scaling?

KNN compares distances between rows. If one feature has values in the
thousands while another ranges only from 0 to 1, the large-scale feature
can dominate the distance calculation.

Therefore, the numerical features used by KNN are standardized with
`StandardScaler`:

1.  Fit the scaler on `X_train`.
2.  Transform `X_train`.
3.  Transform `X_validation` and `X_test` using that same fitted scaler.

Fitting the scaler on all rows before splitting would leak information
about the validation and test distributions into training.

### Linear Regression vs. KNN

  -----------------------------------------------------------------------
  Aspect                  Linear Regression       KNN Regression
  ----------------------- ----------------------- -----------------------
  Main idea               Learns a global linear  Uses nearby training
                          relationship.           examples to predict.

  Learning behavior       Learns coefficients     Stores training
                          during fitting.         examples and uses
                                                  neighbors at prediction
                                                  time.

  Prediction              Applies the learned     Combines target values
                          linear equation.        from the nearest
                                                  neighbors.

  Scaling                 Not inherently          Important because
                          distance-based.         distances determine the
                                                  neighbors.

  Main setting considered Linear model            Number of neighbors `k`
  here                    parameters.             and distance weighting.
  -----------------------------------------------------------------------

Both models solve a regression task, but they learn and predict in
fundamentally different ways.

## 9. Model evaluation

The models are evaluated using the following regression metrics:

-   **MAE (Mean Absolute Error):** The average absolute difference
    between actual and predicted prices. It is expressed in the same
    unit as `MSRP`.
-   **MSE (Mean Squared Error):** The average squared prediction error.
    Large errors receive a much greater penalty.
-   **RMSE (Root Mean Squared Error):** The square root of MSE. It is in
    the same unit as `MSRP` and is more sensitive to large errors than
    MAE.
-   **R² (Coefficient of Determination):** Measures how much of the
    target variance is explained by the model relative to a baseline
    that predicts the target mean. A higher value generally indicates a
    better fit; it can be negative when the model performs worse than
    that baseline.

Validation metrics support model selection. Test metrics are reported as
the final estimate of performance on unseen data.

## 10. Test error analysis

Overall metrics do not explain which individual predictions are
difficult for the model. Test error analysis therefore compares each
test row's actual and predicted `MSRP`, then calculates:

-   Error = Actual − Predicted
-   Absolute Error = `abs(Error)`

Sorting by absolute error highlights the examples with the largest
prediction mistakes.

The car dataset contains a very small number of extremely expensive
cars. These examples can have a large effect on RMSE because errors are
squared before averaging.

A separate diagnostic calculation may also inspect performance after
excluding test examples above a chosen price threshold. This is only an
additional analysis to understand the influence of extreme prices. The
official Test evaluation must still include **all** test examples; the
diagnostic result must not replace the official result or be presented
as the model's main test score.

## 11. Reproducibility and avoiding data leakage

The workflow follows these principles:

1.  Split the data before fitting learned preprocessing transformations.
2.  Fit imputers, encoders, and scalers using Train only.
3.  Apply the already-fitted transformations to Validation and Test.
4.  Use Validation to select model settings, including KNN's `k`.
5.  Keep Test out of model selection and use it for final evaluation.
6.  Use fixed random states in the randomized split to make the split
    reproducible.

These steps make the evaluation more reliable because information from
held-out examples is not used to train the preprocessing pipeline or
select model settings.

## 12. Project files and execution

The Part A directory contains the dataset, EDA, model-training, and
model-evaluation materials. Important dataset files include:

-   `Dataset/car dataset (EDA).csv` --- cleaned, readable dataset for
    EDA.
-   `Dataset/car dataset (encoded).csv` --- encoded dataset used by the
    models, including the split label.

Run the preprocessing step that creates the encoded dataset before
running the model-training/evaluation notebooks or scripts that depend
on it. Run EDA using the EDA dataset. Then train and evaluate Linear
Regression and KNN using the encoded dataset.

File and folder names can vary if the repository structure has been
changed. Use the actual paths present in the Part A directory and keep
the data-loading paths relative to the script/notebook location where
possible.

------------------------------------------------------------------------

**Scope:** This README documents Part A (Numerical Data) only. It does
not describe the other project parts.
