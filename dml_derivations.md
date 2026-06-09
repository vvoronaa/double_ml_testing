# DML derivations

Author: Victoria Voronkova

## Introduction

Here I rewrite the results from the paper "Double/debiased machine learning for treatment and structural parameters" by Chernozhukov et al. (2018) in my own words. After that, I implement these derivations in Python, apply the models to simulated data to verify the correctness, and then apply the models to real-world datasets. This should be viewed as purely my understanding of the research results and applications of them; it should not be viewed as a scientific work by any means.

## Why do we care and what do we get?

When we try to perform causal inference with datasets, there is often an issue with having many parameters in the model that we "do not care for", but have to include nonetheless. These are nuisance controls. In the classical OLS model, we have a very strong result from the Frisch–Waugh–Lovell theorem, which shows that the following models are identical with respect to estimating $\hat{\beta}_1$. The models themselves are not identical, but the estimators $\hat{\beta}_1$ are:

$$
\text{Full regression:} \qquad
y = D\beta_1 + X\beta_2 + e
$$

$$
\text{FWL residual regression:} \qquad
\tilde{y} = \tilde{D}\beta_1
$$

where

$$
\tilde{y} = y - P_X y,
$$

$$
\tilde{D} = D - P_X D,
$$

and

$$
P_X = X(X'X)^{-1}X'.
$$

The issue with OLS arises when the conditional expectation of $y$ given $X$ is nonlinear. Chernozhukov et al. (2018) show that we can use a slightly different residual form:

```math
\tilde{y}^{*} = y - \hat{g}(X),
\qquad
\tilde{D}^{*} = D - \hat{\ell}(X),
```

where

$$
\hat{\ell}(X) = \widehat{\mathbb{E}}[D \mid X]
$$

and

$$
\hat{g}(X) = \widehat{\mathbb{E}}[y \mid X]
$$

are found using machine learning models. The choice of machine learning method in DML should match how the nuisance function is likely to behave: use sparse methods when only a few variables matter, tree-based methods when the relationship is nonlinear with splits or interactions, neural networks when the structure is more complex, and ensembles when we are unsure which approximation works best.

The final estimator is obtained by

```math
\check{\beta}_1
=
\left((\tilde{D}^{*})(\tilde{D}^{*})\right)^{-1}
(\tilde{D}^{*})\tilde{y}^{*}.
```

This estimator is asymptotically consistent when using k-fold cross-prediction for finding $\hat{g}(X)$ and $\hat{\ell}(X)$. In particular, cross-fitting removes overfitting bias, and together with suitable convergence rates of the nuisance estimators, the estimator is root-$n$ consistent and asymptotically normal. The paper goes beyond this and gives a more general statement on the consistency of $\check{\beta}_1$ for many final models, not only the linear one described here.

## Standard errors

Since the final step is an OLS regression of $\tilde{y}^{*}$ on $\tilde{D}^{*}$, the estimator's variance is the usual heteroskedasticity-robust form:

```math
\widehat{\mathrm{Var}}(\check{\beta}_1)
=
\frac{\sum_i (\tilde{D}_i^{*})^2 \hat{e}_i^2}{\left(\sum_i (\tilde{D}_i^{*})^2\right)^2},
\qquad
\hat{e}_i = \tilde{y}_i^{*} - \check{\beta}_1 \tilde{D}_i^{*}.
```

The standard error is therefore

```math
\mathrm{SE}(\check{\beta}_1)
=
\sqrt{\widehat{\mathrm{Var}}(\check{\beta}_1)}.
```

A 95% confidence interval is

```math
\check{\beta}_1 \pm 1.96 , \mathrm{SE}(\check{\beta}_1).
```

Cross-fitting lets us ignore the estimation noise in the nuisance functions asymptotically, so treating the residuals as data is justified.

## CATE estimation with DML

To estimate treatment effect heterogeneity, or the Conditional Average Treatment Effect (CATE), we need to change the final model slightly and add an interaction effect:

```math
\tilde{y}^{*}
=
\tilde{D}^{*} \beta_1 + X \tilde{D}^{*} \beta_2 + e.
```

This way, we can track how the treatment effects differ among individuals.

## The procedure

Having all the formulas we need, we can outline an algorithm that we can use to write the code:

1. Identify the treatment variable $D$ and nuisance controls $X$.
2. Choose the machine learning model and estimate  
   $\hat{\ell}(X) = \widehat{\mathbb{E}}[D \mid X]$ and  
   $\hat{g}(X) = \widehat{\mathbb{E}}[y \mid X] $  
   with k-fold cross-fitting, then find the corresponding residuals.
3. Fit the final OLS model with the residuals we found, depending on whether we are estimating ATE or CATE.

This is it. I do not aim to do science here or uncover hidden truths. I just offer here to follow my thought process in learning about the topic and implementing the model in code.

## Reference:

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/Debiased Machine Learning for Treatment and Structural Parameters. The Econometrics Journal, 21(1), C1–C68.
