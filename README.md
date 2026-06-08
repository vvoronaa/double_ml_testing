# Double Machine Learning, rebuilding the estimator from scratch

This project is my attempt to understand Double / Debiased Machine Learning by actually implementing it, rather than just calling a package.

The focus is the partially linear DML estimator from Chernozhukov et al. (2018). I first test the method on simulated data, where the true treatment effect is known, and then apply it to the 401(k) eligibility example used in the original paper. At the end, I compare my own implementation with the `doubleml` library to check that the code is doing what it is supposed to do.

The basic idea is simple: instead of trying to model the treatment effect directly while also controlling for many confounders, we first remove the part of both the outcome and the treatment that can be explained by the controls. Then the treatment effect is estimated from what is left.

Formally, the model is

$$
Y = \theta D + g(X) + \varepsilon, \qquad D = m(X) + v.
$$

Here $Y$ is the outcome, $D$ is the treatment, and $X$ contains the controls. The parameter of interest is $\theta$. The functions $g(X)$ and $m(X)$ are nuisance components: they matter because they remove confounding, but they are not the final object we care about.

A naive approach would be to use a flexible ML model for the controls and then read off the treatment effect. The issue is that regularization and overfitting can contaminate the treatment effect estimate. DML avoids this by using two ingredients:

First, it residualizes both $Y$ and $D$ with respect to $X$. In other words, it estimates

$$
\mathbb{E}[Y \mid X]
\$$

and

$$
\mathbb{E}[D \mid X],
$$

then works with the residuals. Second, it uses cross-fitting, so the residuals are always computed out of sample. This is what makes the final estimate less sensitive to errors in the nuisance models.

## The repository has two main parts.

`dml_code.ipynb` contains the implementation and experiments. It includes the simulation, the hand-built DML estimator, the real-data 401(k) application, and the comparison with `doubleml`.

`dml_derivations.tex` and `dml_derivations.md` contain the theory notes. These are not meant to be a full formal paper, but they explain the Frisch-Waugh-Lovell / partialling-out logic, the cross-fitting procedure, and the standard error used in the notebook.

In the simulation section, I generate data from a partially linear model with a known true treatment effect, $\theta = 0.5$. The confounding is nonlinear, so a simple linear regression with linear controls is misspecified. This gives a useful setting to check whether DML is actually recovering the correct value.

The main result from the simulation is that the DML estimates are centered close to the true value. Across repeated simulations, the empirical coverage of the 95\% confidence intervals is also close to 95\%. This is important because the goal is not only to get a reasonable point estimate, but also to get valid inference.

For the real-data part, I use the 401(k) eligibility dataset. The treatment is eligibility for a 401(k) plan, and the outcome is net financial assets. Since there is no known true effect in this case, I check the result in two ways: by comparing my implementation with the `doubleml` package, and by using different nuisance learners.

## The results are roughly as follows:

| Method | Estimate | 95% CI |
| --- | ---: | --- |
| Naive OLS with linear controls | about 5,900  |  [2,909.1,  8,883.3] |
| DML with gradient boosting | about 8,500–9,400  | [6,247.6, 11,442.3] |
| DML with random forest | about 8,800 | [6,147.4, 11,441.5] |

The exact numbers move slightly depending on the learner, the fold split, and the number of repetitions. Still, the main pattern is stable: the naive linear estimate is lower than the DML estimates. This suggests that controlling for income and demographics only linearly leaves some confounding structure in the data.

The gradient boosting and random forest versions give similar results, and the hand-written estimator matches the `doubleml` implementation when the settings are aligned. That was the main check I wanted from the project: not just that the code runs, but that it behaves like a correct DML estimator.

The causal interpretation still depends on the usual conditional exogeneity assumption. In this context, the estimate should be read as the effect of 401(k) eligibility on net financial assets if eligibility is as-good-as-random after conditioning on the observed controls. The method helps with flexible adjustment and valid inference, but it does not remove the need for that identifying assumption.

## To run the notebook, install the dependencies:

```bash
pip install numpy pandas scikit-learn statsmodels matplotlib scipy doubleml
```

Then open `dml_code.ipynb` and run it from top to bottom. The computations are small enough for a regular laptop or a free Google Colab session. The 401(k) dataset is loaded through `doubleml` using `fetch_401K()`, so an internet connection is needed for that part.

## Reference:

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). *Double/Debiased Machine Learning for Treatment and Structural Parameters.* The Econometrics Journal, 21(1), C1–C68.

This is a learning project rather than a new empirical paper. The purpose is to rebuild the method, understand why it works, and reproduce the main idea of the original empirical example.