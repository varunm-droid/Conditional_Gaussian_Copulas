# Conditional Gaussian Copulas for Time Series

This repository provides a **Julia implementation** of Conditional Gaussian Copulas, based on the paper:

> Bruno Rémillard, Nicolas Papageorgiou, Frédéric Soustra

I utilize **Algorithm 1 (from the paper)** (with Laplacian distribution as margins) and a **Gaussian Copula** to generate conditional distributions and scenarios for residuals of time series models.

---

## Overview

The methodology is based on **Conditional Gaussian Copulas** where the temporal dependence structure of time series residuals is modeled using a Gaussian Copula.

* Temporal Copula (denoted as $C_{temporal}$) is constructed for:

$X_1(t), \dotsc, X_m(t) | X_1(t-1), \dotsc, X_m(t-1)$

  where $X_i$ are the residuals of the $i^{th}$ modeled variable.

* Estimate $C_{temporal}$.

* Compute the Variance-Covariance matrix of $C_{temporal}$.

* Partition the correlation matrix:

$$
R = \begin{bmatrix}
R_{11} & R_{12} \\
R_{21} & R_{22}
\end{bmatrix}
$$

From this partition, define:

* **Conditional Variance:**

  $\Omega = R_{22} - R_{21} R_{11}^{-1} R_{12}$

* **Regression Coefficient:**

  $B = R_{21} R_{11}^{-1}$

Thus, the **conditional distribution** of $X_2 | X_1 = x_1$ is:

* Mean (Location): $B x_1$
* Scale (Correlation Matrix): $\Omega$

---

## Algorithm for Scenario Generation

This algorithm generates synthetic scenarios from time series residuals using the Conditional Gaussian Copula framework.

**Step-by-step procedure:**

1. Initialize:

   * Create an empty list `X` to store residuals.

2. Draw initial residuals:

   * $X_0 \sim$ Gaussian Copula with variance-covariance matrix $R_{11}$.

3. Iterative generation:
   * For $t \in [1, 8759]$: (8759 because we have hourly dataset for a year - but this can be adapted to any time frequency)

     * Draw $X_0' \sim$ Gaussian Copula with variance-covariance matrix $\Omega$.
     * Compute:

       $X(t) = X_0' + B X(t-1)$

4. Repeat the above procedure $n$ times to generate $n$ scenarios.

---

## Applications

* Scenario generation for time series residuals.
* Stress testing and risk management.
* Modeling temporal dependence structures using copulas.

---

## References

* Bruno Rémillard, Nicolas Papageorgiou, Frédéric Soustra. *Conditional Gaussian Copulas*.

---
