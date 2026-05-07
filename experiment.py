"""
Synthetic ridge-regression experiment for aligned multi-source weighting.

Goal:
    Test whether weighting multiple ridge-regression sources can improve both
    statistical risk and optimization geometry by reshaping the aggregate
    covariance matrix.

Core idea:
    Each source j has a covariance Sigma_j and shares the same true parameter
    beta_star. The paper's ridge algorithm chooses weights by controlling the
    spectral radius of the weighted covariance

        Sigma(w) = sum_j w_j Sigma_j.

    The main SDP minimizes lambda_max(Sigma(w)). The noise-aware SDP additionally
    controls the effective noise covariance

        Sigma_noise(w) = sum_j w_j^2 sigma_j^2 Sigma_j.

    This is the PSD/ridge analogue of the later signed-operator story for deep
    linear networks, except here covariance matrices are positive semidefinite,
    so weighted aggregation does not create signed cancellation.
"""

import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt

# Avoid blocking execution on macOS when many plots are generated from the script.
# Figures are saved to PDF; they do not need to pop up one-by-one.
SHOW_PLOTS = False

# CVXPY is used only for the SDP weight optimizers:
#   min_w lambda_max(sum_j w_j Sigma_hat_j)
# and its noise-aware variant from the paper.
# If `import cvxpy as cp` fails, install it in the same Python environment used
# by VS Code / your terminal:
#   python -m pip install cvxpy clarabel scs
# Common issue: VS Code may be using a different interpreter from the one where
# cvxpy was installed. Check the active interpreter in the bottom-right corner.


def make_covariances(d: int, delta: float):
    """
    Build three balanced, block-complementary diagonal source covariances.

    Delta controls the coverage gap. Small delta means a source has almost no
    information in its weak directions.

    The coordinates are split into three equally sized blocks. Each source has
    high variance on one block and low variance on the other two blocks:

        Sigma1: strong on block 1, weak on blocks 2 and 3.
        Sigma2: weak on block 1, strong on block 2, weak on block 3.
        Sigma3: weak on blocks 1 and 2, strong on block 3.

    This avoids the earlier asymmetric design where one source covered almost
    all coordinates. No single source is sufficient; the point of the experiment
    is to test whether weighting can recover full directional coverage.
    """
    if d % 3 != 0:
        raise ValueError("d must be divisible by 3 for balanced block covariances.")

    block_size = d // 3
    Sigmas = []

    for j in range(3):
        diag = delta * np.ones(d)
        start = j * block_size
        end = (j + 1) * block_size
        diag[start:end] = 1.0
        Sigmas.append(np.diag(diag))

    return Sigmas


def sample_dataset(Sigma, beta_star, sigma_noise, n, rng):
    """
    Sample one ridge-regression source.

    Rows of X are examples x_i ~ N(0, Sigma). The response uses the same
    beta_star for every source, so the objectives are aligned. The only source
    heterogeneity is covariance geometry and noise level.
    """
    d = Sigma.shape[0]
    X = rng.multivariate_normal(mean=np.zeros(d), cov=Sigma, size=n)
    y = X @ beta_star + rng.normal(loc=0.0, scale=sigma_noise, size=n)
    return X, y


def empirical_stats(X, y):
    """
    Compute the empirical covariance and empirical cross moment.

    Sigma_hat = X^T X / n is the Hessian of the source least-squares loss.
    b_hat     = X^T y / n is the source input-output moment.

    Ridge regression solves (Sigma_hat + lambda I) beta = b_hat in the
    single-source case. The multi-source version just weights these objects.
    """
    n = X.shape[0]
    Sigma_hat = (X.T @ X) / n
    b_hat = (X.T @ y) / n
    return Sigma_hat, b_hat


def fit_weighted_ridge(Sigma_hats, b_hats, w, lam):
    """
    Fit the weighted ridge estimator.

    The weighted loss is
        sum_j w_j (1 / 2n_j) ||X_j beta - y_j||^2 + (lambda / 2)||beta||^2.

    Its normal equation is
        (sum_j w_j Sigma_hat_j + lambda I) beta = sum_j w_j b_hat_j.

    This is the object whose spectrum the SDP is trying to improve.
    """
    d = Sigma_hats[0].shape[0]
    A = sum(w[j] * Sigma_hats[j] for j in range(len(w))) + lam * np.eye(d)
    b = sum(w[j] * b_hats[j] for j in range(len(w)))
    return np.linalg.solve(A, b)


def worst_source_risk(beta_hat, beta_star, Sigmas):
    """
    Evaluate worst-source population prediction error.

    For a source with population covariance Sigma_k, the excess prediction risk
    of beta_hat under the realizable linear model is
        (beta_hat - beta_star)^T Sigma_k (beta_hat - beta_star).

    We take the max over k because the paper's AMOO framing cares about doing
    well on all aligned objectives, not only average performance.
    """
    err = beta_hat - beta_star
    risks = [float(err.T @ Sigma @ err) for Sigma in Sigmas]
    return max(risks)


def condition_number(Sigma_hats, w, lam):
    """
    Compute the condition number of the weighted ridge Hessian.

    A smaller condition number means first-order optimization is geometrically
    easier: gradient descent does not crawl in low-curvature directions while
    being constrained by high-curvature directions.
    """
    d = Sigma_hats[0].shape[0]
    A = sum(w[j] * Sigma_hats[j] for j in range(len(w))) + lam * np.eye(d)
    evals = np.linalg.eigvalsh(A)
    return float(evals[-1] / evals[0])

# --- New helper functions ---
def spectral_radius(Sigma_hats, w):
    """
    Compute lambda_max of the weighted empirical covariance Sigma_hat(w).

    This is the quantity minimized by the spectral SDP in Algorithm 1.
    """
    Sigma_w = sum(w[j] * Sigma_hats[j] for j in range(len(w)))
    return float(np.linalg.eigvalsh(Sigma_w)[-1])


def noise_spectral_radius(Sigma_hats, w, sigmas):
    """
    Compute lambda_max of the effective empirical noise covariance.

    Sigma_noise(w) = sum_j w_j^2 sigma_j^2 Sigma_hat_j.

    This is the quantity controlled by the second SDP constraint in the
    heterogeneous-noise surrogate.
    """
    Sigma_noise_w = sum((w[j] ** 2) * (sigmas[j] ** 2) * Sigma_hats[j] for j in range(len(w)))
    return float(np.linalg.eigvalsh(Sigma_noise_w)[-1])


def solve_spectral_sdp(Sigma_hats):
    """
    Choose weights to mimimize the maximal eigenvalue of the weighted covariance (proposition 8)

    This matches Algorithm 1:
        min_{w in simplex, t} t
        s.t. sum_j w_j Sigma_hat_j <= t I.

    Interpretation:
        lambda_max(Sigma(w)) is the smoothness constant of the unregularized
        weighted least-squares objective. The Hessian of ridge is
        Sigma(w) + lambda I, whose largest eigenvalue is lambda_max(Sigma(w)) + lambda.
        Reducing lambda_max therefore reduces the largest curvature direction,
        which is one optimization bottleneck for gradient descent step size.
    """
    J = len(Sigma_hats)
    d = Sigma_hats[0].shape[0]

    w = cp.Variable(J, nonneg=True)
    t = cp.Variable()

    Sigma_w = sum(w[j] * Sigma_hats[j] for j in range(J))

    constraints = [
        # Weight sum constraint
        cp.sum(w) == 1,
        # Spectral radius constraint: Sigma(w) <= t I
        Sigma_w << t * np.eye(d),
    ]

# Objective: minimize t, which upper bounds the spectral radius of Sigma(w).
    problem = cp.Problem(cp.Minimize(t), constraints)
    problem.solve(solver=cp.CLARABEL, verbose=False)

    if w.value is None:
        problem.solve(solver=cp.SCS, verbose=False)

    if w.value is None:
        raise RuntimeError("Spectral-radius SDP failed with CLARABEL and SCS.")

    w_val = np.maximum(w.value, 0)
    w_val = w_val / w_val.sum()
    return w_val



def solve_noise_aware_sdp(Sigma_hats, sigmas, alpha=0.5):
    """
    Noise-aware SDP from the paper's heterogeneous-variance surrogate.

    This solves a DCP-compatible epigraph version of the paper's surrogate:
        min_{w,u,t,s} alpha t + (1 - alpha) s
        s.t. sum_j w_j Sigma_hat_j <= t I,
             sum_j u_j sigma_j^2 Sigma_hat_j <= s I,
             u_j >= w_j^2,
             w in simplex.

    At the optimum, the auxiliary variables u_j are driven toward w_j^2 because
    the objective minimizes s. This makes the program equivalent in spirit to the
    paper's intended effective-noise control while obeying CVXPY's DCP rules.

    The first constraint controls the spectral radius of the aggregate Hessian.
    The second controls an epigraph upper bound on the spectral radius of the
    effective noise covariance.

    In the homogeneous-noise case, this does not need to detect anything special:
    the same program remains valid. The noise term becomes less informative than
    in the heterogeneous case, and the method typically behaves similarly to the
    spectral-radius SDP when alpha is close to 1.
    """
    J = len(Sigma_hats)
    d = Sigma_hats[0].shape[0]

    w = cp.Variable(J, nonneg=True)
    t = cp.Variable()
    s = cp.Variable()
    u = cp.Variable(J, nonneg=True)

    Sigma_w = sum(w[j] * Sigma_hats[j] for j in range(J))
    # CVXPY does not allow cp.square(w[j]) multiplied directly into a PSD matrix
    # inequality. The auxiliary variables u_j make the PSD constraint affine,
    # while u_j >= w_j^2 preserves the intended quadratic noise weighting.
    Sigma_noise_w = sum((sigmas[j] ** 2) * u[j] * Sigma_hats[j] for j in range(J))

    constraints = [
        cp.sum(w) == 1,
        u >= cp.square(w),
        Sigma_w << t * np.eye(d),
        Sigma_noise_w << s * np.eye(d),
    ]

    objective = cp.Minimize(alpha * t + (1.0 - alpha) * s)
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.CLARABEL, verbose=False)

    if w.value is None:
        problem.solve(solver=cp.SCS, verbose=False)

    if w.value is None:
        raise RuntimeError("Noise-aware SDP failed with CLARABEL and SCS.")

    w_val = np.maximum(w.value, 0)
    w_val = w_val / w_val.sum()
    return w_val


def run_experiment(
    deltas=(0.01, 0.05, 0.1, 0.2),
    d=21,
    n=200,
    n_seeds=50,
    lam=1e-3,
    sigmas=(0.1, 0.2, 0.8),
    alpha=0.5,
):
    """
    Run the full delta sweep.

    For each delta and random seed:
        1. Build population covariances.
        2. Sample aligned source datasets with shared beta_star.
        3. Compute empirical source moments.
        4. Choose weights using each method.
        5. Fit weighted ridge and evaluate population risk/conditioning.

    The output stores raw seed-level results so we can report means and standard errors.

    Default setting:
        Equal noise across sources isolates the spectral-radius weighting story.
        For the professor-facing heterogeneous-variance ablation, call this
        function with sigmas=(0.1, 0.2, 0.8) or similar.
    """
    methods = ["uniform", "best_single", "spectral_sdp", "noise_aware_sdp"]
    results = {
        method: {
            "risk": [],
            "kappa": [],
            "weights": [],
            "lambda_max": [],
            "noise_lambda_max": [],
        }
        for method in methods
    }

    for delta in deltas:
        per_delta = {
            method: {
                "risk": [],
                "kappa": [],
                "weights": [],
                "lambda_max": [],
                "noise_lambda_max": [],
            }
            for method in methods
        }

        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            Sigmas = make_covariances(d, delta)
            beta_star = rng.normal(size=d) / np.sqrt(d)

            datasets = [
                sample_dataset(Sigmas[j], beta_star, sigmas[j], n, rng)
                for j in range(3)
            ]

            Sigma_hats = []
            b_hats = []
            for X, y in datasets:
                Sigma_hat, b_hat = empirical_stats(X, y)
                Sigma_hats.append(Sigma_hat)
                b_hats.append(b_hat)

            candidate_weights = {}

            candidate_weights["uniform"] = np.ones(3) / 3

            single_weights = [np.eye(3)[j] for j in range(3)]
            single_risks = []
            for w_single in single_weights:
                beta_hat = fit_weighted_ridge(Sigma_hats, b_hats, w_single, lam)
                single_risks.append(worst_source_risk(beta_hat, beta_star, Sigmas))
            # Oracle baseline: chooses the best single source using true population risk.
            # This is intentionally stronger than a practical method; it asks whether
            # mixing can beat even the best individual source in hindsight.
            candidate_weights["best_single"] = single_weights[int(np.argmin(single_risks))]

            candidate_weights["spectral_sdp"] = solve_spectral_sdp(Sigma_hats)

            candidate_weights["noise_aware_sdp"] = solve_noise_aware_sdp(
                Sigma_hats, sigmas=sigmas, alpha=alpha
            )

            for method, w in candidate_weights.items():
                beta_hat = fit_weighted_ridge(Sigma_hats, b_hats, w, lam)
                risk = worst_source_risk(beta_hat, beta_star, Sigmas)
                kappa = condition_number(Sigma_hats, w, lam)
                lmax = spectral_radius(Sigma_hats, w)
                noise_lmax = noise_spectral_radius(Sigma_hats, w, sigmas)

                per_delta[method]["risk"].append(risk)
                per_delta[method]["kappa"].append(kappa)
                per_delta[method]["weights"].append(w)
                per_delta[method]["lambda_max"].append(lmax)
                per_delta[method]["noise_lambda_max"].append(noise_lmax)

        for method in methods:
            results[method]["risk"].append(np.array(per_delta[method]["risk"]))
            results[method]["kappa"].append(np.array(per_delta[method]["kappa"]))
            results[method]["weights"].append(np.array(per_delta[method]["weights"]))
            results[method]["lambda_max"].append(np.array(per_delta[method]["lambda_max"]))
            results[method]["noise_lambda_max"].append(np.array(per_delta[method]["noise_lambda_max"]))

    return results, list(deltas), methods


def mean_and_se(arr):
    arr = np.asarray(arr)
    return arr.mean(), arr.std(ddof=1) / np.sqrt(len(arr))


def plot_results(results, deltas, methods):
    """
    Produce the three plots needed for the paper:
        1. Prediction risk versus coverage gap.
        2. Condition number versus coverage gap.
        3. Learned weights versus coverage gap.
    """
    labels = {
        "uniform": "Uniform",
        "best_single": "Best single",
        "spectral_sdp": "Spectral SDP",
        "noise_aware_sdp": "Noise-aware SDP",
    }

    plt.figure(figsize=(7, 4))
    for method in methods:
        means = []
        ses = []
        for arr in results[method]["risk"]:
            m, se = mean_and_se(arr)
            means.append(m)
            ses.append(se)
        plt.errorbar(deltas, means, yerr=ses, marker="o", capsize=3, label=labels[method])
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"Weak-direction variance $\Delta$")
    plt.ylabel(r"Worst-source prediction error")
    plt.title("Spectral-radius weighting: statistical performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ridge_risk_vs_delta.pdf")
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    plt.figure(figsize=(7, 4))
    for method in methods:
        means = []
        ses = []
        for arr in results[method]["kappa"]:
            m, se = mean_and_se(arr)
            means.append(m)
            ses.append(se)
        plt.errorbar(deltas, means, yerr=ses, marker="o", capsize=3, label=labels[method])
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"Weak-direction variance $\Delta$")
    plt.ylabel(r"Condition number $\kappa(\widehat\Sigma(w)+\lambda I)$")
    plt.title("Spectral-radius weighting: optimization geometry")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ridge_condition_vs_delta.pdf")
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    plt.figure(figsize=(7, 4))
    for method in methods:
        means = []
        ses = []
        for arr in results[method]["lambda_max"]:
            m, se = mean_and_se(arr)
            means.append(m)
            ses.append(se)
        plt.errorbar(deltas, means, yerr=ses, marker="o", capsize=3, label=labels[method])
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"Weak-direction variance $\Delta$")
    plt.ylabel(r"$\lambda_{\max}(\widehat\Sigma(w))$")
    plt.title("Spectral radius of weighted covariance")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ridge_lambda_max_vs_delta.pdf")
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    plt.figure(figsize=(7, 4))
    for method in methods:
        means = []
        ses = []
        for arr in results[method]["noise_lambda_max"]:
            m, se = mean_and_se(arr)
            means.append(m)
            ses.append(se)
        plt.errorbar(deltas, means, yerr=ses, marker="o", capsize=3, label=labels[method])
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"Weak-direction variance $\Delta$")
    plt.ylabel(r"$\lambda_{\max}(\widehat\Sigma_{\mathrm{noise}}(w))$")
    plt.title("Spectral radius of effective noise covariance")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ridge_noise_lambda_max_vs_delta.pdf")
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    for method in ["spectral_sdp", "noise_aware_sdp"]:
        weight_means = []
        for arr in results[method]["weights"]:
            weight_means.append(arr.mean(axis=0))
        weight_means = np.array(weight_means)

        plt.figure(figsize=(7, 4))
        for j in range(3):
            plt.plot(deltas, weight_means[:, j], marker="o", label=fr"$w_{j+1}$")
        plt.xscale("log")
        plt.xlabel(r"Weak-direction variance $\Delta$")
        plt.ylabel("Mean selected weight")
        plt.title(labels[method])
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"ridge_weights_{method}.pdf")
        if SHOW_PLOTS:
            plt.show()
        plt.close()

# --- Heterogeneous-noise sigma3 sweep experiment ---
def run_sigma3_sweep(
    sigma3_values=(0.1, 0.2, 0.4, 0.8, 1.2),
    delta=0.02,
    d=21,
    n=200,
    n_seeds=50,
    lam=1e-3,
    sigma1=0.1,
    sigma2=0.1,
    alpha=0.5,
):
    """
    Sweep the noise level of source 3 while keeping the geometry fixed.

    This is the cleaner heterogeneous-variance experiment for Remark 9:
        - Delta is fixed, so the source covariances have fixed complementary geometry.
        - sigma_3 varies, so source 3 becomes increasingly noisy.
        - Noise-aware SDP should downweight source 3 relative to uniform/spectral SDP.

    The output format mirrors run_experiment, except the x-axis is sigma_3.
    """
    methods = ["uniform", "best_single", "spectral_sdp", "noise_aware_sdp"]
    results = {
        method: {
            "risk": [],
            "kappa": [],
            "weights": [],
            "lambda_max": [],
            "noise_lambda_max": [],
        }
        for method in methods
    }

    for sigma3 in sigma3_values:
        sigmas = (sigma1, sigma2, sigma3)
        per_sigma = {
            method: {
                "risk": [],
                "kappa": [],
                "weights": [],
                "lambda_max": [],
                "noise_lambda_max": [],
            }
            for method in methods
        }

        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            Sigmas = make_covariances(d, delta)
            beta_star = rng.normal(size=d) / np.sqrt(d)

            datasets = [
                sample_dataset(Sigmas[j], beta_star, sigmas[j], n, rng)
                for j in range(3)
            ]

            Sigma_hats = []
            b_hats = []
            for X, y in datasets:
                Sigma_hat, b_hat = empirical_stats(X, y)
                Sigma_hats.append(Sigma_hat)
                b_hats.append(b_hat)

            candidate_weights = {}
            candidate_weights["uniform"] = np.ones(3) / 3

            single_weights = [np.eye(3)[j] for j in range(3)]
            single_risks = []
            for w_single in single_weights:
                beta_hat = fit_weighted_ridge(Sigma_hats, b_hats, w_single, lam)
                single_risks.append(worst_source_risk(beta_hat, beta_star, Sigmas))
            candidate_weights["best_single"] = single_weights[int(np.argmin(single_risks))]

            candidate_weights["spectral_sdp"] = solve_spectral_sdp(Sigma_hats)
            candidate_weights["noise_aware_sdp"] = solve_noise_aware_sdp(
                Sigma_hats, sigmas=sigmas, alpha=alpha
            )

            for method, w in candidate_weights.items():
                beta_hat = fit_weighted_ridge(Sigma_hats, b_hats, w, lam)
                risk = worst_source_risk(beta_hat, beta_star, Sigmas)
                kappa = condition_number(Sigma_hats, w, lam)
                lmax = spectral_radius(Sigma_hats, w)
                noise_lmax = noise_spectral_radius(Sigma_hats, w, sigmas)

                per_sigma[method]["risk"].append(risk)
                per_sigma[method]["kappa"].append(kappa)
                per_sigma[method]["weights"].append(w)
                per_sigma[method]["lambda_max"].append(lmax)
                per_sigma[method]["noise_lambda_max"].append(noise_lmax)

        for method in methods:
            results[method]["risk"].append(np.array(per_sigma[method]["risk"]))
            results[method]["kappa"].append(np.array(per_sigma[method]["kappa"]))
            results[method]["weights"].append(np.array(per_sigma[method]["weights"]))
            results[method]["lambda_max"].append(np.array(per_sigma[method]["lambda_max"]))
            results[method]["noise_lambda_max"].append(np.array(per_sigma[method]["noise_lambda_max"]))

    return results, list(sigma3_values), methods


def plot_sigma3_sweep(results, sigma3_values, methods):
    """
    Plot the heterogeneous-noise sweep over sigma_3.
    """
    labels = {
        "uniform": "Uniform",
        "best_single": "Best single oracle",
        "spectral_sdp": "Spectral SDP",
        "noise_aware_sdp": "Noise-aware SDP",
    }

    plt.figure(figsize=(7, 4))
    for method in methods:
        means = []
        ses = []
        for arr in results[method]["risk"]:
            m, se = mean_and_se(arr)
            means.append(m)
            ses.append(se)
        plt.errorbar(sigma3_values, means, yerr=ses, marker="o", capsize=3, label=labels[method])
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"Noisy-source standard deviation $\sigma_3$")
    plt.ylabel(r"Worst-source prediction error")
    plt.title(r"Heterogeneous-noise sweep at fixed $\Delta=0.02$")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ridge_sigma3_sweep_risk.pdf")
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    plt.figure(figsize=(7, 4))
    for method in methods:
        means = []
        ses = []
        for arr in results[method]["noise_lambda_max"]:
            m, se = mean_and_se(arr)
            means.append(m)
            ses.append(se)
        plt.errorbar(sigma3_values, means, yerr=ses, marker="o", capsize=3, label=labels[method])
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"Noisy-source standard deviation $\sigma_3$")
    plt.ylabel(r"$\lambda_{\max}(\widehat\Sigma_{\mathrm{noise}}(w))$")
    plt.title("Effective noise spectral radius")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ridge_sigma3_sweep_noise_lambda_max.pdf")
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    for method in ["spectral_sdp", "noise_aware_sdp"]:
        weight_means = []
        for arr in results[method]["weights"]:
            weight_means.append(arr.mean(axis=0))
        weight_means = np.array(weight_means)

        plt.figure(figsize=(7, 4))
        for j in range(3):
            plt.plot(sigma3_values, weight_means[:, j], marker="o", label=fr"$w_{j+1}$")
        plt.xscale("log")
        plt.xlabel(r"Noisy-source standard deviation $\sigma_3$")
        plt.ylabel("Mean selected weight")
        plt.title(labels[method])
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"ridge_sigma3_sweep_weights_{method}.pdf")
        if SHOW_PLOTS:
            plt.show()
        plt.close()


if __name__ == "__main__":
    # Main paper experiment: spectral-radius SDP and the noise-aware SDP surrogate.
    # The spectral SDP matches Algorithm 1. The noise-aware SDP matches the
    # heterogeneous-variance extension in Remark 9.
    # If the script is slow, reduce n_seeds to 10 while debugging; use n_seeds=50 for figures.
    results, deltas, methods = run_experiment()
    plot_results(results, deltas, methods)

    for method in methods:
        print("\n", method)
        for delta_idx, delta in enumerate(deltas):
            risk_mean, risk_se = mean_and_se(results[method]["risk"][delta_idx])
            kappa_mean, kappa_se = mean_and_se(results[method]["kappa"][delta_idx])
            w_mean = results[method]["weights"][delta_idx].mean(axis=0)
            lmax_mean, lmax_se = mean_and_se(results[method]["lambda_max"][delta_idx])
            noise_lmax_mean, noise_lmax_se = mean_and_se(results[method]["noise_lambda_max"][delta_idx])
            print(
                f"Delta={delta:.3f} | "
                f"risk={risk_mean:.4e} ± {risk_se:.2e} | "
                f"kappa={kappa_mean:.2f} ± {kappa_se:.2f} | "
                f"lambda_max={lmax_mean:.4e} ± {lmax_se:.2e} | "
                f"noise_lambda_max={noise_lmax_mean:.4e} ± {noise_lmax_se:.2e} | "
                f"mean_w={np.round(w_mean, 3)}"
            )

    # Professor-facing heterogeneous-noise experiment:
    # sweep sigma_3 at fixed geometry Delta=0.02.
    sigma_results, sigma3_values, sigma_methods = run_sigma3_sweep()
    plot_sigma3_sweep(sigma_results, sigma3_values, sigma_methods)
    print("Finished sigma_3 sweep.")