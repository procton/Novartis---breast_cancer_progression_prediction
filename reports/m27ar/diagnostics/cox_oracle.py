"""Independent Breslow oracle and small synthetic-cohort optimizer."""

import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2


def scalar_terms(time, event, x, beta):
    """Enumerate events and their risk sets, including same-day censoring."""
    eta = x @ beta
    ll = 0.0
    score = np.zeros(x.shape[1])
    information = np.zeros((x.shape[1], x.shape[1]))
    for index in np.flatnonzero(event):
        risk = time >= time[index]
        normalizer = logsumexp(eta[risk])
        weights = np.exp(eta[risk] - normalizer)
        mean = weights @ x[risk]
        centered = x[risk] - mean
        ll += eta[index] - normalizer
        score += x[index] - mean
        information += centered.T @ (weights[:, None] * centered)
    return ll, score, information


class Cohort:
    def __init__(self, time, event, x):
        order = np.argsort(-time, kind="stable")
        self.x = x[order]
        self.event = event[order].astype(bool)
        if not self.event.any():
            raise ValueError("no events")
        _, reverse_groups = np.unique(time[order], return_inverse=True)
        end = np.r_[np.flatnonzero(np.diff(reverse_groups)), len(order) - 1]
        sizes = np.diff(np.r_[-1, end])
        self.ends = np.repeat(end, sizes)[self.event]
        p = x.shape[1]
        self.xx = (self.x[:, :, None] * self.x[:, None, :]).reshape(len(order), p * p)
        self.event_total = self.x[self.event].sum(axis=0)

    def terms(self, beta):
        eta = self.x @ beta
        shift = float(eta.max())
        weights = np.exp(eta - shift)
        totals = np.cumsum(weights)[self.ends]
        if (totals <= 0).any():
            raise ValueError("nonfinite risk weight")
        mean = np.cumsum(weights[:, None] * self.x, axis=0)[self.ends] / totals[:, None]
        seconds = np.cumsum(weights[:, None] * self.xx, axis=0)[self.ends]
        p = len(beta)
        average_second = (seconds / totals[:, None]).sum(axis=0).reshape(p, p)
        return (
            float((eta[self.event] - shift - np.log(totals)).sum()),
            self.event_total - mean.sum(axis=0),
            average_second - mean.T @ mean,
        )

    def fit(self, initial=None):
        p = self.x.shape[1]
        beta = np.zeros(p) if initial is None else initial.copy()
        value, score, info = self.terms(beta)
        for _ in range(25):
            if np.linalg.norm(score, ord=np.inf) <= 1e-7:
                if np.linalg.eigvalsh(info)[0] <= 1e-6 or np.max(np.abs(beta)) >= 15:
                    raise ValueError("singular or near-monotone fit")
                return value, beta, info
            step = np.linalg.solve(info, score)
            for exponent in range(15):
                candidate = beta + step * 0.5**exponent
                if np.max(np.abs(candidate)) >= 15:
                    continue
                new_value, new_score, new_info = self.terms(candidate)
                if new_value >= value - 1e-10:
                    beta = candidate
                    value, score, info = new_value, new_score, new_info
                    break
            else:
                raise ValueError("no admissible Newton step")
        raise ValueError("iteration limit")


def nested_test(time, event, score, block, reduced):
    full = Cohort(time, event, np.column_stack((score, block)))
    value, beta, info = full.fit(np.r_[reduced[1], np.zeros(block.shape[1])])
    statistic = 2 * (value - reduced[0])
    if statistic < -1e-7:
        raise ValueError("invalid negative likelihood ratio")
    return float(chi2.sf(max(0, statistic), block.shape[1]))
