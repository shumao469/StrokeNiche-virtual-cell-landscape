"""Population-context response model with partial pooling and control cross-fitting."""
from dataclasses import dataclass
import hashlib
import numpy as np
from scipy.linalg import solve
def simplex_columns(z, means):
    """Project each column onto {y >= 0, sum(y) = n * mean} exactly."""
    z = np.asarray(z, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    if z.ndim != 2 or not len(z) or means.shape != (z.shape[1],):
        raise ValueError('Invalid population or mean shape.')
    if not np.isfinite(z).all() or not np.isfinite(means).all() or (means < 0).any():
        raise ValueError('Projection requires finite inputs and nonnegative means.')
    ordered = np.sort(z, axis=0)[::-1]
    k = np.arange(1, len(z) + 1)[:, None]
    thresholds = (np.cumsum(ordered, axis=0) - len(z) * means) / k
    active = ordered > thresholds
    rho = np.maximum(active.sum(0) - 1, 0)
    theta = thresholds[rho, np.arange(z.shape[1])]
    y = np.maximum(z - theta, 0)
    y[:, means == 0] = 0
    return y


def control_halves(cell_ids):
    """A fixed identity-only split; shared populations get the same split."""
    order = sorted(range(len(cell_ids)), key=lambda i: hashlib.sha256(str(cell_ids[i]).encode()).hexdigest())
    return np.asarray(order[::2]), np.asarray(order[1::2])


@dataclass
class ContextResponse:
    genes: np.ndarray
    conditions: np.ndarray
    delta: np.ndarray
    centres: np.ndarray
    scale: np.ndarray
    ratios: np.ndarray
    train_z: np.ndarray
    train_conditions: np.ndarray
    residuals: np.ndarray
    weights: np.ndarray
    coefficients: np.ndarray
    rho: float = 0.
    penalty: float = 1.
    enabled: bool = False
    crossfit: bool = False
    species: str = 'human'
    normalisation: str = 'log1p_cp10000'

    @classmethod
    def fit(cls, groups, genes, crossfit=False):
        # Each group: sample, known condition, control matrix, response matrix, control IDs.
        genes = np.asarray(genes, dtype=str)
        if not groups or len(set(genes)) != len(genes):
            raise ValueError('Unique genes and nonempty training groups required.')
        for sample, condition, c, y, ids in groups:
            if len(set(ids)) != len(c) or len(ids) != len(c):
                raise ValueError('Control identifiers must be unique within a population.')
            for x in [c, y]:
                if x.ndim != 2 or len(x) < 2 or x.shape[1] != len(genes) or not np.isfinite(x).all() or (x < 0).any():
                    raise ValueError('Invalid training expression.')
        conditions = np.array(sorted({g[1] for g in groups}))
        lookup = {c: i for i, c in enumerate(conditions)}
        delta, centres, ratios = [], [], []
        for condition in conditions:
            sub = [g for g in groups if g[1] == condition]
            centres.append(np.mean([g[2].mean(0) for g in sub], 0))
            delta.append(np.mean([g[3].mean(0)-g[2].mean(0) for g in sub], 0))
            cv = np.mean([g[2].var(0, ddof=1) for g in sub], 0)
            yv = np.mean([g[3].var(0, ddof=1) for g in sub], 0)
            ratios.append(np.clip(np.sqrt((yv+.01)/(cv+.01)), .25, 4))
        centres, delta = np.array(centres), np.array(delta)
        # Scale is estimated only from full baseline populations in fitting samples.
        deviations = np.array([g[2].mean(0)-centres[lookup[g[1]]] for g in groups])
        scale = np.maximum(np.sqrt(np.mean(deviations**2, 0)), .05)
        samples = sorted({g[0] for g in groups})
        counts = {s: sum(g[0] == s for g in groups) for s in samples}
        z, residuals, codes, weights = [], [], [], []
        for sample, condition, c, y, ids in groups:
            t = lookup[condition]
            means = [(c.mean(0), c.mean(0))]
            if crossfit:
                a, b = control_halves(ids)
                means = [(c[a].mean(0), c[b].mean(0)), (c[b].mean(0), c[a].mean(0))]
            for covariate, reference in means:
                z.append(np.clip((covariate-centres[t])/scale, -5, 5))
                residuals.append(y.mean(0)-reference-delta[t])
                codes.append(t)
                weights.append(1/(len(samples)*counts[sample]*len(means)))
        z, residuals, codes, weights = np.array(z), np.array(residuals), np.array(codes), np.array(weights)
        # Keep the condition intercept explicit under all weighting/split conventions.
        for t in range(len(conditions)):
            mask = codes == t
            residuals[mask] -= np.average(residuals[mask], axis=0, weights=weights[mask])
        return cls(genes, conditions, delta, centres, scale, np.array(ratios), z, codes, residuals,
                   weights, np.zeros_like(residuals), crossfit=crossfit)

    def configure(self, rho=0., penalty=1., enabled=True):
        if not np.isfinite(penalty) or not np.isfinite(rho) or penalty <= 0 or rho < 0:
            raise ValueError('Positive ridge penalty and nonnegative interaction required.')
        self.rho, self.penalty, self.enabled = float(rho), float(penalty), bool(enabled)
        if not enabled:
            self.coefficients = np.zeros_like(self.residuals)
            return self
        k = self.train_z @ self.train_z.T / len(self.genes)
        k *= 1 + rho * (self.train_conditions[:, None] == self.train_conditions[None, :])
        root = np.sqrt(self.weights)
        weighted = root[:, None]*k*root[None, :] + penalty*np.eye(len(k))
        self.coefficients = root[:, None]*solve(weighted, root[:, None]*self.residuals, assume_a='pos')
        return self

    def correction(self, control_mean, condition):
        if condition not in self.conditions:
            raise ValueError('Unseen conditions are outside this predictor contract.')
        t = list(self.conditions).index(condition)
        if not self.enabled:
            return np.zeros(len(self.genes))
        z = np.clip((np.asarray(control_mean)-self.centres[t])/self.scale, -5, 5)
        k = z @ self.train_z.T / len(self.genes)
        k *= 1 + self.rho * (self.train_conditions == t)
        return k @ self.coefficients

    def predicted_mean(self, control_mean, condition, amplitude=1.):
        if not np.isfinite(amplitude) or amplitude < 0:
            raise ValueError('Invalid response amplitude.')
        t = list(self.conditions).index(condition)
        d = self.delta[t] + self.correction(control_mean, condition)
        return np.maximum(np.asarray(control_mean) + amplitude*d, 0)

    def predict(self, expression, gene_ids, cell_ids, condition, *, amplitude=1., shape='identity',
                input_role='baseline_control', species='human', normalisation='log1p_cp10000'):
        if input_role != 'baseline_control' or species != self.species or normalisation != self.normalisation:
            raise ValueError('Baseline role, species or normalisation mismatch.')
        if not np.array_equal(gene_ids, self.genes):
            raise ValueError('Exact gene identities/order required.')
        x = np.asarray(expression, dtype=float)
        if x.ndim != 2 or not len(x) or x.shape[1] != len(self.genes) or len(cell_ids) != len(x) or len(set(cell_ids)) != len(x) or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError('Invalid baseline population.')
        if condition == '__no_intervention__':
            return x.copy()
        if condition not in self.conditions:
            raise ValueError('Unseen condition.')
        if shape not in ['identity', 'diagonal_0.5', 'diagonal_1.0']:
            raise ValueError('Unsupported shape.')
        mu = self.predicted_mean(x.mean(0), condition, amplitude)
        z = x-x.mean(0)
        if shape != 'identity':
            t = list(self.conditions).index(condition)
            beta = float(shape.split('_')[1])
            z *= 1 + beta*(self.ratios[t]-1)
        return simplex_columns(z, mu)

    def save(self, path):
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in vars(self).items()})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            v = {k: data[k].copy() for k in data.files}
        for k in ['rho', 'penalty']: v[k] = float(v[k])
        for k in ['enabled', 'crossfit']: v[k] = bool(v[k])
        for k in ['species', 'normalisation']: v[k] = str(v[k])
        return cls(**v)

