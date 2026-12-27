"""
qiea.py - Quantum-Inspired Evolutionary Algorithm (QIEA), classical simulation.

WHAT MAKES IT "QUANTUM-INSPIRED" (and what does not)
  Following Han & Kim (2002), each candidate solution is stored not as a bit
  string but as a string of simulated Q-bits. A Q-bit is an angle theta with
  amplitudes (cos theta, sin theta); the probability of observing bit 1 is
  sin^2(theta). A fresh individual sits at theta = pi/4 (equal superposition,
  P=0.5 for every bit). Each generation:
    1. OBSERVE  - collapse every Q-bit to 0/1 by a random draw with P=sin^2(theta)
    2. EVALUATE - score the collapsed bit string with the fitness function
    3. ROTATE   - a rotation gate shifts theta toward the best solution found
                  so far, raising the probability of re-observing its bits
    4. MUTATE   - a rare NOT-style gate mirrors an angle (theta -> pi/2 - theta)
  This is a classical algorithm run on an ordinary CPU using a probabilistic
  representation borrowed from quantum computing. NO quantum hardware, NO
  quantum simulator, NO entanglement and NO quantum speed-up are involved or
  claimed.

  Compared against a budget-matched random search in the experiments, so any
  benefit (or lack of one) is measured rather than assumed.
"""
import numpy as np


class QIEA:
    def __init__(self, n_bits, fitness_fn, pop_size=6, generations=7, delta=0.05 * np.pi,
                 p_mutate=0.02, theta_clip=(0.05 * np.pi, 0.45 * np.pi), seed=42):
        self.n_bits, self.f = n_bits, fitness_fn
        self.pop_size, self.generations = pop_size, generations
        self.delta, self.p_mut, self.clip = delta, p_mutate, theta_clip
        self.rng = np.random.RandomState(seed)
        self.theta = np.full((pop_size, n_bits), np.pi / 4)      # equal superposition
        self.cache = {}
        self.history = []          # per generation: best fitness so far, mean fitness
        self.n_evals = 0

    def prob_one(self):
        return np.sin(self.theta) ** 2

    def observe(self):
        return (self.rng.rand(*self.theta.shape) < self.prob_one()).astype(int)

    def _eval(self, bits):
        key = tuple(int(b) for b in bits)
        if key not in self.cache:
            self.cache[key] = float(self.f(np.array(key))); self.n_evals += 1
        return self.cache[key]

    def run(self):
        best_bits, best_fit = None, -np.inf
        for g in range(self.generations):
            X = self.observe()
            fit = np.array([self._eval(x) for x in X])
            i = int(np.argmax(fit))
            if fit[i] > best_fit:
                best_fit, best_bits = fit[i], X[i].copy()
            # rotation gate toward global best, applied to individuals worse than the best
            for k in range(self.pop_size):
                if fit[k] >= best_fit:
                    continue
                diff = X[k] != best_bits
                direction = np.where(best_bits == 1, 1.0, -1.0)      # toward theta=pi/2 for a best bit of 1, toward 0 for 0
                self.theta[k] = np.where(diff, self.theta[k] + direction * self.delta, self.theta[k])
            mut = self.rng.rand(*self.theta.shape) < self.p_mut       # quantum NOT-style mutation
            self.theta = np.where(mut, np.pi / 2 - self.theta, self.theta)
            self.theta = np.clip(self.theta, *self.clip)
            self.history.append(dict(generation=g, best_fitness=best_fit, mean_fitness=float(fit.mean()),
                                     mean_prob_dev_from_half=float(np.abs(self.prob_one() - 0.5).mean()),
                                     cumulative_evals=self.n_evals))
        return best_bits, best_fit


def random_search(n_bits, fitness_fn, n_evals, seed=42):
    """Budget-matched control: uniform random bit strings, same number of distinct fitness evaluations."""
    rng = np.random.RandomState(seed); seen = {}; hist = []
    best_bits, best_fit = None, -np.inf
    while len(seen) < n_evals:
        b = rng.randint(0, 2, n_bits); key = tuple(b)
        if key in seen: continue
        seen[key] = float(fitness_fn(b))
        if seen[key] > best_fit: best_fit, best_bits = seen[key], b.copy()
        hist.append(dict(cumulative_evals=len(seen), best_fitness=best_fit))
    return best_bits, best_fit, hist
