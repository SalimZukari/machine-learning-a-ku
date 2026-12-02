import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

n = 20
mu = 0.35
reps = 1000000


np.random.seed(42)
data = np.random.binomial(n , mu, size=reps)

alphas = []
for i in range(50, 101, 5):
    alphas.append(round(i / 100, 2))
print(f"Alphas: {alphas}")
alphas = np.array(alphas)

sample_means = data / n



frequencies = []
for alpha in alphas:
    freq = np.mean(sample_means >= alpha)
    frequencies.append(freq)

markov_bound = mu / alphas


var_x_bar = (mu * (1 - mu)) / n
chebyshev_bound = var_x_bar / (alphas - mu)**2
hoeffding_bound = np.exp(-2 * n * (alphas - mu)**2)

plt.figure(figsize=(10, 6))


plt.plot(alphas, frequencies, marker='o', linestyle='-', color='b')
plt.plot(alphas, markov_bound, marker='s', linestyle='--', label="Markov's Bound")
plt.plot(alphas, chebyshev_bound, marker='x', linestyle='-.', label="Chebyshev's Bound")
plt.plot(alphas, hoeffding_bound, marker='^', linestyle=':', label="Hoeffding's Bound")

plt.title(f'Empirical Frequency of Sample Mean ≥ α (n={n}, mu={mu})')
plt.xlabel('α (alpha)')
plt.ylabel('Empirical Frequency')
plt.grid(True)
plt.xticks(alphas, rotation=45)
plt.legend()
plt.show()

print("Alpha vs. Empirical Frequency:")
for alpha, freq in zip(alphas, frequencies):
    print(f"α = {alpha:.2f} | Frequency = {freq}")


print("-"   * 30)


prob_alpha_1 = stats.binom.pmf(20, n, mu)
print(f"P(Sum(X_i) >= {20}) = {prob_alpha_1:.4e}")



print(f"\nFor α = 1.0:")
print(f"  Markov's bound:    {markov_bound[-1]:.4e}")
print(f"  Chebyshev's bound: {chebyshev_bound[-1]:.4e}")
print(f"  Hoeffding's bound: {hoeffding_bound[-1]:.4e}")
print("-" * 30)
prob_alpha_0_95 = stats.binom.pmf(19, n, mu) + prob_alpha_1
print(f"P(Sum(X_i) >= {19}) = {prob_alpha_0_95:.4e}")
print(f"\nFor α = 0.95:")
print(f"  Markov's bound:    {markov_bound[-2]:.4e}")
print(f"  Chebyshev's bound: {chebyshev_bound[-2]:.4e}")
print(f"  Hoeffding's bound: {hoeffding_bound[-2]:.4e}")