"""Closed-form quantities of the two-tier router and a Monte Carlo check.

Notation: pi = share of easy questions (small tier correct); s = P(route small | easy); f = P(route small | hard);
rho = E_small / E_large; kappa = E_router / E_large; aLe, aLh = accuracy of the large tier on easy and hard questions.
"""
import random

def routed_share(pi, s, f): return pi * s + (1 - pi) * f
def saving(pi, s, f, rho, kappa=0.0):
    """Expected saving relative to always using the large tier."""
    return routed_share(pi, s, f) * (1 - rho) - kappa
def break_even_share(rho, kappa): return kappa / (1 - rho)
def accuracy_loss(pi, s, f, aLe, aLh):
    """Exact accuracy loss when the decision and the correctness of the large tier are independent within each class.
    Without independence the loss is at most (1 - pi) * min(f, aLh)."""
    return (1 - pi) * f * aLh - pi * s * (1 - aLe)
def cascade_saving(pi, rho, check=0.0): return pi - rho - check
def max_false_easy_rate(delta, pi):
    """Largest f that is sufficient for a loss of at most delta (no independence needed)."""
    return min(1.0, delta / (1 - pi)) if pi < 1 else 1.0

def monte_carlo(pi, s, f, rho, kappa, aLe, aLh, n=400_000, seed=0):
    rnd = random.Random(seed); e = 0.0; acc_r = acc_l = 0
    for _ in range(n):
        easy = rnd.random() < pi; small = rnd.random() < (s if easy else f)
        large_ok = rnd.random() < (aLe if easy else aLh)
        e += kappa + (rho if small else 1.0); acc_r += easy if small else large_ok; acc_l += large_ok
    return 1 - e / n, (acc_l - acc_r) / n

def dependent_case():
    """Difficulty-aware routing breaks independence: pi = .5, a_h = .5, and exactly the hard prompts that the large
    tier answers go to the small tier (f = .5). The loss is .25: above (1-pi) f a_h = .125, equal to (1-pi) min(f, a_h)."""
    pi, f, ah = .5, .5, .5; loss = (1 - pi) * .5
    assert loss > (1 - pi) * f * ah and loss <= (1 - pi) * min(f, ah)

if __name__ == "__main__":
    dependent_case(); worst = 0
    for case in [(0.44, .8, .1, 341.7/4836.3, .001, .98, .85), (0.87, .7, .3, 1146.7/4836.3, .002, 1.0, .3), (0.71, .9, .25, 754.7/4091.0, 0, .95, .55)]:
        sv, ls = monte_carlo(*case); pi, s, f, rho, kappa, aLe, aLh = case
        d1 = abs(sv - saving(pi, s, f, rho, kappa)); d2 = abs(ls - accuracy_loss(pi, s, f, aLe, aLh)); worst = max(worst, d1, d2)
        print(f"saving MC {sv:.4f} formula {saving(pi,s,f,rho,kappa):.4f} | loss MC {ls:.4f} formula {accuracy_loss(pi,s,f,aLe,aLh):.4f}")
    assert worst < 5e-3, worst
    # router with perfect classification beats the perfect-check cascade iff kappa < rho (1 - pi)
    for pi, rho, kappa in [(.44, .07, .01), (.44, .07, .05), (.87, .24, .02)]:
        assert (saving(pi, 1, 0, rho, kappa) > cascade_saving(pi, rho)) == (kappa < rho * (1 - pi))
    print("theory checks ok, max abs deviation", round(worst, 4))

# ---- K tiers ----
def saving_k(R, q, E, kappa=0.0):
    """R[m][k] = P(route to tier k | class m), q[m] = share of class m (m = smallest adequate tier, m = K means none),
    E[k] = energy per request of tier k (ascending). Saving relative to always using the largest tier."""
    K = len(E); r = [sum(q[m] * R[m][k] for m in range(len(q))) for k in range(K)]
    return sum(r[k] * (1 - E[k] / E[-1]) for k in range(K)) - kappa
def under_routing_k(R, q):
    """P(some tier is adequate and the routed tier is below it): the upper bound on the accuracy loss under
    nesting. Prompts that no tier answers (class m = K) cannot cause a loss and are excluded."""
    K = len(R[0]); return sum(q[m] * sum(R[m][:m]) for m in range(K))
def fleet_saving_joules(n_requests, sigma, e_largest_j, pue=1.0):
    """Absolute facility energy saved for n requests."""
    return n_requests * pue * e_largest_j * sigma

def _mc_k(R, q, E, kappa, n=300_000, seed=1):
    rnd = random.Random(seed); K = len(E); e = 0.0; under = 0
    for _ in range(n):
        m = rnd.choices(range(len(q)), q)[0]; k = rnd.choices(range(K), R[m])[0]
        e += kappa * E[-1] + E[k]; under += (m < K) and (k < m)
    return 1 - e / (n * E[-1]), under / n

if __name__ == "__main__":
    E4 = [341.7, 600.3, 1146.7, 4836.3]                       # measured CPU+GPU J/request, GSM8K, RTX 5060 Ti
    q = [0.44, 0.27, 0.16, 0.04, 0.09]                        # smallest adequate tier 0..3, or none (illustrative nesting)
    R = [[.7, .2, .08, .02], [.15, .6, .2, .05], [.05, .15, .6, .2], [.02, .05, .13, .8], [.1, .1, .2, .6]]
    sv, un = _mc_k(R, q, E4, 0.001); d = max(abs(sv - saving_k(R, q, E4, 0.001)), abs(un - under_routing_k(R, q)))
    print(f"K=4 saving MC {sv:.4f} formula {saving_k(R,q,E4,0.001):.4f} | under-routing MC {un:.4f} formula {under_routing_k(R,q):.4f}")
    assert d < 5e-3
    ideal = [[1 if k == min(m, 3) else 0 for k in range(4)] for m in range(5)]
    assert under_routing_k(ideal, q) == 0
    print("K=4 ideal-router saving", round(saving_k(ideal, q, E4), 4), "| fleet example J:", fleet_saving_joules(1e6, saving_k(R, q, E4, 0.001), E4[-1], 1.5))
