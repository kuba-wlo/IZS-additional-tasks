import numpy as np
import matplotlib.pyplot as plt
import os

# ================== USTAWIENIA ==================
np.random.seed(123456)
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (9, 5)
plt.rcParams['font.size'] = 11

OUT_DIR = "out2"
os.makedirs(OUT_DIR, exist_ok=True)

# ================== 1. RANDOM WALK (z zadania 1) ==================
def random_walk(M=5000, N=100, p=0.5):
    """Random walk - histogram pozycji końcowych z przybliżeniem normalnym"""
    steps = np.where(np.random.rand(M, N) < p, 1, -1)
    S = steps.sum(axis=1)
    
    # Parametry teoretyczne
    mu = N * (2*p - 1)                    # E[S_N]
    sigma = np.sqrt(4 * N * p * (1-p))    # sqrt(Var(S_N))
    
    # Wykres
    plt.figure()
    bins = np.arange(S.min()-0.5, S.max()+1.5, 1)
    plt.hist(S, bins=bins, density=True, alpha=0.7,
             edgecolor='white', label=f'Histogram (M={M})',
             color='#457B9D')
    
    # Krzywa normalna
    x = np.linspace(S.min(), S.max(), 1000)
    y = (1/(np.sqrt(2*np.pi)*sigma))*np.exp(-0.5*((x-mu)/sigma)**2)
    plt.plot(x, y, lw=2.5, label=f'N({mu:.1f}, {sigma:.1f}²)', color='#FB8500')
    
    plt.xlabel('Pozycja końcowa S_N')
    plt.ylabel('Gęstość')
    plt.title(f'Rozkład pozycji końcowych: p={p}, N={N}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f'random_walk_p{p}_N{N}.png'), dpi=160)
    plt.close()

# ================== 2. ŚREDNIA Z PRZEDZIAŁEM UFNOŚCI ==================
def mean_ci_vs_steps(p, Ns, M=5000):
    """Średnia pozycja i 95% przedział ufności"""
    means, stds = [], []
    
    for N in Ns:
        steps = np.where(np.random.rand(M, N) < p, 1, -1)
        S = steps.sum(axis=1)
        means.append(S.mean())
        stds.append(S.std(ddof=1))
    
    means = np.array(means)
    stds = np.array(stds)
    
    plt.figure()
    # 95% przedział ufności dla pojedynczej pozycji
    plt.fill_between(Ns, means - 1.96*stds, means + 1.96*stds, alpha=0.3, 
                     label='95% przedział ufności', color='skyblue')
    plt.plot(Ns, means, 'o-', linewidth=2, markersize=6, 
             label='Średnia empiryczna', color='darkblue')
    
    # Teoretyczna średnia
    Ns_arr = np.array(Ns)
    plt.plot(Ns_arr, Ns_arr*(2*p-1), '--', lw=2, 
             label=f'Teoria: N×({2*p-1:.1f})', color='red')
    
    plt.xlabel('Liczba kroków N')
    plt.ylabel('Pozycja')
    plt.title(f'Średnia pozycja vs N (p={p})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f'mean_ci_p{p}.png'), dpi=160)
    plt.close()

# ================== 3. TRAJEKTORIE ==================
def plot_trajectories(p=0.8, N=400, M_show=10):
    """Przykładowe trajektorie"""
    jumps = np.where(np.random.rand(M_show, N) < p, 1, -1)
    paths = np.cumsum(jumps, axis=1)
    paths = np.column_stack([np.zeros(M_show), paths])  # start od 0
    
    t = np.arange(N+1)
    
    plt.figure(figsize=(9, 6))
    for i in range(M_show):
        plt.plot(t, paths[i], alpha=0.7, linewidth=1)
    
    # Średnia teoretyczna
    plt.plot(t, t*(2*p-1), 'k--', lw=2.5, label=f'E[S_t] = t×({2*p-1:.1f})')
    
    plt.xlabel('Krok t')
    plt.ylabel('Pozycja S_t')
    plt.title(f'Przykładowe trajektorie (p={p}, N={N})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f'trajectories_p{p}.png'), dpi=160)
    plt.close()

# ================== URUCHOMIENIE ==================
if __name__ == "__main__":
    print("=== ASYMETRYCZNA WĘDRÓWKA LOSOWA ===")
    
    # 1. Random walk - histogramy (spełnia punkt: "rozkład pozycji końcowej")
    print("1. Generowanie random walk (histogramy)...")
    random_walk(M=5000, N=100, p=0.5)      # symetryczny
    random_walk(M=5000, N=100, p=0.75)     # asymetryczny w prawo
    random_walk(M=5000, N=200, p=0.75)     # większe N
    
    # 2. Średnia z przedziałem ufności
    print("2. Średnia pozycja z przedziałem ufności...")
    Ns = [25, 75, 150, 300, 600]
    mean_ci_vs_steps(p=0.2, Ns=Ns)  # asymetria w lewo
    mean_ci_vs_steps(p=0.5, Ns=Ns)  # symetryczny
    mean_ci_vs_steps(p=0.8, Ns=Ns)  # asymetria w prawo
    
    # 3. Trajektorie
    print("3. Przykładowe trajektorie...")
    plot_trajectories(p=0.2, N=400)
    plot_trajectories(p=0.5, N=400)
    plot_trajectories(p=0.8, N=400)
    
    print(f"\nGotowe! Wykresy zapisane w: '{OUT_DIR}/'")
    print("- random_walk_p*_N*.png - histogramy pozycji końcowych")
    print("- mean_ci_p*.png - średnia z przedziałem ufności")
    print("- trajectories_p*.png - przykładowe trajektorie")