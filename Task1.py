import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ===== USTAWIENIA =====
np.random.seed(2024)
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.grid'] = True
plt.rcParams['font.size'] = 11

# ===== KOLORY =====
COLORS_EXP = dict(hist="#4CC9F0", line="#F72585")
COLORS_CAUCHY = dict(hist="#A8DADC", line="#E76F51")

# ===== KATALOG WYJŚCIOWY =====
out_dir = Path("out")
out_dir.mkdir(exist_ok=True)

def savefig(filename):
    plt.tight_layout()
    plt.savefig(out_dir / filename, dpi=160)
    plt.close()

# ===== GENERATORY =====
def generate_exponential(n, lam=0.5):
    """Generuje n zmiennych z rozkładu wykładniczego Exp(λ)"""
    u = np.random.uniform(0, 1, size=n)
    return -np.log(u) / lam

def generate_cauchy(n, x0=0.0, gamma=1.0):
    """Generuje n zmiennych z rozkładu Cauchy'ego"""
    u = np.random.uniform(0, 1, size=n)
    return x0 + gamma * np.tan(np.pi * (u - 0.5))

# ===== GĘSTOŚCI =====
def pdf_exponential(x, lam=0.5):
    return lam * np.exp(-lam * x) * (x >= 0)

def pdf_cauchy(x, x0=0.0, gamma=1.0):
    return (1 / np.pi) * (gamma / (gamma**2 + (x - x0)**2))

def pdf_normal(x, mu, sigma):
    return (1 / (np.sqrt(2*np.pi) * sigma)) * np.exp(-0.5 * ((x - mu)/sigma)**2)

# ===== FUNKCJA POMOCNICZA: histogram + gęstość =====
def plot_single_distribution(samples, pdf_func, pdf_kwargs, x_range, bins, 
                             title, filename, colors):
    plt.figure()
    plt.hist(samples, bins=bins, density=True, alpha=0.7, range=x_range,
             color=colors['hist'], edgecolor='white', label='Histogram')
    x = np.linspace(x_range[0], x_range[1], 1000)
    plt.plot(x, pdf_func(x, **pdf_kwargs), lw=2.5, 
             color=colors['line'], label='Gęstość teoretyczna')
    plt.title(title)
    plt.xlabel('Wartość')
    plt.ylabel('Gęstość')
    plt.legend()
    plt.grid(True, alpha=0.3)
    savefig(filename)

# ===== 1. BADANIE CTG DLA ROZKŁADU WYKŁADNICZEGO =====
def study_exponential_ctg():
    """Badanie wpływu liczby zmiennych n na CTG dla rozkładu Exp(λ=0.5)"""
    print("=== CTG DLA ROZKŁADU WYKŁADNICZEGO Exp(λ=0.5) ===")
    
    # Parametry
    lam = 0.5
    M = 5000  # liczba symulacji
    N_list = [5, 10, 30, 100]  # różne wartości n
    
    # A. Pojedyncze zmienne
    single_samples = generate_exponential(100000, lam)
    q_high = np.quantile(single_samples, 0.995)
    plot_single_distribution(
        single_samples, pdf_exponential, {'lam': lam}, 
        (0, q_high), 80,
        f'Rozkład wykładniczy Exp(λ={lam}) – pojedyncze zmienne',
        'exp_single.png', COLORS_EXP
    )
    
    # B. Średnie dla różnych n
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    teor_mean = 1 / lam
    teor_std_single = 1 / lam
    
    for idx, n in enumerate(N_list):
        # Generuj M średnich z n zmiennych
        means = np.array([
            generate_exponential(n, lam).mean() 
            for _ in range(M)
        ])
        
        # Parametry zgodnie z CTG
        sigma_mean = teor_std_single / np.sqrt(n)
        
        # Histogram
        axes[idx].hist(means, bins=50, density=True, alpha=0.7,
                      color=COLORS_EXP['hist'], edgecolor='white')
        
        # Krzywa normalna (CTG)
        x_min, x_max = means.min(), means.max()
        x = np.linspace(x_min, x_max, 500)
        axes[idx].plot(x, pdf_normal(x, teor_mean, sigma_mean), lw=2.5,
                      color=COLORS_EXP['line'], label=f'N({teor_mean:.2f}, {sigma_mean:.3f}²)')
        
        axes[idx].set_title(f'n = {n} zmiennych')
        axes[idx].set_xlabel('Średnia')
        axes[idx].set_ylabel('Gęstość')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    plt.suptitle(f'CTG dla Exp(λ={lam}): wpływ liczby zmiennych n na rozkład średnich', 
                 fontsize=14, y=1.02)
    plt.tight_layout()
    savefig('exp_means_various_n.png')
    
    # Podsumowanie liczbowo
    for n in N_list:
        means = np.array([generate_exponential(n, lam).mean() for _ in range(1000)])
        print(f"  n={n:3d}: średnia emp.={means.mean():.4f}, std emp.={means.std(ddof=1):.4f}, "
              f"std teor.={(1/lam)/np.sqrt(n):.4f}")
    
    print("  → Wniosek: im większe n, tym lepsze przybliżenie normalne (CTG działa).")
    return

# ===== 2. BADANIE CTG DLA ROZKŁADU CAUCHY'EGO =====
def study_cauchy_ctg():
    """Pokazanie, że CTG NIE działa dla rozkładu Cauchy'ego"""
    print("\n=== CTG DLA ROZKŁADU CAUCHY'EGO ===")
    
    # Parametry
    M = 5000  # liczba symulacji
    N_list = [5, 10, 30, 100]  # różne wartości n
    x0, gamma = 0.0, 1.0
    
    # A. Pojedyncze zmienne
    single_samples = generate_cauchy(100000, x0, gamma)
    # Przycinamy do zakresu wizualizacji
    clipped = single_samples[(single_samples >= -30) & (single_samples <= 30)]
    plot_single_distribution(
        clipped, pdf_cauchy, {'x0': x0, 'gamma': gamma}, 
        (-30, 30), 120,
        'Rozkład Cauchy\'ego – pojedyncze zmienne',
        'cauchy_single.png', COLORS_CAUCHY
    )
    
    # B. Średnie dla różnych n
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, n in enumerate(N_list):
        # Generuj M średnich z n zmiennych
        means = np.array([
            generate_cauchy(n, x0, gamma).mean() 
            for _ in range(M)
        ])
        
        # Przycinamy do zakresu
        means_clipped = means[(means >= -30) & (means <= 30)]
        
        # Histogram
        axes[idx].hist(means_clipped, bins=80, density=True, alpha=0.7,
                      color=COLORS_CAUCHY['hist'], edgecolor='white')
        
        # Krzywa Cauchy'ego (ten sam rozkład!)
        x = np.linspace(-30, 30, 1000)
        axes[idx].plot(x, pdf_cauchy(x, x0, gamma), lw=2.5,
                      color=COLORS_CAUCHY['line'], label='Cauchy(0,1)')
        
        axes[idx].set_title(f'n = {n} zmiennych')
        axes[idx].set_xlabel('Średnia')
        axes[idx].set_ylabel('Gęstość')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    plt.suptitle('Rozkład Cauchy\'ego: brak zbieżności do rozkładu normalnego (CTG nie działa)', 
                 fontsize=14, y=1.02)
    plt.tight_layout()
    savefig('cauchy_means_various_n.png')
    
    # Podsumowanie
    print("  Dla rozkładu Cauchy'ego:")
    print("  - Nie istnieje wartość oczekiwana")
    print("  - Nie istnieje wariancja")
    print("  - Średnia z n zmiennych ma nadal rozkład Cauchy'ego")
    print("  → Wniosek: CTG NIE DZIAŁA dla rozkładów bez skończonej wariancji.")
    
    # Pokazanie, że średnia się nie stabilizuje
    print("\n  Mediana i IQR średnich (niezależne od n):")
    for n in N_list:
        means = np.array([generate_cauchy(n, x0, gamma).mean() for _ in range(1000)])
        median = np.median(means)
        iqr = np.subtract(*np.percentile(means, [75, 25]))
        print(f"    n={n:3d}: mediana={median:7.3f}, IQR={iqr:7.3f}")
    
    return

# ===== GŁÓWNA FUNKCJA =====
def main():
    print("=" * 60)
    print("BADANIE CENTRALNEGO TWIERDZENIA GRANICZNEGO (CTG)")
    print("=" * 60)
    
    # 1. CTG dla rozkładu z wariancją (wykładniczy)
    study_exponential_ctg()
    
    # 2. CTG dla rozkładu bez wariancji (Cauchy)
    study_cauchy_ctg()
    
    # Podsumowanie
    print("\n" + "=" * 60)
    print("ODPOWIEDZI NA PYTANIA Z ZADANIA:")
    print("=" * 60)
    print("1. Wpływ liczby zmiennych n na CTG:")
    print("   - Dla rozkładów ze skończoną wariancją (np. Exp):")
    print("     im większe n, tym rozkład średnich jest bliższy")
    print("     rozkładowi normalnemu N(μ, σ²/n).")
    print("   - Przybliżenie staje się dobre już dla n ≈ 30-100.")
    
    print("\n2. Rozbieżność CTG dla rozkładu bez wartości oczekiwanej i wariancji:")
    print("   - Dla rozkładu Cauchy'ego (brak wariancji):")
    print("     CTG NIE DZIAŁA - średnia z n zmiennych")
    print("     ma nadal rozkład Cauchy'ego, a nie normalny.")
    print("   - Niezależnie od n, nie ma zbieżności do rozkładu normalnego.")
    
    print(f"\nWykresy zapisano w: {out_dir.resolve()}")
    print("=" * 60)

if __name__ == "__main__":
    main()