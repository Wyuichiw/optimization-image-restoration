import os
import math
import numpy as np
import matplotlib.pyplot as plt

from src.variant import (
    STUDENT_ID, SEED, NOISE_SIGMA, X0, DELTA0, EPS, SIMPLEX_EDGE, SIZE, LAMBDA0
)
from src.image import clean_image, add_noise, save_png
from src.metrics import mse, psnr
from src.oracle import Oracle
from src.filters import gaussian_blur, bilateral_filter
from src.lab1_svenn import svenn
from src.lab2_search import dichotomy, golden_section
from src.lab3_nelder_mead import nelder_mead
from src.lab3_powell import powell
from src.operators import grad_xy, divergence, energy, energy_grad
from src.lab4_gradient import gradient_descent
from src.lab5_constrained import (
    project, violation, projected_gradient, penalty_method
)


def _dct_matrix(n):
    k = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    mat = np.cos(np.pi * k * (2 * j + 1) / (2.0 * n))
    mat[0, :] *= np.sqrt(1.0 / n)
    mat[1:, :] *= np.sqrt(2.0 / n)
    return mat


_DCT_CACHE = {}


def tikhonov_exact(obs, lam):
    """Точний розв'язок безумовної задачі Тихонова через 2D DCT."""
    h, w = obs.shape
    if (h, w) not in _DCT_CACHE:
        ch = _dct_matrix(h)
        cw = _dct_matrix(w)
        i = np.arange(h)[:, None]
        j = np.arange(w)[None, :]
        mu = (2.0 - 2.0 * np.cos(np.pi * i / h)) + (2.0 - 2.0 * np.cos(np.pi * j / w))
        _DCT_CACHE[(h, w)] = (ch, cw, mu)
    ch, cw, mu = _DCT_CACHE[(h, w)]
    spectrum = ch @ obs @ cw.T
    return ch.T @ (spectrum / (1.0 + lam * mu)) @ cw



# ЛАБОРАТОРНА РОБОТА №1: ЛОКАЛІЗАЦІЯ МІНІМУМУ (МЕТОД СВЕННА)

def run_lab1(clean, noisy):
    print(f"\n=== ЛАБОРАТОРНА РОБОТА №1: МЕТОД СВЕННА (Варіант №{STUDENT_ID}) ===")
    LO, HI = 0.05, 8.0

    def f_1d(sigma):
        clamped = min(max(sigma, LO), HI)
        return mse(gaussian_blur(noisy, clamped), clean) + 1000.0 * (sigma - clamped) ** 2

    oracle = Oracle(f_1d)
    res = svenn(oracle, X0, DELTA0, LO, HI)

    print(f"{'k':>2} {'x_k':>9} {'f(x_k)':>12} {'Delta_k':>9} {'p':>2}  Коментар")
    print("-" * 74)
    for r in res["rows"]:
        print(f"{r['k']:>2d} {r['x']:>9.4f} {r['f']:>12.8f} {r['delta']:>9.4f} {r['p']:>2d}  {r['comment']}")

    print(f"\nВідрізок [a0, b0] = [{res['a']:.4f}; {res['b']:.4f}]")
    print(f"Довжина = {res['b'] - res['a']:.4f}, прапорець p = {res['p']}, N_f = {res['n_f']}")

    # Графік (через peek, щоб не псувати лічильник)
    grid = np.linspace(LO, HI, 200)
    vals = [oracle.peek(float(s)) for s in grid]
    plt.figure(figsize=(9, 5))
    plt.plot(grid, vals, label="f(σ)")
    plt.scatter([r["x"] for r in res["rows"]], [r["f"] for r in res["rows"]],
                color="red", zorder=5, label="пробні точки Свенна")
    plt.axvspan(res["a"], res["b"], alpha=0.2, color="green",
                label=f"знайдений відрізок [{res['a']:.4f}, {res['b']:.4f}]")
    plt.xscale("log")
    plt.xlabel("σ — сила розмиття")
    plt.ylabel("f(σ) = MSE")
    plt.title(f"Лабораторна 1: локалізація мінімуму методом Свенна (Варіант №{STUDENT_ID})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("outputs/lab1_svenn.png", dpi=150, bbox_inches="tight")
    plt.close()

    # крок 1.10
    print("\n[Крок 1.10] Обов'язкові експерименти:")
    for title, x_st, d_st in (
        ("Замалий крок (Δ0/10)", X0, DELTA0 / 10.0),
        ("Завеликий крок (10·Δ0)", X0, DELTA0 * 10.0),
        ("Старт праворуч (x0=3.0)", 3.0, DELTA0),
    ):
        oracle.reset()
        r_exp = svenn(oracle, x_st, d_st, LO, HI)
        print(f"  {title:<24}: [{r_exp['a']:.4f}; {r_exp['b']:.4f}], p = {r_exp['p']}, N_f = {r_exp['n_f']}")

    return oracle, res



# ЛАБОРАТОРНА РОБОТА №2: ДИХОТОМІЯ ТА ЗОЛОТИЙ ПЕРЕРІЗ

def run_lab2(clean, noisy, oracle, a0, b0):
    print(f"\n=== ЛАБОРАТОРНА РОБОТА №2: ОДНОВИМІРНИЙ ПОШУК (Варіант №{STUDENT_ID}) ===")
    L0 = b0 - a0

    oracle.reset()
    res_d = dichotomy(oracle, a0, b0, EPS)
    oracle.reset()
    res_g = golden_section(oracle, a0, b0, EPS)

    print(f"{'Метод':<18} {'σ*':>10} {'f(σ*)':>12} {'L_кінц':>11} {'Ітер.':>6} {'N_f':>5} {'Стиснення/викл.':>16}")
    print("-" * 84)
    for name, r in (("Дихотомія", res_d), ("Золотий переріз", res_g)):
        L_end = r["b"] - r["a"]
        rate = (L_end / L0) ** (1.0 / r["n_f"])
        print(f"{name:<18} {r['x']:>10.6f} {r['f']:>12.8f} {L_end:>11.3e} {r['iterations']:>6d} {r['n_f']:>5d} {rate:>16.4f}")

    restored = gaussian_blur(noisy, res_g["x"])
    psnr_val = psnr(restored, clean)
    save_png(restored, "outputs/lab2_restored.png")
    print(f"\nПісля лаб. 2: MSE = {mse(restored, clean):.8f}, PSNR = {psnr_val:.4f} дБ")

    # Графік скорочення інтервалу невизначеності
    k_d = [r["k"] for r in res_d["rows"]]
    L_d = [r["L"] for r in res_d["rows"]]
    k_g = [r["k"] for r in res_g["rows"]]
    L_g = [r["L"] for r in res_g["rows"]]

    plt.figure(figsize=(9, 5))
    plt.semilogy(k_d, L_d, "-", lw=2, label=f"Дихотомія (N_f = {res_d['n_f']})")
    plt.semilogy(k_g, L_g, "--", lw=2, color="tab:red", label=f"Золотий переріз (N_f = {res_g['n_f']})")
    plt.xlabel("Ітерація k")
    plt.ylabel("Довжина інтервалу L_k")
    plt.title(f"Лабораторна 2: скорочення інтервалу невизначеності (Варіант №{STUDENT_ID})")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.savefig("outputs/lab2_convergence.png", dpi=150, bbox_inches="tight")
    plt.close()

    # крок 2.8
    print("\n[Крок 2.8] Обов'язкові експерименти:")
    oracle.reset()
    rd_fine = dichotomy(oracle, a0, b0, EPS / 10.0)
    oracle.reset()
    rg_fine = golden_section(oracle, a0, b0, EPS / 10.0)
    print(f"  Дослід 1 (точність ε/10 = {EPS / 10.0:.0e}): дихотомія = {rd_fine['iterations']} ітер. (N_f={rd_fine['n_f']}), "
          f"золотий = {rg_fine['iterations']} ітер. (N_f={rg_fine['n_f']})")

    oracle.reset()
    rd_bad = dichotomy(oracle, a0, b0, eps=EPS, delta=EPS, max_iter=50, check_delta=False)
    L_bad = rd_bad["b"] - rd_bad["a"]
    print(f"  Дослід 2 (δ = ε = {EPS:.0e}, ліміт 50 ітер.): ітер. = {rd_bad['iterations']}, "
          f"N_f = {rd_bad['n_f']}, L_кінц = {L_bad:.6e} (застрягає біля ε)")

    manual_info = ", ".join(
        f"σ={s} -> {psnr(gaussian_blur(noisy, s), clean):.2f} дБ"
        for s in (0.3, 0.5, 0.8, 1.5)
    )
    print(f"  Дослід 3 (ручний підбір PSNR): {manual_info}")

    return res_d, res_g, psnr_val



# ЛАБОРАТОРНА РОБОТА №3: НЕЛДЕР—МІД ТА ПАУЕЛЛ 

def run_lab3(clean, noisy, sigma_star):
    print(f"\n=== ЛАБОРАТОРНА РОБОТА №3: БІЛАТЕРАЛЬНИЙ ФІЛЬТР (Варіант №{STUDENT_ID}) ===")
    LO = np.array([0.3, 0.01])
    HI = np.array([5.0, 1.0])

    def f_2d(theta):
        pt = np.asarray(theta, dtype=float)
        cl = np.clip(pt, LO, HI)
        gap = pt - cl
        return mse(bilateral_filter(noisy, cl[0], cl[1]), clean) + 1000.0 * float(gap @ gap)

    theta0 = np.array([
        min(max(2.0 * sigma_star, 0.5), 4.0),
        min(max(0.15 + 0.1 * NOISE_SIGMA, 0.02), 0.9),
    ])

    oracle2 = Oracle(f_2d)
    res_nm = nelder_mead(oracle2, theta0, SIMPLEX_EDGE)
    oracle2.reset()
    res_pw = powell(oracle2, theta0)

    best_th = res_nm["x"] if res_nm["f"] <= res_pw["f"] else res_pw["x"]
    restored = bilateral_filter(noisy, best_th[0], best_th[1])
    psnr_val = psnr(restored, clean)
    save_png(restored, "outputs/lab3_restored.png")

    print(f"Початкова точка θ0 = ({theta0[0]:.4f}; {theta0[1]:.4f}), f(θ0) = {oracle2.peek(theta0):.8f}")
    print(f"Нелдер—Мід: θ* = ({res_nm['x'][0]:.4f}; {res_nm['x'][1]:.4f}), f* = {res_nm['f']:.8f}, "
          f"ітерацій = {res_nm['iterations']}, N_f = {res_nm['n_f']}")
    print(f"Пауелл:     θ* = ({res_pw['x'][0]:.4f}; {res_pw['x'][1]:.4f}), f* = {res_pw['f']:.8f}, "
          f"циклів = {res_pw['cycles']}, N_f = {res_pw['n_f']}")
    print(f"PSNR після лаб. 3 = {psnr_val:.4f} дБ")

    # Графік 1
    ss = np.linspace(0.3, 5.0, 35)
    sr = np.linspace(0.05, 1.0, 35)
    grid = np.array([[oracle2.peek([float(a), float(b)]) for a in ss] for b in sr])

    nm_path = np.array([theta0] + [r["x"] for r in res_nm["rows"]])
    pw_path = np.array([theta0] + [r["x"] for r in res_pw["rows"]])

    plt.figure(figsize=(9, 6))
    levels = np.quantile(grid, np.linspace(0.0, 0.7, 25))
    cf = plt.contourf(ss, sr, grid, levels=levels, cmap="viridis", alpha=0.85)
    plt.colorbar(cf, label="f(σ_s, σ_r) = MSE")
    plt.plot(nm_path[:, 0], nm_path[:, 1], "o-", ms=3, lw=1.2, label="Нелдер—Мід")
    plt.plot(pw_path[:, 0], pw_path[:, 1], "s-", ms=5, lw=1.8, label="Пауелл")
    plt.scatter([best_th[0]], [best_th[1]], marker="*", s=220, zorder=6, label="оптимум")
    plt.xlabel("σ_s — просторовий масштаб")
    plt.ylabel("σ_r — фотометричний поріг")
    plt.title(f"Лабораторна 3: лінії рівня і траєкторії методів (Варіант №{STUDENT_ID})")
    plt.legend()
    plt.savefig("outputs/lab3_contours.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Графік 2
    nm_f = [r["f"] for r in res_nm["rows"]]
    pw_f = [r["f"] for r in res_pw["rows"]]

    plt.figure(figsize=(9, 5))
    plt.semilogy(range(len(nm_f)), nm_f, "-", lw=2, label="Нелдер—Мід")
    plt.semilogy(range(len(pw_f)), pw_f, "--", lw=2, color="tab:red", label="Пауелл")
    plt.xlabel("Ітерація k")
    plt.ylabel("f(θ_k)")
    plt.title(f"Лабораторна 3: спадання цільової функції (Варіант №{STUDENT_ID})")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.savefig("outputs/lab3_convergence.png", dpi=150, bbox_inches="tight")
    plt.close()

    # крок 3.9
    print("\n[Крок 3.9] Обов'язкові експерименти:")

    # Дослід 1
    for label, edge in (("Ребро s/3", SIMPLEX_EDGE / 3.0), ("Ребро 3·s", SIMPLEX_EDGE * 3.0)):
        oracle2.reset()
        r_e = nelder_mead(oracle2, theta0, edge)
        print(f"  Дослід 1 — Нелдер—Мід ({label}): θ* = ({r_e['x'][0]:.4f}; {r_e['x'][1]:.4f}), N_f = {r_e['n_f']}")

    # Дослід 2
    def _trace_line(x_pt, direction):
        line = Oracle(lambda a: oracle2.value(np.clip(x_pt + a * direction, LO, HI)))
        br = svenn(line, 0.0, 0.1, -1000.0, 1000.0)
        nf_sv = line.n_f
        gs = golden_section(line, br["a"], br["b"], 1e-4)
        nf_gs = line.n_f - nf_sv
        x_next = np.clip(x_pt + gs["x"] * direction, LO, HI)
        oracle2.value(x_next)
        return x_next, nf_sv, nf_gs, 1

    oracle2.reset()
    x_p = theta0.copy()
    oracle2.value(x_p)  # початкова точка
    x_p1, sv1, gs1, ck1 = _trace_line(x_p, np.array([1.0, 0.0]))
    x_p2, sv2, gs2, ck2 = _trace_line(x_p1, np.array([0.0, 1.0]))
    nf_after_2 = oracle2.n_f
    shift1 = x_p2 - x_p
    _, sv3, gs3, ck3 = _trace_line(x_p2, shift1 / float(np.linalg.norm(shift1)))
    print("  Дослід 2 — розклад 1-го циклу Пауелла:")
    print("    Початкова точка: 1 звернення")
    print(f"    Пошук 1 уздовж d1=(1,0): Свенн={sv1}, Золотий={gs1}, перевірка={ck1} -> {sv1 + gs1 + ck1}")
    print(f"    Пошук 2 уздовж d2=(0,1): Свенн={sv2}, Золотий={gs2}, перевірка={ck2} -> {sv2 + gs2 + ck2} (разом у таблиці циклу 1: {nf_after_2})")
    print(f"    Пошук 3 уздовж d_нов:    Свенн={sv3}, Золотий={gs3}, перевірка={ck3} -> {sv3 + gs3 + ck3} (повний цикл: {oracle2.n_f})")

    # Дослід 3
    oracle2.reset()
    r_pw_strict = powell(oracle2, theta0, tol=1e-7, check_f_tol=False)
    print(f"  Дослід 3 — Пауелл (tol=1e-7, без критерію за f): циклів = {r_pw_strict['cycles']}, "
          f"N_f = {r_pw_strict['n_f']}, θ* = ({r_pw_strict['x'][0]:.4f}; {r_pw_strict['x'][1]:.4f}), "
          f"f* = {r_pw_strict['f']:.8f}")

    # Дослід 4
    sr_fixed = float(best_th[1])
    oracle_1d_s = Oracle(lambda s: f_2d([s, sr_fixed]))
    r_1d_s = golden_section(oracle_1d_s, 0.3, 5.0, eps=1e-4)
    psnr_1d_s = psnr(bilateral_filter(noisy, r_1d_s["x"], sr_fixed), clean)
    print(f"  Дослід 4 — фіксоване σ_r* = {sr_fixed:.4f}, пошук σ_s: "
          f"σ_s* = {r_1d_s['x']:.4f}, N_f = {r_1d_s['n_f']}, "
          f"PSNR = {psnr_1d_s:.4f} дБ (різниця з 2D: {psnr_1d_s - psnr_val:+.4f} дБ)")

    return res_nm, res_pw, psnr_val



# ЛАБОРАТОРНА РОБОТА №4: ГРАДІЄНТНІ МЕТОДИ (ТИХОНОВ)

def run_lab4(clean, noisy):
    print(f"\n=== ЛАБОРАТОРНА РОБОТА №4: ГРАДІЄНТНІ МЕТОДИ (Варіант №{STUDENT_ID}) ===")

    # Крок 4.4
    rng_chk = np.random.default_rng(0)
    u = rng_chk.normal(size=(9, 7))
    px = rng_chk.normal(size=(9, 7))
    py = rng_chk.normal(size=(9, 7))
    gx, gy = grad_xy(u)
    adj_err = abs(float(np.sum(gx * px + gy * py)) + float(np.sum(u * divergence(px, py))))

    I_t = rng_chk.random((16, 16))
    V_t = rng_chk.normal(size=(16, 16))
    n_t = noisy[:16, :16]
    t_eps = 1e-6
    num_d = (energy(I_t + t_eps * V_t, n_t, 0.3) - energy(I_t - t_eps * V_t, n_t, 0.3)) / (2.0 * t_eps)
    ana_d = float(np.sum(energy_grad(I_t, n_t, 0.3) * V_t))
    fd_err = abs(num_d - ana_d) / abs(ana_d)
    print(f"[Крок 4.4] Перевірка спряженості: {adj_err:.2e} | Різницева перевірка градієнта: {fd_err:.2e}")

    # Крок 4.6: підбір λ*
    LO_L, HI_L = 1e-4, 50.0
    oracle_lam = Oracle(
        lambda l: mse(tikhonov_exact(noisy, min(max(l, LO_L), HI_L)), clean)
        + 1000.0 * (l - min(max(l, LO_L), HI_L)) ** 2
    )
    br_lam = svenn(oracle_lam, LAMBDA0, 0.2, lo=LO_L, hi=HI_L)
    oracle_lam.reset()
    res_lam = golden_section(oracle_lam, br_lam["a"], br_lam["b"], eps=1e-3)
    lam_star = res_lam["x"]
    L_val = 1.0 + 8.0 * lam_star
    kappa = L_val  # μ = 1

    beta_hb = ((math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)) ** 2
    beta_nag = (math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)

    I_exact = tikhonov_exact(noisy, lam_star)
    E_star = energy(I_exact, noisy, lam_star)
    grad_exact = float(np.linalg.norm(energy_grad(I_exact, noisy, lam_star)))

    print(f"λ* = {lam_star:.6f}, L = κ = {L_val:.6f}, h = 1/L = {1.0 / L_val:.6f}")
    print(f"β_opt (кулька) = {beta_hb:.4f}, β_NAG = {beta_nag:.4f}, E* = {E_star:.6f}, ‖∇E(I*)‖ = {grad_exact:.2e}")

    # Крок 4.8
    methods = [
        ("Спуск, h=1/L",               gradient_descent(noisy, lam_star, L_val, kind="gd", x_ref=I_exact)),
        ("Спуск, Армійо",              gradient_descent(noisy, lam_star, L_val, kind="armijo", x_ref=I_exact)),
        (f"Важка кулька, β={beta_hb:.4f}", gradient_descent(noisy, lam_star, L_val, kind="hb", beta=beta_hb, x_ref=I_exact)),
        ("Важка кулька, β=0.9",        gradient_descent(noisy, lam_star, L_val, kind="hb", beta=0.9, x_ref=I_exact)),
        ("Нестеров, опуклий",          gradient_descent(noisy, lam_star, L_val, kind="nag", beta=None, x_ref=I_exact)),
        ("Нестеров, сильно опуклий",   gradient_descent(noisy, lam_star, L_val, kind="nag", beta=beta_nag, x_ref=I_exact)),
    ]

    print(f"\n{'Метод':<28} {'Ітер.':>6} {'N_f':>5} {'N_∇f':>6} {'Разом':>7} {'E(I_N)':>14} {'‖∇E‖':>10} {'Збігся':>7}")
    print("-" * 91)
    for name, r in methods:
        tot = r["n_f"] + r["n_grad"]
        ok = "так" if r["converged"] else "ні"
        print(f"{name:<28} {r['iterations']:>6d} {r['n_f']:>5d} {r['n_grad']:>6d} {tot:>7d} "
              f"{r['E']:>14.8f} {r['grad']:>10.2e} {ok:>7}")

    res_nag_sc = methods[-1][1]
    psnr_val = psnr(np.clip(res_nag_sc["I"], 0.0, 1.0), clean)
    save_png(res_nag_sc["I"], "outputs/lab4_restored.png")
    print(f"\nPSNR після лаб. 4 (Тихонов) = {psnr_val:.4f} дБ")

    # Графік 1: збіжність за значенням функції
    plt.figure(figsize=(9, 5))
    for name, r in methods:
        ys = [max(row["E"] - E_star, 1e-16) for row in r["rows"]]
        plt.semilogy(range(len(ys)), ys, label=name)
    plt.xlabel("номер ітерації k")
    plt.ylabel("E(I_k) − E*")
    plt.title(f"Лабораторна 4: збіжність за значенням функції (Варіант №{STUDENT_ID})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("outputs/lab4_convergence_f.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Графік 2:
    plt.figure(figsize=(9, 5))
    for name, r in methods:
        ys = [max(row["dist"], 1e-16) for row in r["rows"]]
        plt.semilogy(range(len(ys)), ys, label=name)
    plt.xlabel("номер ітерації k")
    plt.ylabel("‖I_k − I*‖")
    plt.title(f"Лабораторна 4: збіжність за відстанню до розв'язку (Варіант №{STUDENT_ID})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("outputs/lab4_convergence_dist.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Крок 4.12
    print("\n[Крок 4.12] Обов'язкові експерименти:")
    lam_big = 6.0
    L_big = 1.0 + 8.0 * lam_big  # κ = 49
    b_hb_big = ((math.sqrt(L_big) - 1.0) / (math.sqrt(L_big) + 1.0)) ** 2
    b_nag_big = (math.sqrt(L_big) - 1.0) / (math.sqrt(L_big) + 1.0)
    r_gd_big = gradient_descent(noisy, lam_big, L_big, kind="gd", max_iter=3000)
    r_hb_big = gradient_descent(noisy, lam_big, L_big, kind="hb", beta=b_hb_big, max_iter=3000)
    r_nag_big = gradient_descent(noisy, lam_big, L_big, kind="nag", beta=b_nag_big, max_iter=3000)
    print(f"  Дослід 1 (λ=6, κ=49): Спуск={r_gd_big['iterations']} ітер., "
          f"Кулька={r_hb_big['iterations']} ітер., Нестеров с.о.={r_nag_big['iterations']} ітер.")

    r_div = gradient_descent(noisy, lam_star, L_val, kind="gd", step=2.1 / L_val, max_iter=50)
    div_pts = ", ".join(f"k={k}: E={r_div['rows'][k]['E']:.2f}" for k in (0, 10, 20, 30, 40) if k < len(r_div["rows"]))
    print(f"  Дослід 2 (h=2.1/L, розбіжність): {div_pts}")

    lam_psnr = ", ".join(
        f"λ={lv}: {psnr(np.clip(tikhonov_exact(noisy, lv), 0.0, 1.0), clean):.2f} дБ"
        for lv in (0.05, 0.24, 1.0, 5.0)
    )
    print(f"  Дослід 3 (вплив λ на PSNR): {lam_psnr}")

    return lam_star, L_val, res_nag_sc, psnr_val



# ЛАБОРАТОРНА РОБОТА №5: УМОВНА ОПТИМІЗАЦІЯ

def run_lab5(clean, raw, lam_star, L_val):
    print(f"\n=== ЛАБОРАТОРНА РОБОТА №5: УМОВНА ОПТИМІЗАЦІЯ (Варіант №{STUDENT_ID}) ===")
    print(f"Використовуємо λ* = {lam_star:.6f}, L = 1 + 8λ* = {L_val:.6f}, h = 1/L = {1.0 / L_val:.6f}")

    # Крок 5.1
    v_raw = violation(raw)
    unconstrained = tikhonov_exact(raw, lam_star)
    v_unc = violation(unconstrained)
    E_unc = energy(unconstrained, raw, lam_star)

    print("\n[Крок 5.1] Аналіз виходу за межі допустимої області Ω = [0, 1]^N:")
    print(f"  Сире спостереження (raw): поза [0, 1] = {v_raw['count']} пікселів ({100.0 * v_raw['count'] / raw.size:.2f} %), "
          f"min = {raw.min():.4f}, max = {raw.max():.4f}")
    print(f"  Безумовний розв'язок:     поза Ω = {v_unc['count']} пікселів ({100.0 * v_unc['count'] / raw.size:.2f} %), "
          f"макс. порушення = {v_unc['max']:.6f}, E = {E_unc:.8f}")

    plt.figure(figsize=(9, 4))
    plt.hist(raw.ravel(), bins=120, alpha=0.55, label="сире спостереження")
    plt.hist(unconstrained.ravel(), bins=120, alpha=0.55, label="безумовний розв'язок")
    plt.axvline(0.0, color="red", ls="--", label="межі допустимої області")
    plt.axvline(1.0, color="red", ls="--")
    plt.xlabel("яскравість пікселя")
    plt.ylabel("кількість пікселів")
    plt.title(f"Лабораторна 5: розподіл яскравостей і порушення меж (Варіант №{STUDENT_ID})")
    plt.legend()
    plt.savefig("outputs/lab5_histogram.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Крок 5.5
    res_pg = projected_gradient(raw, lam_star, L_val, accelerated=False)
    res_fista = projected_gradient(raw, lam_star, L_val, accelerated=True)

    print("\n[Крок 5.5] Проєкція градієнта (перші 6 та останній крок):")
    print(f"{'k':>3} {'E(I_k)':>14} {'‖G_h‖':>12} {'Активних обм.':>15} {'Порушення':>12}")
    print("-" * 62)
    pg_rows = res_pg["rows"]
    for idx, r in enumerate(pg_rows):
        if idx < 6 or idx == len(pg_rows) - 1:
            print(f"{r['k']:>3d} {r['E']:>14.8f} {r['G']:>12.4e} {r['active']:>15d} {r['violation']:>12.1f}")
        elif idx == 6:
            print("...            ...          ...             ...          ...")

    total_pg = res_pg["n_f"] + res_pg["n_grad"]
    total_fista = res_fista["n_f"] + res_fista["n_grad"]

    # Крок 5.7
    res_pen = penalty_method(raw, lam_star, L_val)
    total_pen = res_pen["n_f"] + res_pen["n_grad"]
    v_pen = violation(res_pen["I"])

    print("\n[Крок 5.7] Таблиця зовнішніх ітерацій методу штрафів:")
    print(f"{'s':>2} {'r_s':>10} {'E(I_s)':>14} {'P(I_s)':>12} {'r_s*P(I_s)':>12} {'Порушення':>12} {'Поза Ω':>8}")
    print("-" * 78)
    for r in res_pen["rows"]:
        print(f"{r['s']:>2d} {r['r']:>10.0f} {r['E']:>14.8f} {r['P']:>12.3e} {r['rP']:>12.3e} {r['violation']:>12.2e} {r['outside']:>8d}")

    # Крок 5.8
    outer_str = f"{len(res_pen['rows'])} зовн."
    print("\n[Крок 5.8] Зведена таблиця порівняння методів умовної оптимізації:")
    print(f"{'Метод':<22} {'E(I*)':>14} {'Макс. поруш.':>14} {'Поза Ω':>8} {'Допустимий':>12} {'Ітерацій':>10} {'N_f':>5} {'N_∇f':>6} {'Разом':>7}")
    print("-" * 106)
    print(f"{'Проєкція градієнта':<22} {res_pg['E']:>14.8f} {0.0:>14.0f} {0:>8d} {'так':>12} {res_pg['iterations']:>10d} {res_pg['n_f']:>5d} {res_pg['n_grad']:>6d} {total_pg:>7d}")
    print(f"{'FISTA (прискорена)':<22} {res_fista['E']:>14.8f} {0.0:>14.0f} {0:>8d} {'так':>12} {res_fista['iterations']:>10d} {res_fista['n_f']:>5d} {res_fista['n_grad']:>6d} {total_fista:>7d}")
    print(f"{'Квадратичний штраф':<22} {res_pen['E']:>14.8f} {v_pen['max']:>14.2e} {v_pen['count']:>8d} {'ні':>12} {outer_str:>10} {res_pen['n_f']:>5d} {res_pen['n_grad']:>6d} {total_pen:>7d}")

    res_exact_pg = projected_gradient(raw, lam_star, L_val, accelerated=True, max_iter=1000, tol=1e-13)
    E_star_constrained = res_exact_pg["E"]

    plt.figure(figsize=(9, 5))
    for name, res in (("Проєкція градієнта", res_pg), ("FISTA", res_fista)):
        ys = [max(r["E"] - E_star_constrained, 1e-16) for r in res["rows"]]
        plt.semilogy(range(len(ys)), ys, label=name)
    plt.xlabel("номер ітерації")
    plt.ylabel("E(I_k) − E*")
    plt.title(f"Лабораторна 5: збіжність проєкційних методів (Варіант №{STUDENT_ID})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("outputs/lab5_convergence.png", dpi=150, bbox_inches="tight")
    plt.close()

    save_png(res_pg["I"], "outputs/lab5_restored.png")
    psnr_lab5 = psnr(res_pg["I"], clean)
    print(f"\n[Крок 5.8] PSNR з обмеженнями = {psnr_lab5:.4f} дБ")

    # Крок 5.9
    print("\n[Крок 5.9] Обов'язкові експерименти:")
    h_step = 1.0 / L_val
    I_wrong = project(raw.copy())
    for _ in range(200):
        g_w = energy_grad(I_wrong, raw, lam_star)
        I_next_w = project(I_wrong - h_step * g_w)
        g_norm_w = float(np.linalg.norm(g_w))
        g_map_w = float(np.linalg.norm(I_next_w - I_wrong) / h_step)
        I_wrong = I_next_w
    print("  Дослід 1 (неправильний критерій зупинки за ‖∇E‖ <= 1e-6):")
    print(f"    На ітерації {res_pg['iterations']}: ‖G_h‖ = {res_pg['G']:.2e}, але ‖∇E‖ = {res_pg['rows'][-1]['grad_norm']:.4f}")
    print(f"    На ітерації 200: ‖G_h‖ = {g_map_w:.2e}, але ‖∇E‖ = {g_norm_w:.4f}")

    print("  Дослід 2 (вплив множника зростання β у штрафному методі, до r ≈ 1e6):")
    for g_factor in (2.0, 10.0, 100.0):
        outer_n = math.ceil(math.log(1e6, g_factor)) + 1
        r_p = penalty_method(raw, lam_star, L_val, growth=g_factor, outer=outer_n)
        tot_calls = r_p["n_f"] + r_p["n_grad"]
        v_p = violation(r_p["I"])
        print(f"    Множник = {g_factor:<5.0f}: зовн. = {len(r_p['rows']):<2d}, r_max = {r_p['rows'][-1]['r']:.2e}, "
              f"разом = {tot_calls:<4d}, макс. порушення = {v_p['max']:.2e}")

    print("  Дослід 3 (ціна обумовленості L(Φ_r) = L + 2r та крок h_r = 1 / L(Φ_r)):")
    for r in res_pen["rows"]:
        print(f"    s={r['s']:>2d}, r={r['r']:>10.0f}, L(Φ_r)={r['L_r']:>12.4f}, h_r={r['h_r']:.4e}")

    I_opt = res_pg["I"]
    at_zero = I_opt <= 1e-12
    at_one = I_opt >= 1.0 - 1e-12
    active_map = np.full_like(I_opt, 0.5)
    active_map[at_zero] = 0.0
    active_map[at_one] = 1.0
    save_png(active_map, "outputs/lab5_active_map.png")
    print(f"  Дослід 4 (карта активних обмежень): I=0 -> {int(np.count_nonzero(at_zero))}, "
          f"I=1 -> {int(np.count_nonzero(at_one))}, разом -> {int(np.count_nonzero(at_zero | at_one))}")

    return total_pg, psnr_lab5


def main():
    os.makedirs("outputs", exist_ok=True)

    # Частина 0: вхідні дані
    clean = clean_image(SIZE)
    raw, noisy = add_noise(clean, NOISE_SIGMA, SEED)
    save_png(clean, "outputs/00_clean.png")
    save_png(noisy, "outputs/00_noisy.png")
    mse_in = mse(noisy, clean)
    psnr_in = psnr(noisy, clean)

    print(f"=== ВХІДНІ ДАНІ (Варіант №{STUDENT_ID}, seed={SEED}) ===")
    print(f"MSE шумного = {mse_in:.8f}, PSNR шумного = {psnr_in:.4f} дБ")

    # Послідовний запуск 
    oracle_1d, res_svenn = run_lab1(clean, noisy)
    _, res_gold, psnr_2 = run_lab2(clean, noisy, oracle_1d, res_svenn["a"], res_svenn["b"])
    res_nm, _, psnr_3 = run_lab3(clean, noisy, res_gold["x"])
    lam_star, L_val, res_nag, psnr_4 = run_lab4(clean, noisy)
    total_pg, psnr_5 = run_lab5(clean, raw, lam_star, L_val)

    # Підсумкова таблиця 
    total_nag = res_nag["n_f"] + res_nag["n_grad"]
    interval_str = f"[{res_svenn['a']:.4f}; {res_svenn['b']:.4f}]"
    sigma_str = f"σ* = {res_gold['x']:.6f}"
    simplex_str = f"({res_nm['x'][0]:.4f}, {res_nm['x'][1]:.4f})"
    nesterov_str = f"усі пікселі (λ* = {lam_star:.6f})"
    psnr_in_s = f"{psnr_in:.4f} дБ"
    psnr_2_s = f"{psnr_2:.4f} дБ"
    psnr_3_s = f"{psnr_3:.4f} дБ"
    psnr_4_s = f"{psnr_4:.4f} дБ"
    psnr_5_s = f"{psnr_5:.4f} дБ"

    print(f"\n=== УСЯ ДОРОГА В ОДНІЙ ТАБЛИЦІ (Варіант №{STUDENT_ID}) ===")
    print(f"{'Етап':<8} {'Метод':<20} {'Що підбирали':<32} {'Невідомих':>10} {'Звернень':>10} {'PSNR':>12}")
    print("-" * 96)
    print(f"{'Вхід':<8} {'—':<20} {'—':<32} {'—':>10} {'—':>10} {psnr_in_s:>12}")
    print(f"{'Лаб. 1':<8} {'Свенн':<20} {interval_str:<32} {'1':>10} {res_svenn['n_f']:>10d} {'—':>12}")
    print(f"{'Лаб. 2':<8} {'Золотий переріз':<20} {sigma_str:<32} {'1':>10} {res_gold['n_f']:>10d} {psnr_2_s:>12}")
    print(f"{'Лаб. 3':<8} {'Нелдер—Мід':<20} {simplex_str:<32} {'2':>10} {res_nm['n_f']:>10d} {psnr_3_s:>12}")
    print(f"{'Лаб. 4':<8} {'Нестеров с. о.':<20} {nesterov_str:<32} {'16 384':>10} {total_nag:>10d} {psnr_4_s:>12}")
    print(f"{'Лаб. 5':<8} {'Проєкція градієнта':<20} {'усі пікселі, з обмеженнями':<32} {'16 384':>10} {total_pg:>10d} {psnr_5_s:>12}")


if __name__ == "__main__":
    main()