import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# 1. Load ResNet-18 predictions and EWMA parameters
# ==============================================================================
BASE_DIR = os.environ.get("PROJECT_BASE_DIR", os.getcwd())
csv_path = os.path.join(BASE_DIR, "resnet18_output", "csv", "tsfabrics_resnet18_01.csv")
params_path = os.path.join(BASE_DIR, "resnet18_output", "ewma_params.npz")

if not os.path.exists(csv_path):
    raise FileNotFoundError(f"File not found: {csv_path}. Please run tsfabrics_build_and_train_resnet18.py first.")
if not os.path.exists(params_path):
    raise FileNotFoundError(f"File not found: {params_path}. Please run 2_find_L_monte_carlo.py first.")

df = pd.read_csv(csv_path)
params = np.load(params_path)

P0 = float(params["P0"])
L_val = float(params["L"])
lam = float(params["lam"])
n = int(params["n"])
std_p = np.sqrt(max(P0 * (1.0 - P0), 1e-8) / n)

norm_pool = df[df["true_label"] == 0]["pred_label"].to_numpy(dtype=np.float32)
def_pool = df[df["true_label"] == 1]["pred_label"].to_numpy(dtype=np.float32)

# ==============================================================================
# 2. Simulate single run t = 1..60 (30 normal groups, 30 shifted groups @ 15%)
# ==============================================================================
rng = np.random.default_rng(42)
n_normal = 30
n_defect = 30
total_steps = n_normal + n_defect
shift_at = n_normal + 1
defect_rate_after = 0.15

z_val = P0
z_series = [P0]
ucl_series = [P0]
lcl_series = [P0]

first_ooc_t = None

for t in range(1, total_steps + 1):
    rate = P0 if t <= n_normal else defect_rate_after
    k_def = rng.binomial(n=n, p=rate)

    batch_parts = []
    if n - k_def > 0 and len(norm_pool) > 0:
        batch_parts.append(rng.choice(norm_pool, size=n - k_def, replace=True))
    if k_def > 0 and len(def_pool) > 0:
        batch_parts.append(rng.choice(def_pool, size=k_def, replace=True))

    batch = np.concatenate(batch_parts) if batch_parts else np.zeros(n, dtype=np.float32)
    p_hat = float(np.mean(batch))

    z_val = lam * p_hat + (1.0 - lam) * z_val

    factor = np.sqrt((lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2 * t)))
    ucl = P0 + L_val * std_p * factor
    lcl = max(0.0, P0 - L_val * std_p * factor)

    z_series.append(z_val)
    ucl_series.append(ucl)
    lcl_series.append(lcl)

    # Count first OOC starting from t = 1
    if first_ooc_t is None and (z_val > ucl or z_val < lcl):
        first_ooc_t = t

ucl_ss = ucl_series[-1]
lcl_ss = lcl_series[-1]

# ==============================================================================
# 3. Plot EWMA Control Chart (Single Simulation Run - Example)
# ==============================================================================
t_axis = np.arange(0, total_steps + 1)
fig, ax = plt.subplots(figsize=(11.8, 5.2), dpi=160)

ax.axvspan(0, n_normal + 0.5, color="#eef7ee", alpha=0.8, label="In-Control (Normal)")
ax.axvspan(
    n_normal + 0.5,
    total_steps,
    color="#fdf0f0",
    alpha=0.8,
    label=f"Out-of-Control (Defect ~{defect_rate_after:.0%})",
)

ax.plot(t_axis, ucl_series, color="#d62728", linestyle="--", linewidth=1.7, label=f"UCL (steady ≈ {ucl_ss:.4f})")
ax.plot(t_axis, lcl_series, color="#2ca02c", linestyle="--", linewidth=1.7, label=f"LCL (steady ≈ {lcl_ss:.4f})")
ax.axhline(P0, color="#555555", linestyle=":", linewidth=1.3, label=f"Center Line ($P_0 = {P0:.4f}$)")
ax.plot(t_axis, z_series, color="#1f77b4", marker="o", markersize=4.5, linewidth=2.2, label="EWMA ($Z_t$)")

ax.text(total_steps + 0.6, ucl_ss, f"UCL = {ucl_ss:.4f}", color="#b71c1c", fontsize=8.5, fontweight="bold", va="center")
ax.text(total_steps + 0.6, lcl_ss, f"LCL = {lcl_ss:.4f}", color="#1b5e20", fontsize=8.5, fontweight="bold", va="center")

ax.axvline(n_normal + 0.5, color="#ff7f0e", linestyle="-.", linewidth=1.8, label=f"Shift Start (t={shift_at})")
if first_ooc_t is not None:
    ax.scatter([first_ooc_t], [z_series[first_ooc_t]], color="#d62728", s=95, zorder=6, edgecolors="white", linewidth=1.2)
    ax.annotate(
        f"First OOC (t={first_ooc_t})",
        xy=(first_ooc_t, z_series[first_ooc_t]),
        xytext=(first_ooc_t + 2.5, z_series[first_ooc_t] + max((max(z_series) - P0) * 0.12, 0.005)),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
        fontsize=9,
        fontweight="bold",
        color="#b71c1c",
    )

top_val = max(max(z_series), max(ucl_series))
ax.set_ylim(-0.004, max(top_val * 1.18, 0.10))
ax.set_xlim(0, total_steps + 9.5)

ax.set_title(
    f"EWMA Control Chart - Single Simulation Run (Example)\n(n={n}, λ={lam}, L={L_val:.4f}, P0={P0:.4f})",
    fontsize=12,
    fontweight="bold",
    pad=10,
)
ax.set_xlabel(f"Group (n = {n} images/group)", fontsize=10)
ax.set_ylabel("EWMA Statistic ($Z_t$)", fontsize=10)
ax.grid(True, linestyle="--", alpha=0.35)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.5, ncol=2)

plt.tight_layout()
out_dir = os.path.join(BASE_DIR, "resnet18_output")
os.makedirs(out_dir, exist_ok=True)
out_file = os.path.join(out_dir, "ewma_clean_chart.png")
plt.savefig(out_file, dpi=180)
plt.show()

print(f"Saved chart to: {os.path.abspath(out_file)}")
print(f"UCL (steady) = {ucl_ss:.4f} | LCL (steady) = {lcl_ss:.4f} | P0 = {P0:.4f}")
if first_ooc_t is not None:
    print(f"First OOC (counted from t = 1): t = {first_ooc_t} groups (n = {n} images/group)")
else:
    print("No OOC point detected in the simulated window.")

# ==============================================================================
# 4. Simulate ARL_1 after Shift (H1: p = p1) via model predictions (1,000 runs)
# ==============================================================================
def simulate_arl1_from_model(
    p0, p1, L, lam, n, preds_normal, preds_defect, num_sim=1000, max_steps=10000, seed=42
):
    rng_sim = np.random.default_rng(seed)
    std_p_sim = np.sqrt(max(p0 * (1.0 - p0), 1e-8) / n)
    base_factor = lam / (2.0 - lam)
    one_minus_lam = 1.0 - lam
    decay = one_minus_lam ** 2

    rl_list = []
    for _ in range(num_sim):
        z_t = p0
        one_minus_lam_2t = 1.0
        rl = max_steps

        for t in range(1, max_steps + 1):
            k_defect = rng_sim.binomial(n=n, p=p1)
            k_normal = n - k_defect
            s_def = rng_sim.choice(preds_defect, size=k_defect, replace=True).sum() if k_defect > 0 else 0
            s_nor = rng_sim.choice(preds_normal, size=k_normal, replace=True).sum() if k_normal > 0 else 0
            p_hat_t = (s_def + s_nor) / n

            z_t = lam * p_hat_t + one_minus_lam * z_t
            one_minus_lam_2t *= decay
            factor = np.sqrt(base_factor * (1.0 - one_minus_lam_2t))
            ucl_t = p0 + L * std_p_sim * factor
            lcl_t = max(0.0, p0 - L * std_p_sim * factor)

            if z_t > ucl_t or z_t < lcl_t:
                rl = t
                break

        rl_list.append(rl)

    rl_arr = np.array(rl_list, dtype=float)
    arl = float(np.mean(rl_arr))
    sdrl = float(np.std(rl_arr, ddof=1))
    se = float(sdrl / np.sqrt(num_sim))
    return arl, sdrl, se

print("\n" + "=" * 72)
print(f"ARL_1 Summary after Shift (H1: p = p1) | P0 = {P0:.6f}, L = {L_val:.4f}, n = {n}, lambda = {lam}")
print("1,000 simulations per p1 (via model pred_label):")
print("-" * 72)

for p1_test in [0.05, 0.08, 0.10, 0.15, 0.20]:
    arl1_mean, sdrl1, se1 = simulate_arl1_from_model(
        P0, p1_test, L_val, lam, n, norm_pool, def_pool, num_sim=1000, seed=42
    )
    print(f"  p1 = {p1_test:.2f} -> ARL_1 = {arl1_mean:6.2f} +/- {se1:5.2f} groups (n={n}/group) | SDRL = {sdrl1:6.2f}")

print("=" * 72)