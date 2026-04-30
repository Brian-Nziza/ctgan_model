import random
import numpy as np
import torch
import pandas as pd
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from ctgan import CTGAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from scipy.stats import ks_2samp, wasserstein_distance

# ── LOAD AND CLEAN DATA (once) ───────────────────────────────────────────────
df = pd.read_csv('processed.cleveland.data', header=None)
df.columns = [
    'age', 'gender', 'chestPainType', 'restingBP',
    'cholesterol', 'fastingBS', 'restingECG', 'maxHeartRate',
    'exerciseAngina', 'stDepression', 'stSlope',
    'numVessels', 'thalassemia', 'diagnosis'
]
df = df.replace('?', np.nan)
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna().reset_index(drop=True)
df['diagnosis'] = (df['diagnosis'] > 0).astype(int)

discrete_cols = [
    'gender', 'chestPainType', 'fastingBS', 'restingECG',
    'exerciseAngina', 'stSlope', 'thalassemia', 'diagnosis'
]

NUMERICAL_COLS = ['age', 'cholesterol', 'restingBP', 'maxHeartRate', 'stDepression']

# ── RUN EXPERIMENT MULTIPLE TIMES ────────────────────────────────────────────
SEEDS = [42, 7, 123, 456, 2024]
N_RUNS = len(SEEDS)

results = {
    'real_baseline': [],
    'tstr_no_ocl': [],
    'tstr_with_ocl': [],
    'conformance': [],
    'train_time': [],
    'gen_time': [],
    'syn_age_mean': [],
    'syn_chol_mean': [],
    'syn_bp_mean': [],
    'syn_hr_mean': [],
    'syn_st_mean': [],
    'syn_age_std': [],
    'syn_chol_std': [],
    'syn_bp_std': [],
    'syn_hr_std': [],
    'syn_st_std': [],
    # KS statistics and p-values per numerical col
    'ks_age': [], 'ks_chol': [], 'ks_bp': [], 'ks_hr': [], 'ks_st': [],
    'ksp_age': [], 'ksp_chol': [], 'ksp_bp': [], 'ksp_hr': [], 'ksp_st': [],
    # Wasserstein distances per numerical col
    'wd_age': [], 'wd_chol': [], 'wd_bp': [], 'wd_hr': [], 'wd_st': [],
}

# We'll accumulate all synthetic data across runs for the final correlation plot
all_synthetic_dfs = []

for run_idx, seed in enumerate(SEEDS):
    print(f"\n{'='*60}")
    print(f"  RUN {run_idx+1}/{N_RUNS}  (seed={seed})")
    print(f"{'='*60}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    X = df.drop('diagnosis', axis=1)
    y = df['diagnosis']
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )
    df_train = X_tr.copy()
    df_train['diagnosis'] = y_tr.values
    df_train = df_train.reset_index(drop=True)

    print(f"  Training CTGAN on {len(df_train)} records...")
    start = time.time()
    model = CTGAN(epochs=300, batch_size=50, pac=5, verbose=False)
    model.fit(df_train, discrete_cols)
    t_train = time.time() - start

    start = time.time()
    synthetic_df = model.sample(1000)
    t_gen = time.time() - start

    # OCL validation
    violations = 0
    validated_rows = []
    for _, row in synthetic_df.iterrows():
        valid = True
        if not (0 < row['age'] < 120):
            violations += 1
            row['age'] = max(1, min(119, row['age']))
        if not (0 < row['cholesterol'] < 600):
            violations += 1
            row['cholesterol'] = max(1, min(599, row['cholesterol']))
        if not (0 < row['restingBP'] < 250):
            violations += 1
            row['restingBP'] = max(1, min(249, row['restingBP']))
        if not (0 < row['maxHeartRate'] < 220):
            violations += 1
            row['maxHeartRate'] = max(1, min(219, row['maxHeartRate']))
        if row['gender'] not in [0, 1]:
            violations += 1
            valid = False
        if row['diagnosis'] not in [0, 1]:
            violations += 1
            valid = False
        if valid:
            validated_rows.append(row)
    validated_df = pd.DataFrame(validated_rows).reset_index(drop=True)
    conformance_rate = 100 * (1000 - violations) / 1000

    # ── MULTIVARIATE FIDELITY ─────────────────────────────────────────────
    ks_keys  = ['ks_age',  'ks_chol',  'ks_bp',  'ks_hr',  'ks_st']
    ksp_keys = ['ksp_age', 'ksp_chol', 'ksp_bp', 'ksp_hr', 'ksp_st']
    wd_keys  = ['wd_age',  'wd_chol',  'wd_bp',  'wd_hr',  'wd_st']

    for col, ks_k, ksp_k, wd_k in zip(NUMERICAL_COLS, ks_keys, ksp_keys, wd_keys):
        real_vals = df[col].dropna().values
        syn_vals  = synthetic_df[col].dropna().values
        ks_stat, ks_p = ks_2samp(real_vals, syn_vals)
        wd = wasserstein_distance(real_vals, syn_vals)
        results[ks_k].append(ks_stat)
        results[ksp_k].append(ks_p)
        results[wd_k].append(wd)

    all_synthetic_dfs.append(synthetic_df[NUMERICAL_COLS].copy())

    # Real baseline
    clf_r = RandomForestClassifier(random_state=seed)
    clf_r.fit(X_tr, y_tr)
    base = balanced_accuracy_score(y_te, clf_r.predict(X_te))

    # Synthetic with OCL
    X_ocl = validated_df.drop('diagnosis', axis=1)
    y_ocl = validated_df['diagnosis']
    clf_ocl = RandomForestClassifier(random_state=seed)
    clf_ocl.fit(X_ocl, y_ocl)
    tstr_ocl = balanced_accuracy_score(y_te, clf_ocl.predict(X_te))

    # Synthetic without OCL
    X_raw = synthetic_df.drop('diagnosis', axis=1)
    y_raw = synthetic_df['diagnosis']
    clf_raw = RandomForestClassifier(random_state=seed)
    clf_raw.fit(X_raw, y_raw)
    tstr_noocl = balanced_accuracy_score(y_te, clf_raw.predict(X_te))

    results['real_baseline'].append(base)
    results['tstr_no_ocl'].append(tstr_noocl)
    results['tstr_with_ocl'].append(tstr_ocl)
    results['conformance'].append(conformance_rate)
    results['train_time'].append(t_train)
    results['gen_time'].append(t_gen)
    results['syn_age_mean'].append(synthetic_df['age'].mean())
    results['syn_chol_mean'].append(synthetic_df['cholesterol'].mean())
    results['syn_bp_mean'].append(synthetic_df['restingBP'].mean())
    results['syn_hr_mean'].append(synthetic_df['maxHeartRate'].mean())
    results['syn_st_mean'].append(synthetic_df['stDepression'].mean())
    results['syn_age_std'].append(synthetic_df['age'].std())
    results['syn_chol_std'].append(synthetic_df['cholesterol'].std())
    results['syn_bp_std'].append(synthetic_df['restingBP'].std())
    results['syn_hr_std'].append(synthetic_df['maxHeartRate'].std())
    results['syn_st_std'].append(synthetic_df['stDepression'].std())

    print(f"  Train time: {t_train:.1f}s | Gen time: {t_gen:.2f}s")
    print(f"  Conformance: {conformance_rate:.1f}%")
    print(f"  Real baseline: {base:.3f}")
    print(f"  TSTR no OCL:   {tstr_noocl:.3f}")
    print(f"  TSTR with OCL: {tstr_ocl:.3f}")
    print(f"  KS stats  (age, chol, bp, hr, st): "
          f"{results['ks_age'][-1]:.3f}, {results['ks_chol'][-1]:.3f}, "
          f"{results['ks_bp'][-1]:.3f}, {results['ks_hr'][-1]:.3f}, "
          f"{results['ks_st'][-1]:.3f}")
    print(f"  KS p-vals (age, chol, bp, hr, st): "
          f"{results['ksp_age'][-1]:.3f}, {results['ksp_chol'][-1]:.3f}, "
          f"{results['ksp_bp'][-1]:.3f}, {results['ksp_hr'][-1]:.3f}, "
          f"{results['ksp_st'][-1]:.3f}")
    print(f"  Wasserstein (age, chol, bp, hr, st): "
          f"{results['wd_age'][-1]:.3f}, {results['wd_chol'][-1]:.3f}, "
          f"{results['wd_bp'][-1]:.3f}, {results['wd_hr'][-1]:.3f}, "
          f"{results['wd_st'][-1]:.3f}")

# ── AGGREGATE RESULTS ─────────────────────────────────────────────────────────
def stats(values):
    arr = np.array(values)
    return arr.mean(), arr.std()

print(f"\n{'='*60}")
print(f"  AGGREGATED RESULTS OVER {N_RUNS} RUNS")
print(f"{'='*60}")

print("\n=== REAL DATA STATS ===")
print(df[NUMERICAL_COLS].describe().round(2))

print("\n=== SYNTHETIC DATA STATS — averaged across runs ===")
print(f"  {'Attribute':<15} {'Mean (avg)':>10}  {'Std (avg)':>10}")
for attr, mkey, skey in [
    ('age',          'syn_age_mean',  'syn_age_std'),
    ('cholesterol',  'syn_chol_mean', 'syn_chol_std'),
    ('restingBP',    'syn_bp_mean',   'syn_bp_std'),
    ('maxHeartRate', 'syn_hr_mean',   'syn_hr_std'),
    ('stDepression', 'syn_st_mean',   'syn_st_std'),
]:
    m_avg, _ = stats(results[mkey])
    s_avg, _ = stats(results[skey])
    print(f"  {attr:<15} {m_avg:>10.2f}  {s_avg:>10.2f}")

print("\n=== MULTIVARIATE FIDELITY (paste into new Table) ===")
print(f"  {'Attribute':<15} {'KS stat':>8}  {'KS p-val':>10}  {'Wasserstein':>12}")
col_map = [
    ('age',          'ks_age',  'ksp_age',  'wd_age'),
    ('cholesterol',  'ks_chol', 'ksp_chol', 'wd_chol'),
    ('restingBP',    'ks_bp',   'ksp_bp',   'wd_bp'),
    ('maxHeartRate', 'ks_hr',   'ksp_hr',   'wd_hr'),
    ('stDepression', 'ks_st',   'ksp_st',   'wd_st'),
]
for attr, ksk, kspk, wdk in col_map:
    ks_m, ks_s   = stats(results[ksk])
    ksp_m, ksp_s = stats(results[kspk])
    wd_m, wd_s   = stats(results[wdk])
    print(f"  {attr:<15} {ks_m:>8.3f}  {ksp_m:>10.3f}  {wd_m:>12.3f}")
    print(f"  {'':15} {'±'+f'{ks_s:.3f}':>8}  {'±'+f'{ksp_s:.3f}':>10}  {'±'+f'{wd_s:.3f}':>12}")

print("\n=== OCL CONFORMANCE ===")
m, s = stats(results['conformance'])
print(f"  Conformance: {m:.1f}% ± {s:.1f}%")

print("\n=== TSTR RESULTS ===")
m_b, s_b = stats(results['real_baseline'])
m_n, s_n = stats(results['tstr_no_ocl'])
m_o, s_o = stats(results['tstr_with_ocl'])
print(f"  Real baseline:        {m_b:.3f} ± {s_b:.3f}")
print(f"  Synthetic no OCL:     {m_n:.3f} ± {s_n:.3f}")
print(f"  Synthetic with OCL:   {m_o:.3f} ± {s_o:.3f}")
print(f"  Utility retention:    {100*m_o/m_b:.1f}%")
print(f"  OCL adds:             {m_o - m_n:+.3f}")

print("\n=== RUNTIME ===")
m_t, s_t = stats(results['train_time'])
m_g, s_g = stats(results['gen_time'])
print(f"  Training:   {m_t:.1f}s ± {s_t:.1f}s")
print(f"  Generation: {m_g:.3f}s ± {s_g:.3f}s")

print("\n=== INDIVIDUAL RUN BREAKDOWN ===")
print(f"{'Seed':<8}{'Real':<10}{'No OCL':<10}{'With OCL':<10}{'Conform':<10}")
for i, seed in enumerate(SEEDS):
    print(f"{seed:<8}"
          f"{results['real_baseline'][i]:<10.3f}"
          f"{results['tstr_no_ocl'][i]:<10.3f}"
          f"{results['tstr_with_ocl'][i]:<10.3f}"
          f"{results['conformance'][i]:<10.1f}")

# ── CORRELATION HEATMAP FIGURE ────────────────────────────────────────────────
print("\nGenerating correlation heatmap figure...")

real_corr = df[NUMERICAL_COLS].corr()
syn_all   = pd.concat(all_synthetic_dfs, ignore_index=True)
syn_corr  = syn_all.corr()

col_labels = ['Age', 'Chol.', 'RestBP', 'MaxHR', 'ST-Dep.']

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

sns.heatmap(real_corr, ax=axes[0], annot=True, fmt='.2f', cmap='coolwarm',
            vmin=-1, vmax=1, xticklabels=col_labels, yticklabels=col_labels,
            annot_kws={'size': 9}, linewidths=0.5)
axes[0].set_title('(a) Real Data', fontsize=11, fontweight='bold')

sns.heatmap(syn_corr, ax=axes[1], annot=True, fmt='.2f', cmap='coolwarm',
            vmin=-1, vmax=1, xticklabels=col_labels, yticklabels=col_labels,
            annot_kws={'size': 9}, linewidths=0.5)
axes[1].set_title('(b) Synthetic Data (avg. across 5 runs)', fontsize=11, fontweight='bold')

plt.tight_layout()
fig.savefig('correlation_heatmap.pdf', bbox_inches='tight', dpi=300)
fig.savefig('correlation_heatmap.png', bbox_inches='tight', dpi=300)
print("  Saved: correlation_heatmap.pdf and correlation_heatmap.png")

# Print the actual correlation matrices for reference
print("\n=== REAL CORRELATION MATRIX ===")
print(real_corr.round(3).to_string())
print("\n=== SYNTHETIC CORRELATION MATRIX ===")
print(syn_corr.round(3).to_string())

# Frobenius norm of difference — single summary number of correlation preservation
frob = np.linalg.norm(real_corr.values - syn_corr.values, 'fro')
print(f"\n  Frobenius norm ||C_real - C_syn||_F = {frob:.4f}  (lower = better)")

print("\n=== ALL DONE ===")

//hehehe