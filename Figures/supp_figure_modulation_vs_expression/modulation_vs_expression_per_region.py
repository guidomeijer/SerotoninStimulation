#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Does the strength (|modulation index|) and latency of light modulation depend on the expression
level of the mouse?

1. Per region: correlate the per-mouse mean |modulation index| (and latency) with the expression
   level of the mouse, over mice.
2. Overall: several ways to ask whether the (signed) modulation index depends on expression,
   without the positive and negative modulations cancelling each other out.

Pearson correlations are used throughout.
"""

import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from os.path import join, realpath, dirname, split
from scipy.stats import pearsonr, chi2, norm
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from stim_functions import (paths, figure_style, load_subjects, combine_regions,
                            remove_artifact_neurons)

# Silence the mixed model fitting warnings (convergence, boundary, singular covariance);
# convergence is reported in the printed summary instead
warnings.simplefilter('ignore', ConvergenceWarning)
warnings.filterwarnings('ignore', module='statsmodels.regression.mixed_linear_model')

# Settings
MIN_NEURONS_PER_MOUSE = 5   # min. neurons (or modulated neurons for latency) per mouse and region
MIN_MICE = 3                # min. number of mice per region to compute a correlation
MIN_NEURONS_PER_REGION = 5  # min. neurons per region (over all mice) to include the region
ONLY_MODULATED_FOR_MI = True  # use only significantly modulated neurons for |modulation index|
ALPHA = 0.05

# Get paths
f_path, save_path = paths()
fig_path = join(f_path, split(dirname(realpath(__file__)))[-1])

# Load in data
neurons = pd.read_csv(join(save_path, 'light_modulated_neurons.csv'))
expression_df = pd.read_csv(join(save_path, 'expression_levels.csv'))
neurons = remove_artifact_neurons(neurons)
neurons['modulated'] = neurons['modulated'].astype(bool)

# Only sert-cre mice with an expression measure
subjects = load_subjects()
neurons = neurons.merge(subjects[['subject', 'sert-cre']], on='subject')
neurons = neurons[neurons['sert-cre'] == 1]
neurons = neurons.merge(expression_df[['subject', 'rel_fluo']], on='subject')

# Regions
neurons['region'] = combine_regions(neurons['region'], abbreviate=True)
neurons = neurons[~neurons['region'].isin(['root', 'void'])]

# Quantities
neurons['abs_mi'] = neurons['mod_index'].abs()
neurons['latency'] = neurons['latenzy'] * 1000  # ms
neurons.loc[neurons['latency'] <= 0, 'latency'] = np.nan  # zero latency is not a valid estimate

# Standardized expression for the mixed models (z-scored over mice, not neurons, so mice with
# many neurons don't dominate the mean and SD); this improves convergence and leaves p-values
# unchanged. Betas are per SD of expression; divide by FLUO_SD to get per %.
mouse_fluo = neurons.groupby('subject')['rel_fluo'].first()
FLUO_MEAN, FLUO_SD = mouse_fluo.mean(), mouse_fluo.std()
neurons['rel_fluo_z'] = (neurons['rel_fluo'] - FLUO_MEAN) / FLUO_SD

mi_neurons = neurons[neurons['modulated']] if ONLY_MODULATED_FOR_MI else neurons
lat_neurons = neurons[neurons['modulated'] & neurons['latency'].notna()]

# Drop regions with too few neurons (counted separately for each analysis)
mi_neurons = mi_neurons.groupby('region').filter(lambda g: g.shape[0] >= MIN_NEURONS_PER_REGION)
lat_neurons = lat_neurons.groupby('region').filter(lambda g: g.shape[0] >= MIN_NEURONS_PER_REGION)

# All neurons (modulated or not) for the percentage of modulated neurons
all_neurons = neurons.groupby('region').filter(lambda g: g.shape[0] >= MIN_NEURONS_PER_REGION).copy()
all_neurons['perc_mod'] = all_neurons['modulated'].astype(float) * 100  # 0 or 100 per neuron


def per_region_correlation(df, value):
    """Mean of `value` per mouse and region, then Spearman correlation with expression."""
    per_mouse = (df.groupby(['region', 'subject', 'rel_fluo'])[value]
                 .agg(['mean', 'size']).reset_index())
    per_mouse = per_mouse[per_mouse['size'] >= MIN_NEURONS_PER_MOUSE]
    rows = []
    for region, g in per_mouse.groupby('region'):
        if g.shape[0] < MIN_MICE:
            continue
        rho, p = pearsonr(g['rel_fluo'], g['mean'])
        rows.append(dict(region=region, n_mice=g.shape[0], rho=rho, p=p))
    res = pd.DataFrame(rows)
    res['p_corrected'] = multipletests(res['p'], method='fdr_bh')[1]
    return res.sort_values('rho').reset_index(drop=True), per_mouse


res_mi, mi_per_mouse = per_region_correlation(mi_neurons, 'abs_mi')
res_lat, lat_per_mouse = per_region_correlation(lat_neurons, 'latency')


# %% Plot per-region correlations
colors, dpi = figure_style()
f, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.5, 2.25), dpi=dpi)
for ax, res, title in [(ax1, res_mi, '|Modulation index|'), (ax2, res_lat, 'Latency')]:
    ax.barh(np.arange(res.shape[0]), res['rho'],
            color=['k' if p < ALPHA else 'lightgrey' for p in res['p_corrected']])
    for i, (p_unc, p_cor) in enumerate(zip(res['p'], res['p_corrected'])):
        if p_cor < ALPHA:
            ax.text(0, i, '**', ha='center', va='center', fontsize=7)
        elif p_unc < ALPHA:
            ax.text(0, i, '*', ha='center', va='center', fontsize=7)
    ax.set(yticks=np.arange(res.shape[0]),
           yticklabels=[f'{r} ({n})' for r, n in zip(res['region'], res['n_mice'])],
           xlabel='Pearson r with expression', title=title, xlim=[-1, 1])
    ax.axvline(0, color='k', lw=0.5)
sns.despine(trim=True)
plt.tight_layout()
# plt.savefig(join(fig_path, 'modulation_vs_expression_per_region.pdf'))



# %% Scatter plots per region (all regions; one dot per mouse)
SCATTER_MIN_NEURONS = 1  # min. neurons per mouse and region to show a dot
STATS_MIN_MICE = 3       # min. mice to compute and draw a correlation
all_regions = sorted(neurons['region'].unique())
n_cols = 5
n_rows = int(np.ceil(len(all_regions) / n_cols))


def scatter_per_region(groups, ylabel, ylim_zero=False):
    """groups: list of (name, neuron dataframe, value column, color)."""
    pms = []
    for name, df, value, color in groups:
        pm = df.groupby(['region', 'subject', 'rel_fluo'])[value].agg(['mean', 'size']).reset_index()
        pms.append(pm[pm['size'] >= SCATTER_MIN_NEURONS])
    f, axs = plt.subplots(n_rows, n_cols, figsize=(7, 1.6 * n_rows), dpi=dpi,
                          sharex=True, squeeze=False)
    axs = axs.flatten()
    for ax, region in zip(axs, all_regions):
        title = region
        for (name, _, _, color), pm in zip(groups, pms):
            g = pm[pm['region'] == region]
            if g.shape[0] == 0:
                continue
            ax.scatter(g['rel_fluo'], g['mean'], s=5, color=color)
            if g.shape[0] >= STATS_MIN_MICE and g['rel_fluo'].nunique() > 1:
                r, p = pearsonr(g['rel_fluo'], g['mean'])
                sns.regplot(data=g, x='rel_fluo', y='mean', ax=ax, scatter=False, ci=None,
                            line_kws={'color': color, 'lw': 1})
                title += f'\n{name[:3]}: r={r:.2f}, p={p:.2f}'
            else:
                title += f'\n{name[:3]}: n={g.shape[0]}'
        if ylim_zero:
            ax.axhline(0, color='k', lw=0.5)
        ax.set_title(title, fontsize=7)
        ax.set(xlabel='', xticks=[0, 100, 200, 300], ylabel='')
    for ax in axs[len(all_regions):]:
        ax.axis('off')
    f.supxlabel('Relative expression (%)', fontsize=7, y=0.025)
    f.supylabel(ylabel, fontsize=7)
    sns.despine(trim=False)
    plt.tight_layout()
    return f


# MI of enhanced and suppressed neurons
enh_neurons = neurons[neurons['modulated'] & (neurons['mod_index'] > 0)]
sup_neurons = neurons[neurons['modulated'] & (neurons['mod_index'] < 0)]
f = scatter_per_region([('Enhanced', enh_neurons, 'mod_index', 'tab:red'),
                        ('Suppressed', sup_neurons, 'mod_index', 'tab:blue')],
                       'Modulation index', ylim_zero=True)
plt.savefig(join(fig_path, 'MI_vs_expression.pdf'))
plt.savefig(join(fig_path, 'MI_vs_expression.jpg'), dpi=600)

# Latency
f = scatter_per_region([('Latency', lat_neurons, 'latency', 'k')], 'Latency (ms)')
plt.savefig(join(fig_path, 'latency_vs_expression.pdf'))
plt.savefig(join(fig_path, 'latency_vs_expression.jpg'), dpi=600)


# %% Overall effect of expression on the (signed) modulation index
# The signed MI can't be used directly: enhanced (+) and suppressed (-) neurons cancel out.
# Instead, ask separate questions per mouse:
#   A. mean |MI| of all neurons, corrected for region (neuron's |MI| minus the region mean over
#      all mice, so mice that happened to record from strongly modulated regions don't confound)
#   B. fraction of neurons that is enhanced / suppressed
#   C. mean MI of significantly enhanced and of significantly suppressed neurons separately
neurons['abs_mi_resid'] = neurons['abs_mi'] - neurons.groupby('region')['abs_mi'].transform('mean')
neurons['enhanced'] = neurons['modulated'] & (neurons['mod_index'] > 0)
neurons['suppressed'] = neurons['modulated'] & (neurons['mod_index'] < 0)

per_mouse = neurons.groupby(['subject', 'rel_fluo']).agg(
    abs_mi_resid=('abs_mi_resid', 'mean'),
    perc_enh=('enhanced', lambda x: x.mean() * 100),
    perc_sup=('suppressed', lambda x: x.mean() * 100),
    n_neurons=('abs_mi', 'size')).reset_index()
per_mouse['mi_enh'] = per_mouse['subject'].map(
    neurons[neurons['enhanced']].groupby('subject')['mod_index'].mean())
per_mouse['mi_sup'] = per_mouse['subject'].map(
    neurons[neurons['suppressed']].groupby('subject')['mod_index'].mean())
# Region-corrected latency of modulated neurons (same correction as for |MI|)
lat_resid = lat_neurons['latency'] - lat_neurons.groupby('region')['latency'].transform('mean')
per_mouse['latency_resid'] = per_mouse['subject'].map(
    lat_resid.groupby(lat_neurons['subject']).mean())

panels = [('abs_mi_resid', 'Region-corrected\n|modulation index|'),
          ('perc_enh', 'Enhanced neurons (%)'),
          ('perc_sup', 'Suppressed neurons (%)'),
          ('mi_enh', 'MI of enhanced neurons'),
          ('mi_sup', 'MI of suppressed neurons'),
          ('latency_resid', 'Region-corrected\nlatency (ms)')]
f, axs = plt.subplots(1, len(panels), figsize=(9, 1.75), dpi=dpi)
for ax, (col, label) in zip(axs, panels):
    d = per_mouse.dropna(subset=[col])
    rho, p = pearsonr(d['rel_fluo'], d[col])
    sns.regplot(data=d, x='rel_fluo', y=col, ax=ax, ci=None,
                scatter_kws={'s': 5, 'color': 'k'}, line_kws={'color': 'tab:red', 'lw': 1})
    ax.set(xlabel='Relative expression (%)', ylabel=label,
           title=f'r={rho:.2f}, p={p:.3f}')
    ax.title.set_fontsize(6)
sns.despine(trim=True)
plt.tight_layout()
# plt.savefig(join(fig_path, 'modulation_vs_expression_overall.pdf'))

# %% Region effect with and without expression as covariate
# Neuron-level mixed models with a random intercept per mouse:
#   without:  value ~ C(region)            + (1 | mouse)
#   with:     value ~ C(region) + rel_fluo_z + (1 | mouse)
# The region effect is tested with a likelihood-ratio test against the same model without
# C(region) (fit with ML, not REML, because the fixed effects differ between the models).
# Regions use deviation (sum-to-zero) coding, so each region coefficient is that region's
# deviation from the grand mean over regions (not from a reference region). The omitted last
# level is reconstructed as minus the sum of the other coefficients.

# Optimizers tried in this order. The default 'lbfgs' is not used: on these data it runs into
# the boundary (mouse variance = 0) and returns llf = inf while still reporting convergence.
FIT_METHODS = ['powell', 'nm']


def fit_mixed(formula, df):
    """ML fit with a random intercept per mouse. Tries each optimizer in turn and returns the
    first fit that converged with a finite log-likelihood."""
    model = smf.mixedlm(formula, df, groups=df['subject'])
    for method in FIT_METHODS:
        fit = model.fit(reml=False, method=method, maxiter=5000)
        if fit.converged and np.isfinite(fit.llf):
            return fit
    raise RuntimeError(f'No optimizer converged for: {formula}')


def fit_lrt(df, value, covariate):
    full = fit_mixed(f'{value} ~ C(region, Sum){covariate}', df)
    null = fit_mixed(f'{value} ~ 1{covariate}', df)
    lr = 2 * (full.llf - null.llf)
    dof = len(full.fe_params) - len(null.fe_params)
    return full, lr, dof, chi2.sf(lr, dof)


def region_effect(df, value, label):
    """Fit the models and print a short summary answering:
    (1) do regions differ after accounting for mouse-to-mouse variance?
    (2) does expression predict the value (controlling for region)?"""
    df = df.dropna(subset=[value, 'rel_fluo_z'])
    fits, lrt = {}, {}
    for name, cov in [('without', ''), ('with', ' + rel_fluo_z')]:
        mdl, lr, dof, p = fit_lrt(df, value, cov)
        fits[name], lrt[name] = mdl, (lr, dof, p)
    lr, dof, p = lrt['without']
    p_cov = lrt['with'][2]
    beta, p_beta = fits['with'].params['rel_fluo_z'], fits['with'].pvalues['rel_fluo_z']
    print(f'\n{label} ({df.shape[0]} neurons, {df["subject"].nunique()} mice, '
          f'{df["region"].nunique()} regions)')
    print(f'  (1) Region effect:  chi2({dof}) = {lr:.1f}, p = {p:.2g}  '
          f'[with expression as covariate: p = {p_cov:.2g}]')
    print(f'  (2) Expression:     beta = {beta:.3g} per SD ({beta / FLUO_SD:.3g} per %), '
          f'p = {p_beta:.2g}, mouse var = {fits["with"].cov_re.iloc[0, 0]:.3g}')
    if not all(m.converged for m in fits.values()):
        print('  (warning: not all models converged)')
    coefs = pd.concat([deviation_coefs(m, df, name) for name, m in fits.items()], axis=1)
    coefs['shift'] = coefs['with'] - coefs['without']
    return coefs


def deviation_coefs(mdl, df, name):
    """Deviation from the grand mean for every region, incl. the omitted last level."""
    levels = sorted(df['region'].unique())
    reg_params = [p for p in mdl.fe_params.index if p.startswith('C(region, Sum)')]
    est = mdl.fe_params[reg_params].values
    cov = mdl.cov_params().loc[reg_params, reg_params].values
    est = np.append(est, -est.sum())
    se = np.append(np.sqrt(np.diag(cov)), np.sqrt(cov.sum()))
    p = 2 * norm.sf(np.abs(est / se))
    return pd.DataFrame({name: est, f'p_{name}': p}, index=pd.Index(levels, name='region'))


print('\n===== Neuron-level mixed models, random intercept per mouse =====')
coefs_mi = region_effect(mi_neurons, 'abs_mi', '|Modulation index|')
# Signed MI: region differences in net modulation (balance of enhancement and suppression)
coefs_signed_mi = region_effect(mi_neurons, 'mod_index', 'Signed modulation index')
coefs_lat = region_effect(lat_neurons, 'latency', 'Latency (ms)')
# Percentage modulated: linear probability model on 0/100 per neuron, so region deviations are
# in percentage points
coefs_perc = region_effect(all_neurons, 'perc_mod', 'Modulated neurons (%)')

# Logistic checks for the binary outcome:
# - Region: logistic regression with mouse as a fixed effect, so regions are compared within
#   mice; likelihood-ratio test against the model without region.
# - Expression: logistic GEE with neurons clustered by mouse (exchangeable correlation within
#   mouse), bias-reduced robust SE because there are only ~10 mice. The GEE can't be used for
#   the region test: its robust covariance has rank < 12 with this few mice.
bin_df = all_neurons.assign(modulated=all_neurons['modulated'].astype(int))
glm_full = smf.glm('modulated ~ C(region) + C(subject)', bin_df,
                   family=sm.families.Binomial()).fit()
glm_null = smf.glm('modulated ~ C(subject)', bin_df, family=sm.families.Binomial()).fit()
glm_lr = 2 * (glm_full.llf - glm_null.llf)
glm_dof = glm_full.df_model - glm_null.df_model
gee = smf.gee('modulated ~ C(region, Sum) + rel_fluo_z', 'subject', bin_df,
              family=sm.families.Binomial(),
              cov_struct=sm.cov_struct.Exchangeable()).fit(cov_type='bias_reduced')
print(f'  Logistic check, region (mouse as fixed effect): chi2({glm_dof:.0f}) = {glm_lr:.1f}, '
      f'p = {chi2.sf(glm_lr, glm_dof):.2g}')
print(f'  Logistic check, expression (GEE): OR = {np.exp(gee.params["rel_fluo_z"]):.2f} per SD, '
      f'p = {gee.pvalues["rel_fluo_z"]:.2g}')

# Plot region deviations without vs with the covariate, and the shift per region
f, axs = plt.subplots(4, 2, figsize=(4.5, 8), dpi=dpi)
for row, coefs, title in [(0, coefs_mi, '|Modulation index|'),
                          (1, coefs_signed_mi, 'Signed modulation index'),
                          (2, coefs_lat, 'Latency (ms)'),
                          (3, coefs_perc, 'Modulated neurons (%)')]:
    ax = axs[row, 0]
    ax.scatter(coefs['without'], coefs['with'], s=5, color='k')
    lims = [np.min(coefs[['without', 'with']].values), np.max(coefs[['without', 'with']].values)]
    ax.plot(lims, lims, color='grey', ls='--', lw=0.75)
    ax.set(xlabel='Region deviation\nwithout expression',
           ylabel='Region deviation\nwith expression', title=title)
    ax = axs[row, 1]
    c = coefs.sort_values('shift')
    ax.barh(np.arange(c.shape[0]), c['shift'], color='grey')
    ax.axvline(0, color='k', lw=0.5)
    ax.set(yticks=np.arange(c.shape[0]), yticklabels=c.index,
           xlabel='Shift (with - without)', title=title)
    ax.tick_params(axis='y', labelsize=5)
sns.despine(trim=False)
plt.tight_layout()
plt.savefig(join(fig_path, 'region_effect_with_without_expression.pdf'))
plt.savefig(join(fig_path, 'region_effect_with_without_expression.jpg'), dpi=600)


# %% Mixed model results vs expression as scatter plots (MI of enhanced and suppressed neurons, latency)
# Partial residuals: each neuron's value minus the model-estimated region effect, so what is
# left is grand mean + expression effect + mouse intercept + noise. These are averaged per mouse
# (dot size = number of neurons, as the model weights mice by their neurons). The line and band
# are the model's fixed expression effect with its 95% CI, at the grand mean over regions.

def plot_mixed_model(ax, df, value, ylabel, color='k'):
    # Fit on standardized expression, plot on the original % axis
    df = df.dropna(subset=[value, 'rel_fluo_z'])
    mdl = fit_mixed(f'{value} ~ C(region, Sum) + rel_fluo_z', df)
    b0, b1 = mdl.fe_params['Intercept'], mdl.fe_params['rel_fluo_z']
    fixed = mdl.model.exog @ mdl.fe_params.values
    df = df.assign(partial=df[value] - fixed + b0 + b1 * df['rel_fluo_z'])
    pm = df.groupby(['subject', 'rel_fluo'])['partial'].agg(['mean', 'size']).reset_index()

    x = np.linspace(df['rel_fluo'].min(), df['rel_fluo'].max(), 100)
    x_z = (x - FLUO_MEAN) / FLUO_SD
    X = np.column_stack([np.ones_like(x_z), x_z])
    V = mdl.cov_params().loc[['Intercept', 'rel_fluo_z'], ['Intercept', 'rel_fluo_z']].values
    se = np.sqrt(np.einsum('ij,jk,ik->i', X, V, X))
    y = b0 + b1 * x_z

    line_color = 'tab:red' if color == 'k' else color
    ax.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=line_color, alpha=0.2, lw=0)
    ax.plot(x, y, color=line_color, lw=1)
    ax.scatter(pm['rel_fluo'], pm['mean'], s=pm['size'] / pm['size'].max() * 30, color=color)
    ax.margins(y=0.2)  # extra space above and below the data
    ax.set(xlabel='Relative expression (%)', ylabel=ylabel,
           title=('p<0.001' if mdl.pvalues['rel_fluo_z'] < 0.001
                  else f'p={mdl.pvalues["rel_fluo_z"]:.3f}'))
    ax.title.set_fontsize(6)


# Enhanced and suppressed modulated neurons, each with regions of too few neurons dropped
min_region = lambda g: g.shape[0] >= MIN_NEURONS_PER_REGION
enh_mi_neurons = mi_neurons[mi_neurons['mod_index'] > 0].groupby('region').filter(min_region)
sup_mi_neurons = mi_neurons[mi_neurons['mod_index'] < 0].groupby('region').filter(min_region)

f, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(5.25, 1.75), dpi=dpi)
plot_mixed_model(ax1, lat_neurons, 'latency', 'Latency (ms)')
plot_mixed_model(ax2, enh_mi_neurons, 'mod_index', 'MI of enhanced neurons', color='tab:red')
plot_mixed_model(ax3, sup_mi_neurons, 'mod_index', 'MI of suppressed neurons', color='tab:blue')
sns.despine(trim=False)
plt.tight_layout()
plt.savefig(join(fig_path, 'modulation_vs_expression_mixed_model.pdf'))
plt.savefig(join(fig_path, 'modulation_vs_expression_mixed_model.jpg'), dpi=600)
plt.show()
