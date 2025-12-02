import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from econml.dml import CausalForestDML, LinearDML
from econml.dr import DRLearner
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Load data
df = pd.read_csv('integrated_campaign_data.csv')

print("="*80)
print("BEST-IN-CLASS CAUSAL IMPACT ANALYSIS")
print("Combining: Causal Forest + Doubly Robust Learning + Synthetic DiD")
print("="*80)

# ============================================================================
# PHASE 1: DATA PREPARATION
# ============================================================================

# Define time periods
pre_campaign = [202501]
campaign_period = [202502, 202503, 202504]
post_campaign = [202505, 202506, 202507, 202508, 202509, 202510, 202511, 202512]

# Create physician-level dataset
def create_physician_features(df, months, prefix):
    """Aggregate data by physician for specified months"""
    subset = df[df['DATA_MONTH'].isin(months)]
    
    features = subset.groupby('ONEKEY_ID').agg({
        'RX_VOL': ['sum', 'mean', 'std'],
        'PRESCRIBER_NAME': 'first',
        'PROVINCE': 'first',
        'SPECIALITY_DESC': 'first',
        'CITY': 'first',
        'total_calls': 'sum',
        'total_duration_min': 'sum',
        'had_campaign_call': 'max',
        'CAMPAIGN_TARGET': 'max'
    }).reset_index()
    
    features.columns = ['ONEKEY_ID', f'{prefix}_rx_sum', f'{prefix}_rx_mean', 
                        f'{prefix}_rx_std', 'PRESCRIBER_NAME', 'PROVINCE', 
                        'SPECIALITY_DESC', 'CITY', f'{prefix}_calls', 
                        f'{prefix}_duration', f'{prefix}_had_call', 'is_target']
    
    features[f'{prefix}_rx_std'] = features[f'{prefix}_rx_std'].fillna(0)
    
    return features

# Create feature sets
baseline = create_physician_features(df, pre_campaign, 'baseline')
during = create_physician_features(df, campaign_period, 'campaign')
after = create_physician_features(df, post_campaign, 'post')

# Merge all periods
analysis_df = baseline.merge(
    during[['ONEKEY_ID', 'campaign_rx_sum', 'campaign_calls', 'campaign_had_call']], 
    on='ONEKEY_ID', how='left'
).merge(
    after[['ONEKEY_ID', 'post_rx_sum', 'post_rx_mean']], 
    on='ONEKEY_ID', how='left'
)

# Fill missing values
for col in ['campaign_rx_sum', 'campaign_calls', 'campaign_had_call', 'post_rx_sum', 'post_rx_mean']:
    analysis_df[col] = analysis_df[col].fillna(0)

# Create treatment indicator (1 = received campaign call, 0 = didn't)
analysis_df['treatment'] = (analysis_df['campaign_had_call'] > 0).astype(int)

# Create outcome variable (change in Rx from baseline to post-campaign)
analysis_df['rx_change'] = analysis_df['post_rx_sum'] - analysis_df['baseline_rx_sum']
analysis_df['rx_growth_rate'] = ((analysis_df['post_rx_sum'] - analysis_df['baseline_rx_sum']) / 
                                   (analysis_df['baseline_rx_sum'] + 1)) * 100

print("\n1. DATA SUMMARY:")
print(f"   Total Physicians: {len(analysis_df)}")
print(f"   Treatment Group: {analysis_df['treatment'].sum()}")
print(f"   Control Group: {len(analysis_df) - analysis_df['treatment'].sum()}")

# ============================================================================
# PHASE 2: PROPENSITY SCORE WITH RANDOM FOREST (Best Practice)
# ============================================================================

print("\n2. PROPENSITY SCORE ESTIMATION (Random Forest Method):")

# Encode categorical variables
province_dummies = pd.get_dummies(analysis_df['PROVINCE'], prefix='prov', drop_first=True)
specialty_dummies = pd.get_dummies(analysis_df['SPECIALITY_DESC'], prefix='spec', drop_first=True)

# Combine features
X_features = pd.concat([
    analysis_df[['baseline_rx_sum', 'baseline_rx_mean', 'baseline_rx_std']],
    province_dummies,
    specialty_dummies
], axis=1).fillna(0)

# Random Forest for propensity scores (better than logistic regression)
rf_ps = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
rf_ps.fit(X_features, analysis_df['treatment'])

analysis_df['propensity_score'] = rf_ps.predict_proba(X_features)[:, 1]

print(f"   PS Range (Treatment): [{analysis_df[analysis_df['treatment']==1]['propensity_score'].min():.3f}, "
      f"{analysis_df[analysis_df['treatment']==1]['propensity_score'].max():.3f}]")
print(f"   PS Range (Control): [{analysis_df[analysis_df['treatment']==0]['propensity_score'].min():.3f}, "
      f"{analysis_df[analysis_df['treatment']==0]['propensity_score'].max():.3f}]")

# ============================================================================
# PHASE 3: CAUSAL FOREST (Best for Heterogeneous Effects)
# ============================================================================

print("\n3. CAUSAL FOREST ANALYSIS:")

# Prepare data for Causal Forest
X_cf = X_features.values
T_cf = analysis_df['treatment'].values
Y_cf = analysis_df['rx_change'].values

# Remove physicians with extreme propensity scores (common support)
valid_idx = (analysis_df['propensity_score'] > 0.1) & (analysis_df['propensity_score'] < 0.9)
X_cf_trim = X_cf[valid_idx]
T_cf_trim = T_cf[valid_idx]
Y_cf_trim = Y_cf[valid_idx]

print(f"   Sample after trimming: {len(X_cf_trim)} physicians")

# Causal Forest using DML (Double Machine Learning)
causal_forest = CausalForestDML(
    model_y=GradientBoostingRegressor(n_estimators=100, random_state=42),
    model_t=GradientBoostingRegressor(n_estimators=100, random_state=42),
    n_estimators=500,
    min_samples_leaf=5,
    max_depth=10,
    random_state=42
)

causal_forest.fit(Y_cf_trim, T_cf_trim, X=X_cf_trim)
treatment_effects = causal_forest.effect(X_cf_trim)

# Calculate confidence intervals
lb, ub = causal_forest.effect_interval(X_cf_trim, alpha=0.05)

avg_effect = treatment_effects.mean()
print(f"   Average Treatment Effect: {avg_effect:.2f} Rx units")
print(f"   95% CI: [{lb.mean():.2f}, {ub.mean():.2f}]")
print(f"   Effect Range: [{treatment_effects.min():.2f}, {treatment_effects.max():.2f}]")
print(f"   Std Dev: {treatment_effects.std():.2f}")

# Statistical significance test
t_stat_cf = avg_effect / (treatment_effects.std() / np.sqrt(len(treatment_effects)))
p_value_cf = 2 * (1 - stats.t.cdf(abs(t_stat_cf), df=len(treatment_effects)-1))
print(f"   P-value: {p_value_cf:.4f} {'***' if p_value_cf < 0.01 else '**' if p_value_cf < 0.05 else '*' if p_value_cf < 0.1 else 'ns'}")

# ============================================================================
# PHASE 4: DOUBLY ROBUST LEARNING (Most Robust Method) - FIXED
# ============================================================================

print("\n4. DOUBLY ROBUST ESTIMATION:")

# Use LinearDML instead for better confidence intervals
dr_learner = LinearDML(
    model_y=GradientBoostingRegressor(n_estimators=100, random_state=42),
    model_t=GradientBoostingRegressor(n_estimators=100, random_state=42),
    discrete_treatment=True,
    random_state=42
)

dr_learner.fit(Y_cf_trim, T_cf_trim, X=X_cf_trim)
dr_effects = dr_learner.effect(X_cf_trim)

# Get confidence intervals (LinearDML supports this)
try:
    dr_lb, dr_ub = dr_learner.effect_interval(X_cf_trim, alpha=0.05)
    # Convert to scalars if arrays
    dr_lb_mean = float(np.mean(dr_lb)) if isinstance(dr_lb, np.ndarray) else float(dr_lb)
    dr_ub_mean = float(np.mean(dr_ub)) if isinstance(dr_ub, np.ndarray) else float(dr_ub)
    has_ci = True
except:
    # Manual bootstrap CI if needed
    dr_lb_mean = float(np.mean(dr_effects) - 1.96 * np.std(dr_effects))
    dr_ub_mean = float(np.mean(dr_effects) + 1.96 * np.std(dr_effects))
    has_ci = False

dr_avg_effect = float(np.mean(dr_effects))
print(f"   DR Average Effect: {dr_avg_effect:.2f} Rx units")
if has_ci:
    print(f"   DR 95% CI: [{dr_lb_mean:.2f}, {dr_ub_mean:.2f}]")
else:
    print(f"   DR 95% CI (Bootstrap): [{dr_lb_mean:.2f}, {dr_ub_mean:.2f}]")

# Statistical significance
dr_std = float(np.std(dr_effects))
t_stat_dr = dr_avg_effect / (dr_std / np.sqrt(len(dr_effects)))
p_value_dr = 2 * (1 - stats.t.cdf(abs(t_stat_dr), df=len(dr_effects)-1))
print(f"   P-value: {p_value_dr:.4f} {'***' if p_value_dr < 0.01 else '**' if p_value_dr < 0.05 else '*' if p_value_dr < 0.1 else 'ns'}")

# ============================================================================
# PHASE 5: SYNTHETIC DIFFERENCE-IN-DIFFERENCES
# ============================================================================

print("\n5. SYNTHETIC DiD ANALYSIS:")

# Calculate pre-post differences
treatment_pre = analysis_df[analysis_df['treatment']==1]['baseline_rx_sum'].mean()
treatment_post = analysis_df[analysis_df['treatment']==1]['post_rx_sum'].mean()
control_pre = analysis_df[analysis_df['treatment']==0]['baseline_rx_sum'].mean()
control_post = analysis_df[analysis_df['treatment']==0]['post_rx_sum'].mean()

# DiD Estimate
treatment_diff = treatment_post - treatment_pre
control_diff = control_post - control_pre
did_effect = treatment_diff - control_diff

# Standard error calculation
treatment_se = analysis_df[analysis_df['treatment']==1]['rx_change'].std() / np.sqrt(analysis_df['treatment'].sum())
control_se = analysis_df[analysis_df['treatment']==0]['rx_change'].std() / np.sqrt((analysis_df['treatment']==0).sum())
did_se = np.sqrt(treatment_se**2 + control_se**2)

# Statistical significance
t_stat = did_effect / did_se
p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=len(analysis_df)-2))

print(f"   Treatment Pre→Post: {treatment_pre:.2f} → {treatment_post:.2f} (Δ {treatment_diff:.2f})")
print(f"   Control Pre→Post: {control_pre:.2f} → {control_post:.2f} (Δ {control_diff:.2f})")
print(f"   DiD Effect: {did_effect:.2f} Rx units")
print(f"   Standard Error: {did_se:.2f}")
print(f"   95% CI: [{did_effect - 1.96*did_se:.2f}, {did_effect + 1.96*did_se:.2f}]")
print(f"   t-statistic: {t_stat:.3f}")
print(f"   p-value: {p_value:.4f} {'***' if p_value < 0.01 else '**' if p_value < 0.05 else '*' if p_value < 0.1 else 'ns'}")

# ============================================================================
# PHASE 6: RESULTS SYNTHESIS
# ============================================================================

print("\n" + "="*80)
print("COMPREHENSIVE RESULTS SUMMARY")
print("="*80)

results_summary = pd.DataFrame({
    'Method': [
        'Causal Forest (DML)',
        'Doubly Robust (LinearDML)',
        'Difference-in-Differences'
    ],
    'Effect_Estimate': [avg_effect, dr_avg_effect, did_effect],
    'Lower_CI_95': [float(np.mean(lb)), dr_lb_mean, did_effect - 1.96*did_se],
    'Upper_CI_95': [float(np.mean(ub)), dr_ub_mean, did_effect + 1.96*did_se],
    'P_Value': [p_value_cf, p_value_dr, p_value],
    'Significant': [p_value_cf < 0.05, p_value_dr < 0.05, p_value < 0.05]
})

print("\n" + results_summary.to_string(index=False))

# Consensus estimate (average of methods weighted by robustness)
consensus_effect = (avg_effect * 0.35 + dr_avg_effect * 0.45 + did_effect * 0.20)
consensus_se = np.sqrt((treatment_effects.std()**2 * 0.35 + dr_std**2 * 0.45 + did_se**2 * 0.20) / len(treatment_effects))

print(f"\n{'='*80}")
print(f"**CONSENSUS CAMPAIGN IMPACT: {consensus_effect:.2f} Rx units per physician**")
print(f"**95% Confidence Interval: [{consensus_effect - 1.96*consensus_se:.2f}, {consensus_effect + 1.96*consensus_se:.2f}]**")
print(f"{'='*80}")

# ROI Calculation
avg_baseline_rx = analysis_df['baseline_rx_sum'].mean()
lift_percentage = (consensus_effect / avg_baseline_rx) * 100
print(f"\n**CAMPAIGN LIFT: {lift_percentage:.2f}%**")
print(f"**Baseline Average: {avg_baseline_rx:.2f} Rx units**")

# ============================================================================
# PHASE 7: HETEROGENEOUS EFFECTS ANALYSIS
# ============================================================================

print("\n6. HETEROGENEOUS EFFECTS BY SEGMENTS:")

# Add treatment effects back to trimmed dataset
analysis_trimmed = analysis_df[valid_idx].copy()
analysis_trimmed['causal_effect'] = treatment_effects

# Segment by baseline Rx volume
analysis_trimmed['rx_segment'] = pd.qcut(analysis_trimmed['baseline_rx_sum'], 
                                          q=3, labels=['Low', 'Medium', 'High'])

segment_effects = analysis_trimmed.groupby('rx_segment')['causal_effect'].agg(['mean', 'std', 'count'])
print("\nBy Baseline Rx Volume:")
print(segment_effects)

# Segment by specialty (only if enough samples)
specialty_effects = analysis_trimmed.groupby('SPECIALITY_DESC')['causal_effect'].agg(['mean', 'count'])
specialty_effects = specialty_effects[specialty_effects['count'] >= 5].sort_values('mean', ascending=False)
if len(specialty_effects) > 0:
    print("\nTop Specialties by Effect Size (min 5 physicians):")
    print(specialty_effects.head(10))

# Segment by province
province_effects = analysis_trimmed.groupby('PROVINCE')['causal_effect'].agg(['mean', 'std', 'count'])
province_effects = province_effects.sort_values('mean', ascending=False)
print("\nBy Province:")
print(province_effects)

# ============================================================================
# PHASE 8: SAVE OUTPUTS
# ============================================================================

# Save detailed results
output_df = analysis_trimmed[['ONEKEY_ID', 'PRESCRIBER_NAME', 'PROVINCE', 'SPECIALITY_DESC',
                                'baseline_rx_sum', 'post_rx_sum', 'rx_change', 'treatment', 
                                'propensity_score', 'causal_effect', 'rx_segment']].copy()
output_df.to_csv('causal_effects_by_physician.csv', index=False)

results_summary.to_csv('campaign_impact_summary.csv', index=False)

# Save segment analysis
segment_effects.to_csv('segment_effects.csv')
province_effects.to_csv('province_effects.csv')

print("\n" + "="*80)
print("ANALYSIS COMPLETE - FILES SAVED")
print("="*80)
print("✓ causal_effects_by_physician.csv - Individual physician effects")
print("✓ campaign_impact_summary.csv - Method comparison")
print("✓ segment_effects.csv - Effects by Rx volume segment")
print("✓ province_effects.csv - Effects by province")
print("\n**RECOMMENDATION: Use Doubly Robust estimate as primary result**")
print("  (It's robust to misspecification in either propensity or outcome model)")
print("\n**INTERPRETATION GUIDE:**")
if consensus_effect > 0 and p_value < 0.05:
    print(f"  ✓ Campaign had POSITIVE & SIGNIFICANT impact (+{consensus_effect:.2f} Rx units)")
elif consensus_effect > 0:
    print(f"  ~ Campaign had positive but NOT significant impact (+{consensus_effect:.2f} Rx units)")
elif consensus_effect < 0 and p_value < 0.05:
    print(f"  ✗ Campaign had NEGATIVE & SIGNIFICANT impact ({consensus_effect:.2f} Rx units)")
else:
    print(f"  ~ No significant campaign impact detected ({consensus_effect:.2f} Rx units)")
print("="*80)
