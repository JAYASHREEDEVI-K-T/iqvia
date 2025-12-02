import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("STEP 6: PHYSICIAN TARGETING MODEL")
print("Who Should We Target in the Next Campaign?")
print("="*80)

# Load causal analysis results
df = pd.read_csv('causal_effects_by_physician.csv')

# Define "success" - physicians who responded positively to campaign
df['high_responder'] = (df['causal_effect'] > 20).astype(int)  # +20 Rx threshold

print(f"\n1. TARGET DEFINITION:")
print(f"   High Responders (Effect > +20 Rx): {df['high_responder'].sum()}")
print(f"   Low/Negative Responders: {(df['high_responder']==0).sum()}")

# Feature engineering
province_dummies = pd.get_dummies(df['PROVINCE'], prefix='prov')
specialty_dummies = pd.get_dummies(df['SPECIALITY_DESC'], prefix='spec')

# Create features
X = pd.concat([
    df[['baseline_rx_sum', 'rx_segment']].copy(),
    province_dummies,
    specialty_dummies
], axis=1)

# Encode rx_segment
X['rx_segment'] = X['rx_segment'].map({'Low': 0, 'Medium': 1, 'High': 2})

y = df['high_responder']

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = GradientBoostingClassifier(n_estimators=200, max_depth=4, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred_proba = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_pred_proba)

print(f"\n2. MODEL PERFORMANCE:")
print(f"   Test Accuracy: {model.score(X_test, y_test):.2%}")
print(f"   ROC-AUC Score: {auc:.3f}")

# Feature importance
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print(f"\n3. TOP 10 PREDICTIVE FEATURES:")
print(importance.head(10).to_string(index=False))

# Now score ALL physicians (including those never contacted)
print(f"\n4. SCORING ALL PHYSICIANS IN DATABASE...")

# Load full dataset
df_full = pd.read_csv('integrated_campaign_data.csv')

# Get unique physician profiles
all_physicians = df_full.groupby('ONEKEY_ID').agg({
    'PRESCRIBER_NAME': 'first',
    'PROVINCE': 'first',
    'SPECIALITY_DESC': 'first',
    'CITY': 'first',
    'RX_VOL': 'sum',
    'had_campaign_call': 'max'
}).reset_index()

# Classify physicians by Rx volume
all_physicians['baseline_rx_sum'] = all_physicians['RX_VOL']
all_physicians['rx_segment'] = pd.qcut(all_physicians['baseline_rx_sum'], 
                                        q=3, labels=[0, 1, 2], duplicates='drop')

# Prepare features for scoring
prov_dum = pd.get_dummies(all_physicians['PROVINCE'], prefix='prov')
spec_dum = pd.get_dummies(all_physicians['SPECIALITY_DESC'], prefix='spec')

X_all = pd.concat([
    all_physicians[['baseline_rx_sum', 'rx_segment']],
    prov_dum,
    spec_dum
], axis=1)

# Align columns with training data
for col in X.columns:
    if col not in X_all.columns:
        X_all[col] = 0

X_all = X_all[X.columns]

# Score all physicians
all_physicians['response_score'] = model.predict_proba(X_all)[:, 1]
all_physicians['recommended'] = model.predict(X_all)

# Identify NEW high-potential targets (not yet contacted)
new_targets = all_physicians[
    (all_physicians['had_campaign_call'] == 0) & 
    (all_physicians['recommended'] == 1)
].sort_values('response_score', ascending=False)

print(f"\n5. TARGETING RECOMMENDATIONS:")
print(f"   Total physicians in database: {len(all_physicians)}")
print(f"   Already contacted in campaign: {all_physicians['had_campaign_call'].sum()}")
print(f"   NEW high-potential targets identified: {len(new_targets)}")

print(f"\n{'='*80}")
print(f"TOP 30 PHYSICIANS TO TARGET IN NEXT CAMPAIGN:")
print(f"{'='*80}")
print(new_targets[['PRESCRIBER_NAME', 'CITY', 'PROVINCE', 'SPECIALITY_DESC', 
                    'baseline_rx_sum', 'response_score']].head(30).to_string(index=False))

# Save outputs
new_targets.to_csv('next_campaign_targets.csv', index=False)
all_physicians.to_csv('all_physicians_scored.csv', index=False)

print(f"\n{'='*80}")
print(f"✓ FILES SAVED:")
print(f"{'='*80}")
print(f"  1. next_campaign_targets.csv - {len(new_targets)} priority physicians")
print(f"  2. all_physicians_scored.csv - {len(all_physicians)} physicians with scores")

# Calculate expected ROI
expected_effect_per_physician = df[df['high_responder']==1]['causal_effect'].mean()
total_expected_lift = expected_effect_per_physician * len(new_targets)

print(f"\n{'='*80}")
print(f"EXPECTED CAMPAIGN IMPACT (If you target recommended physicians):")
print(f"{'='*80}")
print(f"  Physicians to target: {len(new_targets)}")
print(f"  Expected effect per physician: +{expected_effect_per_physician:.1f} Rx units")
print(f"  Total expected Rx lift: +{total_expected_lift:.0f} Rx units")
print(f"  vs. Previous campaign: +{total_expected_lift / all_physicians['had_campaign_call'].sum():.1f}x better")

print(f"\n{'='*80}")
print(f"✓ ANALYSIS COMPLETE!")
print(f"{'='*80}")
