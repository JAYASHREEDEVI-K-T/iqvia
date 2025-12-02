import pandas as pd
import numpy as np

# 1. Load both datasets
prescription_df = pd.read_csv('Extended_Prescription_Data_24Months.csv')
call_activity_df = pd.read_csv('sample_call_activity_202503.csv')

# 2. Convert call dates to month format
call_activity_df['CALL_DATE'] = pd.to_datetime(call_activity_df['CALL_DATE'])
call_activity_df['CALL_MONTH'] = call_activity_df['CALL_DATE'].dt.strftime('%Y%m').astype(int)

# 3. Aggregate call activity by physician and month
call_summary = call_activity_df.groupby(['ONEKEY_ID', 'CALL_MONTH']).agg({
    'CALL_DATE': 'count',  # Total calls
    'CALL_DURATION_MIN': 'sum',  # Total duration
    'REP_ID': 'nunique',  # Unique reps
    'CAMPAIGN_FLAG': 'max',  # 1 if any campaign call
    'CALL_TYPE': lambda x: x.mode()[0] if len(x) > 0 else 'None',  # Most common call type
    'CALL_OUTCOME': lambda x: (x == 'Successful').sum()  # Count successful calls
}).rename(columns={
    'CALL_DATE': 'total_calls',
    'CALL_DURATION_MIN': 'total_duration_min',
    'REP_ID': 'unique_reps',
    'CAMPAIGN_FLAG': 'had_campaign_call',
    'CALL_TYPE': 'primary_call_type',
    'CALL_OUTCOME': 'successful_calls'
}).reset_index()

# 4. Merge with prescription data
integrated_df = prescription_df.merge(
    call_summary,
    left_on=['ONEKEY_ID', 'DATA_MONTH'],
    right_on=['ONEKEY_ID', 'CALL_MONTH'],
    how='left'
)

# 5. Fill missing values (physicians with no calls)
integrated_df['total_calls'] = integrated_df['total_calls'].fillna(0).astype(int)
integrated_df['total_duration_min'] = integrated_df['total_duration_min'].fillna(0).astype(int)
integrated_df['unique_reps'] = integrated_df['unique_reps'].fillna(0).astype(int)
integrated_df['had_campaign_call'] = integrated_df['had_campaign_call'].fillna(0).astype(int)
integrated_df['successful_calls'] = integrated_df['successful_calls'].fillna(0).astype(int)
integrated_df['primary_call_type'] = integrated_df['primary_call_type'].fillna('No Call')

# 6. Drop the redundant CALL_MONTH column
integrated_df = integrated_df.drop('CALL_MONTH', axis=1, errors='ignore')

# 7. Save the integrated dataset
integrated_df.to_csv('integrated_campaign_data.csv', index=False)

print(f"✓ Integration Complete!")
print(f"  - Total Records: {len(integrated_df):,}")
print(f"  - Unique Physicians: {integrated_df['ONEKEY_ID'].nunique():,}")
print(f"  - Date Range: {integrated_df['DATA_MONTH'].min()} to {integrated_df['DATA_MONTH'].max()}")
print(f"  - Records with Campaign Calls: {integrated_df['had_campaign_call'].sum():,}")
print(f"\n✓ File saved: integrated_campaign_data.csv")
