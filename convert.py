import pandas as pd


"""
This script is used to convert the previous UMAP24 dataset to a new one with context-aware features linked to the interaction data.
"""

# Load the item and interaction data
item_df = pd.read_csv('lastfm_umap24_revised.item', sep='\t')
interaction_df = pd.read_csv('lastfm_umap24_revised.inter', sep='\t')

# Fill NaN values with zeros for specific columns
item_df[['v:float', 'a:float', 'd:float', 'stsc:float']] = item_df[['v:float', 'a:float', 'd:float', 'stsc:float']].fillna(0)

# Select relevant columns from item_df
item_df_feat = item_df[['track_id:token', 'v:float', 'a:float', 'd:float', 'stsc:float']]

# Merge interaction_df with item_df on track_id
merged_df = pd.merge(interaction_df, item_df_feat, on='track_id:token', how='left')

# Remove the columns from item_df
item_df = item_df.drop(['v:float', 'a:float', 'd:float', 'stsc:float'], axis=1)

# Check if the final inter dataframe has still NaN values on the v, a, d, and stsc columns
if merged_df[['v:float', 'a:float', 'd:float', 'stsc:float']].isnull().values.any():
    print("Context-aware interaction data has NaN values. Filling them with zeros...")
    merged_df[['v:float', 'a:float', 'd:float', 'stsc:float']] = merged_df[['v:float', 'a:float', 'd:float', 'stsc:float']].fillna(0)

# Save the merged dataframe to a new file
merged_df.to_csv('lastfm_umap24_revised.inter', index=False, sep='\t')

# Save the item_df to a new file
item_df.to_csv('lastfm_umap24_revised.item', index=False, sep='\t')

print("Context-aware interaction data saved successfully.")
