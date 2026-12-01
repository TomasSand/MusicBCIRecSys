import pandas as pd

# id,track_name,artist_name,v,a
# 400782,Non Crollo,Fabri Fibra,0.5,0.6
# 204669,Bordeaux - Bilbao,Tv-2,0.6,0.5

# Average valence and arousal per "id" (not per file) across files given a list of CSV file paths
# Join on "id" and compute average "v" and "a"
def average_va(file_paths):
    combined_df = pd.DataFrame()

    for i, file_path in enumerate(file_paths):
        df = pd.read_csv(file_path)
        if i == 0:
            combined_df = df[['id', 'track_name', 'artist_name', 'v', 'a']].copy()
        else:
            combined_df = combined_df.merge(df[['id', 'track_name', 'artist_name', 'v', 'a']], on='id', suffixes=('', f'_{i}'))
            
    # Calculate average valence and arousal
    valence_cols = [col for col in combined_df.columns if col.startswith('v_')]
    arousal_cols = [col for col in combined_df.columns if col.startswith('a_')]
    
    combined_df['v'] = combined_df[valence_cols].mean(axis=1)
    combined_df['a'] = combined_df[arousal_cols].mean(axis=1)

    return combined_df


if __name__ == "__main__":
    file_paths = [
        'datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite-seed-42.csv',
        'datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite-seed-43.csv',
        'datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite-seed-44.csv',
        'datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite-seed-45.csv',
        'datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite-seed-46.csv',
        'datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite-seed-47.csv',
        'datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite-seed-48.csv',
        'datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite-seed-49.csv',
        'datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite-seed-50.csv',
        'datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite-seed-51.csv',
    ]
    avg_df = average_va(file_paths)
    avg_df = avg_df[['id', 'track_name', 'artist_name', 'v', 'a']]
    avg_df.to_csv('datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite-avg.csv', index=False)
