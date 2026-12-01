import os
from time import time

import pandas as pd

from utils import best_match_combined


def generate_interactions(tracks, dataset, dataset_item):
    
    # Extract the track names and authors
    user_id = tracks['user_id'].tolist()
    track_names = tracks['track_name'].tolist()
    artist_names = tracks['artist_name'].tolist()
    
    # Get the track names and authors from the dataset
    dataset_track_names = dataset['track_name'].tolist()
    dataset_artist_names = dataset['artist_name'].tolist()
    
    # Get the track VADS from the dataset item
    dataset_vads = dataset_item[['track_id:token', 'v:float', 'a:float', 'd:float', 'stsc:float']]
    
    # Prepare the interaction dataframe
    interactions = pd.DataFrame(columns=[
        'user_id:token', 'track_id:token', 'rating:float', 'timestamp:float', 'v:float', 'a:float', 'd:float', 'stsc:float'
    ])
    
    # Check if the tracks are already in the dataset
    rating_step = 1 / 20
    rating = 5
    previous_user_id = None
    for user_idx, data in enumerate(zip(track_names, artist_names)):
        
        # If the user id is different, reset the rating
        if previous_user_id != user_id[user_idx]:
            rating = 5
            previous_user_id = user_id[user_idx]
        
        # Extract the track name and author
        track_name, artist_name = data
        
        # Get the best match
        best_track, best_artist, idx = best_match_combined(track_name, artist_name, dataset_track_names, dataset_artist_names)
        
        # Get the track id from the dataset
        track_id = dataset['id'].iloc[idx]
        
        # Get the rating
        rating = rating - rating_step
        
        # Get the timestamp
        timestamp = round(time(), 1)
        
        # Find the VADS
        vads = dataset_vads[dataset_vads['track_id:token'] == track_id][['v:float', 'a:float', 'd:float', 'stsc:float']].values[0]
        
        # Print the best match
        print(f'Checking:   {track_name} with author {artist_name}')
        print(f'Best match: {best_track} with author {best_artist}')
        print(f'Writing interaction record: {user_id[user_idx]} {track_id} {rating} {timestamp} {vads}')
        
        # Add the interaction to the dataframe
        interactions.loc[len(interactions)] = [user_id[user_idx], track_id, rating, timestamp, *vads]
    
        # Save the interactions
        interactions.to_csv('output/interactions.csv', sep='\t', index=False)


if __name__ == '__main__':
    
    # Log
    print('Generating interactions...')
    
    # Ensure output directory exists
    os.makedirs('output', exist_ok=True)
    
    # Load the tracks to ingest
    tracks = pd.read_csv('data/tracks.csv', sep='\t')
    
    # Load the tracks currently in the dataset
    dataset_item = pd.read_csv('../dataset/preprocessed/lastfm_umap24_user_study/lastfm_umap24_user_study.item_vads', sep="\t", dtype=str)
    
    # Load the tracks details
    dataset = pd.read_csv(f'../dataset/preprocessed/lastfm_umap24_user_study/lastfm_umap24_user_study.item_details', dtype=str)
    
    # Start the process
    generate_interactions(tracks, dataset, dataset_item)
    
    # Finish the process
    print(f'Finished checking {len(tracks)} tracks.')
