import logging
import datetime
from typing import List

import pandas as pd
from spotipy import Spotify
from spotipy.oauth2 import SpotifyOAuth

from ..utils import convert_delta


class SpotifyService:
    
    def __init__(self, client_id: str, client_secret: str, dataset_name: str):
        
        # Initialize the Spotify client
        self.client = Spotify(
            auth_manager=SpotifyOAuth(
                client_id=client_id,
                client_secret=client_secret,
                redirect_uri="http://localhost:3000",
                scope="user-modify-playback-state"
            )
        )
        
        # Load the track details
        #? The track details file is obtained using the following query on the dump database
        #?  SELECT public.track.id, public.track.name as track_name, public.artist.name as artist_name FROM public.track LEFT JOIN public.artist ON public.track.artist_id = public.artist.id
        # self.track_details = pd.read_csv(f'dataset/preprocessed/{dataset_name}/{dataset_name}.item_details', dtype=str)
        self.track_details = pd.read_csv(f'{dataset_name}.item_details', dtype=str)
    
    def get_tracks_infos(self, tracks_id: List[int]) -> dict:
        
        # Initialize the tracks list
        tracks = []
        
        # Iterate over the tracks
        for track_id in tracks_id:
            
            # Get track name and artist from the track details dataframe
            track = self.track_details[self.track_details['id'] == track_id].iloc[0]
            track_name = track['track_name']
            artist_name = track['artist_name']
            
            # Search for the track on Spotify
            logging.info(f"Searching for track: {track_name} by {artist_name}")
            
            # Find the tracks on Spotify
            searched_tracks = self.client.search(q=f"track:{track_name} artist:{artist_name}", type='track', limit=1)
            
            # Get the first track
            track = searched_tracks['tracks']['items'][0] if searched_tracks['tracks']['items'] else None
            
            # Add track to the tracks list
            if track: tracks.append(track)
        
        # Return the tracks
        return [
            {
                "id": track['id'],
                "title": track['name'],
                "artist": ", ".join([artist['name'] for artist in track['artists']]),
                "album": track['album']['name'],
                "duration": convert_delta(datetime.timedelta(milliseconds=track['duration_ms'])) + " minutes",
                "cover": track['album']['images'][0]['url'] if track['album']['images'] else "/img/music.svg",
                "preview": track['preview_url']
            }
            for track in tracks
        ]


    def get_tracks_infos_by_track_and_artist_name(self, track_list: List[dict]) -> dict:
        
        # Initialize the tracks list
        tracks = []
        
        # Iterate over the tracks
        for track in track_list:
            
            track_id = track['item_id']
            track_name = track['track_name']
            artist_name = track['artist_name']
            
            # Search for the track on Spotify
            logging.info(f"Searching for track: {track_name} by {artist_name}")
            
            # Find the tracks on Spotify
            searched_tracks = self.client.search(q=f"track:{track_name} artist:{artist_name}", type='track', limit=1)
            
            # Get the first track
            track = searched_tracks['tracks']['items'][0] if searched_tracks['tracks']['items'] else None
            
            # Add track to the tracks list
            if track: tracks.append(track)
        
        # Return the tracks
        return [
            {
                "id": track['id'],
                "title": track['name'],
                "artist": ", ".join([artist['name'] for artist in track['artists']]),
                "album": track['album']['name'],
                "duration": convert_delta(datetime.timedelta(milliseconds=track['duration_ms'])) + " minutes",
                "cover": track['album']['images'][0]['url'] if track['album']['images'] else "/img/music.svg",
                "preview": track['preview_url']
            }
            for track in tracks
        ]
    
    def get_spotify_ids_from_track_ids(self, track_ids: List[int]) -> List[dict]:
        """
        Get Spotify IDs for a list of database track IDs.
        
        Args:
            track_ids: List of database track IDs
            
        Returns:
            List of dicts containing db_track_id and spotify_id
        """
        results = []
        
        for track_id in track_ids:
            # Get track name and artist from the track details dataframe
            track = self.track_details[self.track_details['id'] == str(track_id)]
            
            if track.empty:
                logging.warning(f"Track ID {track_id} not found in track details")
                results.append({"db_track_id": track_id, "spotify_id": None})
                continue
            
            track = track.iloc[0]
            track_name = track['track_name']
            artist_name = track['artist_name']
            
         # Search for the track on Spotify
            logging.info(f"Searching Spotify ID for track: {track_name} by {artist_name}")
            
            try:
                searched_tracks = self.client.search(q=f"track:{track_name} artist:{artist_name}", type='track', limit=1)
                spotify_track = searched_tracks['tracks']['items'][0] if searched_tracks['tracks']['items'] else None
                
                if spotify_track:
                    results.append({
                        "db_track_id": track_id,
                        "spotify_id": spotify_track['id']
                    })
                else:
                    logging.warning(f"No Spotify match found for track ID {track_id}")
                    results.append({"db_track_id": track_id, "spotify_id": None})
            except Exception as e:
                logging.error(f"Error searching Spotify for track ID {track_id}: {e}")
                results.append({"db_track_id": track_id, "spotify_id": None})
        
        return results