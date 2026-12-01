import datetime
from typing import List

import pylast
import pandas as pd

from ..utils import convert_delta


class LastFMService:

    def __init__(self, api_key: str, api_secret: str, dataset_name: str):
        
        # Initialize the Last.FM network
        self.network = pylast.LastFMNetwork(
            api_key=api_key,
            api_secret=api_secret
        )
        
        # Enable caching
        self.network.enable_caching()
        
        # Load the track details
        #? The track details file is obtained using the following query on the dump database
        #?  SELECT public.track.id, public.track.name as track_name, public.artist.name as artist_name FROM public.track LEFT JOIN public.artist ON public.track.artist_id = public.artist.id
        self.track_details = pd.read_csv(f'dataset/preprocessed/{dataset_name}/{dataset_name}.item_details', dtype=str)

    def get_tracks_infos(self, tracks_id: List[int]) -> dict:
        
        # Initialize the tracks list
        tracks = []
        
        # Iterate over the tracks
        for track_id in tracks_id:
            
            # Get track name and artist from the track details dataframe
            track = self.track_details[self.track_details['id'] == track_id].iloc[0]
            track_name = track['track_name']
            artist_name = track['artist_name']
            
            # Get the track info from Last.FM API
            track = self.network.get_track(artist_name, track_name)
            
            # Add track to the tracks list
            if track: tracks.append(track)
        
        # Get track details
        try:
            playing_links = self.network.get_track_play_links(tracks)
        except pylast.WSError:
            playing_links = [None for _ in range(len(tracks))]
        
        # Zip the tracks and the playing links
        tracks_with_links = list(zip(tracks, playing_links))
        
        self.network.scrobble(tracks)
        
        # Convert the tracks to a dictionary
        tracks_with_links = [{
            "title": track_with_links[0].get_title(),
            "artist": track_with_links[0].get_artist().get_name() if track_with_links[0].get_artist() else "Unknown Artist",
            "album": track_with_links[0].get_album().get_title() if track_with_links[0].get_album() else "Unknown Album",
            "duration": convert_delta(datetime.timedelta(milliseconds=track_with_links[0].get_duration())) + " minutes",
            "cover": track_with_links[0].get_album().get_cover_image(size=pylast.COVER_LARGE) if track_with_links[0].get_album() else "/music.svg",
            "preview": track_with_links[1]
        } for track_with_links in tracks_with_links]
        
        # Return the tracks with links
        return tracks_with_links
