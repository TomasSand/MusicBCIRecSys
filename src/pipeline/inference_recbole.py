import os
import json
import logging
from typing import List
from contextlib import asynccontextmanager

import torch
import uvicorn
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from recbole.config import Config
from recbole.data.dataset.dataset import Dataset
from recbole.data.interaction import Interaction
from recbole.model.abstract_recommender import ContextRecommender
from recbole.utils import get_model
from log_candy import log_error, log_info, log_result
from dotenv import load_dotenv

from ..service.spotify import SpotifyService
from ..service.bci import BCIService
from ..service.sqlite_db import SQLiteDBService
from ..dataset import build_dataset


load_dotenv()

SPOTIFY_CLIENT_ID     = os.getenv("SPOTIFY_CLIENT_ID")
SPOTIFY_CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET")


def _get_model_and_history(model_name: str, config_file: str, dataset_name: str, history: Dataset = None, history_last: Dataset = None) -> ContextRecommender:
    """
    Load the model and the last interaction history for the model.

    Args:
        model_name (str): Model name to be loaded from the checkpoint
        config_file (str): Path to the configuration file
        dataset_name (str): Name of the dataset
        history (Dataset): Dataset object representing the interaction history [optional]
        history_last (Dataset): Dataset object representing the last interaction history [optional]

    Returns:
        ContextRecommender, Interaction: The model and the last interaction history
    """
    
    # Load the configuration file
    config = Config(
        model=model_name,
        dataset=dataset_name,
        config_file_list=[config_file],
    )
    
    # Get device
    device = config["device"]
    
    # Create the dataset object if it does not exist
    if history is None:
        
        # Build the dataset
        train_dataloader, _, _, history_last = build_dataset(config)
        
        # Set the history to the dataset of the train dataloader
        history = train_dataloader.dataset
    
    # Load the model
    model = get_model(config["model"])
    
    # Initialize the model
    model = model(config, history).to(device)
    
    # Load the model's checkpoint
    checkpoint = torch.load(f"checkpoints/{dataset_name}/{model_name}.pth", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    
    # Set model in eval mode
    model.eval()
    
    # Return the model and the last interaction history
    return model, history, history_last


def simulate(models: List[str], config_file: str, inference_batch_size: int, dataset_name: str, history: Dataset = None, history_last: Dataset = None) -> None:
    """
    Evaluate the models using simulated data by leveraging the interaction history.
    We treat the training set of interactions as the complete history for each user
    and apply a leave-one-out strategy to isolate the last interaction for each user.
    This allows us to use the full interaction history, alongside with the last interaction,
    to simulate the user's next interaction. To simulate the BCI's recovered features (VA)
    we extract these features from the current interaction and perform the inference.

    Args:
        models (List[str]): List of models to be evaluated
        config_file (str): The path to the RecBole configuration file to be used
        dataset_name (str): The name of the dataset
        history (Dataset): The dataset object representing the interaction history [optional]
        history_last (Dataset): The dataset object representing the last interaction history [optional]
    """
    
    # Filters out all the models that not exist
    models = [model for model in models if os.path.exists(f"checkpoints/{dataset_name}/{model}.pth")]
    
    # If no models exist, skip the simulation
    if len(models) == 0:
        log_error("No models exist. Skipping the simulation stage...\n")
        return
    
    # Iterate over the models to simulate them
    for idx, model_name in enumerate(models):
        
        # Log
        log_info(f"Simulating the {model_name} model ({idx + 1}/{len(models)})")
        
        # Prepare the recommendation list
        recommendations = pd.DataFrame(columns=["user_id", "track_id", "score"])
        
        # Load model and last history interactions
        model, history, history_last = _get_model_and_history(model_name, config_file, dataset_name, history, history_last)
        
        # From the last interactions, extract the users and the VA features
        simulated_users = pd.DataFrame([
            [
                history_last[i].user_id.item(),
                history_last[i].track_id.item(),
                history_last[i].v[0].item(),
                history_last[i].a[0].item(),
                history_last[i].d[0].item(),
                history_last[i].stsc[0].item()
            ] for i in range(len(history_last))
        ], columns=["user_id", "track_id", "v", "a", "d", "stsc"])
        
        # Perform the inference using the simulated data
        with torch.no_grad():
            tot = len(simulated_users)
            for i in range(0, tot, inference_batch_size):
                
                # Get the simulated users
                simulated_users_batch = simulated_users.iloc[i:i+inference_batch_size]
                
                # Get the Top-K recommendations
                topk_items, topk_scores = topk_recommendation(
                    model=model,
                    history=history,
                    contextualized_users=simulated_users_batch,
                    needs_tokenization=False,
                    topk=20,
                )
                
                # For each user in the batch
                for idx, user_id in enumerate(simulated_users_batch["user_id"]):
                    
                    # Log the recommendations
                    log_result(f"({i + idx}/{tot}) Recommendation list for user {user_id}: {' '.join(topk_items[idx])}")
                    
                    # For each recommendation
                    for external_track_id, score in zip(topk_items[idx], topk_scores[idx]):
                        
                        # Convert the user_id in external ID
                        external_user_id = history.id2token(history.uid_field, user_id)
                        
                        # Append the recommendations to the list
                        recommendations.loc[len(recommendations)] = [external_user_id, external_track_id, score]
                        
        # Ensure the output directory exists
        os.makedirs(f"output/{dataset_name}", exist_ok=True)
        
        # Save the recommendations
        recommendations.to_csv(f"output/simulation/{dataset_name}/{model_name}.csv", index=False)


def topk_recommendation(model: ContextRecommender, history: Dataset, contextualized_users: pd.DataFrame, needs_tokenization: bool, topk: int = 20) -> List[List[str]]:
    """
    Perform the Top-K recommendation for the contextualized users using the model.
    Inspired by https://github.com/RUCAIBox/RecBole/blob/master/recbole/utils/case_study.py
    #! The algorithm sets the score to -inf to the items of the history and the [pad] items (col 0) to exclude them from the topk.
    #! This is not implemented in this method.

    Args:
        model (ContextRecommender): The model to be used for the recommendation.
        history (Dataset): The dataset containing the interaction history.
        contextualized_users (pd.DataFrame): The contextualized users to be recommended.
        device (torch.device): The device to be used for the inference.
        topk (int, optional): The number of items to be recommended. Defaults to 10.

    Returns:
        List[List[str]]: The top-K recommendations for each contextualized users.
    """
    
    # Get the device
    device = model.device
    
    # Get the user_id and item_id fields
    uid_field = history.uid_field
    iid_field = history.iid_field
    
    # Convert the user ids to the dataset's internal ids, if the tokenization is needed
    if needs_tokenization:
        uid_series = history.token2id(uid_field, [str(user_id) for user_id in contextualized_users["user_id"]])
    else:
        uid_series = contextualized_users["user_id"].tolist()
    
    # Convert the uid_series to a tensor
    uid_series = torch.tensor(uid_series, device=device)
    
    # Create the interaction
    interaction = Interaction({
        uid_field: uid_series,
        "v": torch.tensor([[v, 1] for v in contextualized_users["v"].tolist()], device=device),
        "a": torch.tensor([[a, 1] for a in contextualized_users["a"].tolist()], device=device),
        "d": torch.tensor([[d, 1] for d in contextualized_users["d"].tolist()], device=device),
        "stsc": torch.tensor([[stsc, 1] for stsc in contextualized_users["stsc"].tolist()], device=device),
    })
    
    # Repeat the interaction for all items
    interaction = interaction.repeat_interleave(history.item_num)
    interaction.update(
        history.get_item_feature().to(device).repeat(len(uid_series))
    )
    
    # Perform the inference
    scores = model.predict(interaction)
    scores = scores.view(-1, history.item_num)
    
    # Get the top-K recommendations
    topk = torch.topk(scores, topk)
    
    # Get the top-K scores
    topk_scores = topk.values.tolist()
    
    # Get item corresponding to the top-K recommendations
    topk_items = history.id2token(iid_field, topk.indices.tolist())
    
    # Return the top-K recommendations
    return topk_items, topk_scores


def serve(models: List[str], config_file: str, dataset_name: str, history: Dataset = None, history_last: Dataset = None, regenerate_tracks_db: bool = False, port: int = 8000) -> None:
    """
    Serve the models using a FastAPI app that exposes a WebSocket API.

    Args:
        models (List[str]): List of models to be served
        config_file (str): The path to the RecBole configuration file to be used
        dataset_name (str): The name of the dataset
        history (Dataset, optional): The dataset object representing the interaction history. Defaults to None.
        history_last (Dataset, optional): The dataset object representing the last interaction history. Defaults to None.
        regenerate_tracks_db (bool, optional): Whether to regenerate the tracks database. Defaults to False.
        port (int, optional): The port to be used for the API. Defaults to 8000.
    """
    
    # Init the music service
    music_service = SpotifyService(SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, dataset_name)
    
    # Init the BCI service
    bci_service = BCIService(low_freq=1, high_freq=30)
    
    # Create the SQLiteDB instance
    sqlite_db_service = SQLiteDBService()
    
    # Dictionary to store the ML models
    recsys_models = {}
    
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal sqlite_db_service
        
        # Load the models
        for model_name in models:
            nonlocal history, history_last
            model, history, history_last = _get_model_and_history(model_name, config_file, dataset_name, history, history_last)
            recsys_models[model_name] = model
        
        # Connect to the SQLite tracks database
        sqlite_db_service.connect(regenerate=regenerate_tracks_db)
        
        # Serve the models
        yield
        
        # Close the connection
        sqlite_db_service.close()
        
        # Clean up the models and release the resources
        recsys_models.clear()
    
    
    # Create the FastAPI app
    app = FastAPI(lifespan=lifespan)
    
    
    # List models available
    @app.get("/api/models")
    async def get_models():
        return list(recsys_models.keys())
    
    
    # Search tracks endpoint
    @app.get("/api/search")
    async def search_tracks(query: str, limit: int = 100):
        """Search tracks by track name or artist name in the SQLite database."""
        
        # Split the query into terms
        terms = query.split()
        if not terms:
            return []
        
        # Search tracks in the database
        results = sqlite_db_service.search_tracks(terms, limit)
        
        # Format results as a list of dictionaries
        tracks = [
            {
                "id": row[0],
                "track_name": row[1],
                "artist_name": row[2]
            }
            for row in results
        ]
        
        # Return the search results
        return tracks
    
    
    # Get recommendations
    @app.get("/api/recommendations")
    async def get_recommendations(user_id: str, v: float, a: float, d: float, model: str):
        
        # Create a dataframe with the user's data
        user_data = pd.DataFrame([{
            "user_id": user_id,
            "v": v,
            "a": a,
            "d": d,
            "stsc": 0
        }])
        
        # Convert to correct data types
        user_data["user_id"] = user_data["user_id"].astype(str)
        user_data["v"] = pd.to_numeric(user_data["v"])
        user_data["a"] = pd.to_numeric(user_data["a"])
        user_data["d"] = pd.to_numeric(user_data["d"])
        user_data["stsc"] = pd.to_numeric(user_data["stsc"])
        
        # Fill the NaN values of stsc with 0
        user_data = user_data.fillna(0)
        
        # Perform the inference
        recommendations, _ = topk_recommendation(
            model=recsys_models[model],
            history=history,
            contextualized_users=user_data,
            needs_tokenization=True,
            topk=20,
        )
        
        # Skip the "[PAD]" items
        recommendations = [item for user_rec in recommendations for item in user_rec if item != "[PAD]"]
        
        # Remap the recommendations to the expected format
        recommendations = music_service.get_tracks_infos(recommendations)
        
        # Return the recommendations
        return recommendations
    
    # WebSocket endpoint for EEG quality check
    @app.websocket("/quality")
    async def websocket_endpoint(websocket: WebSocket):
        
        # Accept the WebSocket connection
        await websocket.accept()
        
        # Receive the messages from the WebSocket
        try:
            while True:
                
                # Get the message from the WebSocket
                data = await websocket.receive_text()
                
                # Parse the message
                data = json.loads(data)
                
                # Get the action
                action = data["action"]
                
                # Switch the action
                if action == "reset":
                    
                    # Reset the EEG data
                    bci_service.reset()
                    
                elif action == "eeg":
                    
                    # Get the data
                    TP9, AF7, AF8, TP10 = data["data"]["TP9"], data["data"]["AF7"], data["data"]["AF8"], data["data"]["TP10"]
                    
                    # Perform the EEG quality check
                    quality, bad_channels = bci_service.quality_check(TP9, AF7, AF8, TP10)
                    
                    # Send the quality check result to the client
                    await websocket.send_json({
                        "quality": quality.value,
                        "badChannels": bad_channels,
                    })
                
                else:
                    logging.error(f"Unknown action: {action}")
                
        except WebSocketDisconnect:
            logging.info("WebSocket connection closed.")
        except Exception as e:
            logging.error(f"Unexpected error: {e}")
            await websocket.close()
    
    # WebSocket endpoint for the VAD features
    @app.websocket("/vad")
    async def websocket_endpoint(websocket: WebSocket):
        
        # Accept the WebSocket connection
        await websocket.accept()
        
        # Receive the messages from the WebSocket
        try:
            while True:
                
                # Get the message from the WebSocket
                data = await websocket.receive_text()
                
                # Parse the message
                data = json.loads(data)
                
                # Get the action
                action = data["action"]
                
                # Switch the action
                if action == "reset":
                    
                    # Reset the EEG data
                    bci_service.reset()
                
                elif action == "eeg":
                    
                    # Get the data
                    TP9, AF7, AF8, TP10 = data["data"]["TP9"], data["data"]["AF7"], data["data"]["AF8"], data["data"]["TP10"]
                    
                    # Process the EEG data and extract the VAD features
                    v, a, d = bci_service.process_signals(TP9, AF7, AF8, TP10)
                    
                    # Send the VAD features to the client if they are valid
                    if v is not None and a is not None and d is not None:
                        await websocket.send_json({
                            "v": v,
                            "a": a,
                            "d": d,
                        })
                
                else:
                    logging.error(f"Unknown action: {action}")
                
        except WebSocketDisconnect:
            logging.info("WebSocket connection closed.")
        except Exception as e:
            logging.error(f"Unexpected error: {e}")
            await websocket.close()
    
    # Serve static files
    app.mount("/", StaticFiles(directory="public", html=True), name="public")
    
    # Run the FastAPI app
    uvicorn.run(app, host="0.0.0.0", port=port)
