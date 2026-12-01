import os
import sys
import json
import time
import logging
from contextlib import asynccontextmanager

import torch
import uvicorn
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from log_candy import log_error, log_info, log_debug
from dotenv import load_dotenv

from ..service.spotify import SpotifyService
from ..service.bci import BCIService
from ..service.sqlite_db import SQLiteDBService

from warprec.data.splitting import Splitter
from warprec.data.reader import LocalReader
from warprec.data.dataset import Dataset as WarpRecDataset
from warprec.utils.config import load_train_configuration


load_dotenv()

SPOTIFY_CLIENT_ID     = os.getenv("SPOTIFY_CLIENT_ID")
SPOTIFY_CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET")
SSL_KEYFILE           = os.getenv("SSL_KEYFILE")
SSL_CERTFILE          = os.getenv("SSL_CERTFILE")


def serve_warprec(warprec_config_file: str, dataset_name: str, regenerate_tracks_db: bool = False, port: int = 8000) -> None:
    """
    Serve the WarpRec NeuContextAttn model using a FastAPI app that exposes a WebSocket API.

    Args:
        warprec_config_file (str): The path to the WarpRec configuration file
        dataset_name (str): The name of the dataset
        regenerate_tracks_db (bool, optional): Whether to regenerate the tracks database. Defaults to False.
        port (int, optional): The port to be used for the API. Defaults to 8000.
    """
    
    # Validate config file
    if warprec_config_file is None:
        log_error("WarpRec configuration file not specified. Use --warprec_config option.")
        return
    
    # Import WarpRec model
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'warprec'))
    from custom_models.neucontext.attn.models import NeuContextAttn
    
    # Init the music service
    music_service = SpotifyService(SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, dataset_name)
    
    # Init the BCI service
    bci_service = BCIService(low_freq=1, high_freq=30)
    
    # Create the SQLiteDB instance
    sqlite_db_service = SQLiteDBService()
    
    # Store the WarpRec model and dataset
    warprec_model = None
    warprec_dataset = None
    umap_i = None
    imap_i = None
    umap = None
    imap = None
    items_details = None
    
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal warprec_model, warprec_dataset, umap_i, imap_i, umap, imap, items_details
        
        # Load WarpRec configuration and data
        log_info("Loading WarpRec model and dataset...")
        config = load_train_configuration(warprec_config_file)
        reader = LocalReader(config=config)
        data = reader.read()
        side_data = reader.read_side_information()
        side_data = side_data.dropna()
        
        # Split data
        splitter = Splitter(config)
        train_data, val_data, test_data = splitter.split_transaction(data)
        warprec_dataset = WarpRecDataset(train_data, test_data, side_data)
        
        # Initialize the model
        warprec_model = NeuContextAttn(
            params={
                "embedding_size": 32,
                "token_size": 16,
                "item_window_size": 10,
                "num_heads": 16,
                "dim_feedforward": 1024,
                "dropout": 0.1,
                "influence_items": True,
                "batch_size": 4096,
                "weight_decay": 0,
                "epochs": 300,
                "learning_rate": 0.0001,
            },
            interactions=warprec_dataset.train_set,
            device="cuda" if torch.cuda.is_available() else "cpu",
            info=warprec_dataset.info()
        )
        
        # Load checkpoint
        checkpoint_path = f"checkpoints/serialized/NeuContextAttn-10-neg10000.pt"
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            warprec_model.load_state_dict(checkpoint["model_state"])
            warprec_model.eval()
            log_info("WarpRec model loaded successfully")
        else:
            log_error(f"Checkpoint not found: {checkpoint_path}")
        
        # Get mappings
        umap_i, imap_i = warprec_dataset.get_inverse_mappings()
        umap, imap = warprec_dataset.get_mappings()
        
        # Load item details
        items_details = pd.read_csv(f"{dataset_name}.item_details_gemini-2.5-flash-lite-avg.csv")
        
        # Connect to the SQLite tracks database
        sqlite_db_service.connect(regenerate=regenerate_tracks_db)
        
        # Initialize default recommendation model if not exists
        if not sqlite_db_service.get_rec_model_by_name("NeuContextAttn"):
            sqlite_db_service.create_rec_model("NeuContextAttn")
        
        yield
        
        # Close the connection
        sqlite_db_service.close()
        
        # Clean up
        warprec_model = None
        warprec_dataset = None
    
    # Create the FastAPI app
    app = FastAPI(lifespan=lifespan)
    
    # ==================== User Management Endpoints ====================
    
    @app.get("/api/users")
    async def get_all_users():
        """Get all users."""
        users = sqlite_db_service.get_all_users()
        return users
    
    @app.get("/api/users/{user_id}")
    async def get_user(user_id: str):
        """Get user by ID with their track history."""
        user = sqlite_db_service.get_user_by_id(user_id)
        if not user:
            return JSONResponse(status_code=404, content={"error": "User not found"})
        
        # Add track history to response
        history = sqlite_db_service.get_user_history(user_id)
        user["history"] = history if history else []
        
        return user
    
    @app.post("/api/users")
    async def create_user(user_data: dict):
        """Create a new user."""
        user_id = user_data.get("id")
        name = user_data.get("name")
        
        if not user_id or not name:
            return JSONResponse(status_code=400, content={"error": "user_id and name are required"})
        
        # Check if user already exists
        existing_user = sqlite_db_service.get_user_by_name(name)
        if existing_user:
            return JSONResponse(status_code=409, content={"error": "User already exists", "user": existing_user})
        
        success = sqlite_db_service.create_user(user_id, name)
        if success:
            return {"id": user_id, "name": name}
        return JSONResponse(status_code=500, content={"error": "Failed to create user"})
    
    @app.put("/api/users/{user_id}")
    async def update_user(user_id: str, user_data: dict):
        """Update user name."""
        new_name = user_data.get("name")
        if not new_name:
            return JSONResponse(status_code=400, content={"error": "name is required"})
        
        success = sqlite_db_service.update_user_name(user_id, new_name)
        if success:
            return {"id": user_id, "name": new_name}
        return JSONResponse(status_code=404, content={"error": "User not found"})
    
    @app.delete("/api/users/{user_id}")
    async def delete_user(user_id: str):
        """Delete a user and their history."""
        success = sqlite_db_service.delete_user(user_id)
        if success:
            return {"message": "User deleted successfully"}
        return JSONResponse(status_code=404, content={"error": "User not found"})
    
    # ==================== User History Endpoints ====================
    
    @app.get("/api/users/{user_id}/history")
    async def get_user_history(user_id: str):
        """Get user's track history."""
        history = sqlite_db_service.get_user_history(user_id)
        if history is None:
            return JSONResponse(status_code=404, content={"error": "User history not found"})
        return {"user_id": user_id, "track_ids": history}
    
    @app.put("/api/users/{user_id}/history")
    async def update_user_history(user_id: str, data: dict):
        """Update user's track history."""
        track_ids = data.get("track_ids", [])
        success = sqlite_db_service.update_user_history(user_id, track_ids)
        if success:
            return {"message": "User history updated successfully"}
        return JSONResponse(status_code=500, content={"error": "Failed to update user history"})
    
    # ==================== Experiment Management Endpoints ====================
    
    @app.get("/api/experiments/user/{user_id}")
    async def get_user_experiments(user_id: str):
        """Get all experiments for a user."""
        experiments = sqlite_db_service.get_experiments_by_user(user_id)
        return experiments
    
    @app.get("/api/experiments/user/{user_id}/latest")
    async def get_latest_user_experiment(user_id: str):
        """Get the latest experiment for a user."""
        experiment = sqlite_db_service.get_latest_experiment_by_user(user_id)
        if not experiment:
            return JSONResponse(status_code=404, content={"error": "No experiments found"})
        return experiment
    
    @app.post("/api/experiments")
    async def create_experiment(experiment_data: dict):
        """Create a new experiment."""
        user_id = experiment_data.get("user_id")
        model_name = experiment_data.get("model_name", "NeuContextAttn")
        history = experiment_data.get("history", [])
        
        if not user_id or not history:
            return JSONResponse(status_code=400, content={"error": "user_id and history are required"})
        
        # Get model ID
        model = sqlite_db_service.get_rec_model_by_name(model_name)
        if not model:
            return JSONResponse(status_code=404, content={"error": "Model not found"})
        
        experiment_id = sqlite_db_service.create_experiment(user_id, model["id"], history)
        if experiment_id:
            return {"id": experiment_id, "user_id": user_id, "model_id": model["id"], "history": history}
        return JSONResponse(status_code=500, content={"error": "Failed to create experiment"})
    
    @app.put("/api/experiments/{experiment_id}/recommendations")
    async def update_experiment_recommendations(experiment_id: int, data: dict):
        """Update experiment recommendations."""
        recommendations = data.get("recommendations", [])
        success = sqlite_db_service.update_experiment_recommendations(experiment_id, recommendations)
        if success:
            return {"message": "Recommendations updated successfully"}
        return JSONResponse(status_code=404, content={"error": "Experiment not found"})
    
    @app.put("/api/experiments/{experiment_id}/history")
    async def update_experiment_history(experiment_id: int, data: dict):
        """Update experiment history."""
        history = data.get("history", [])
        success = sqlite_db_service.update_experiment_history(experiment_id, history)
        if success:
            return {"message": "History updated successfully"}
        return JSONResponse(status_code=404, content={"error": "Experiment not found"})
    
    @app.put("/api/experiments/{experiment_id}/feedbacks")
    async def update_experiment_feedbacks(experiment_id: int, data: dict):
        """Update experiment feedbacks."""
        feedbacks = data.get("feedbacks", [])
        success = sqlite_db_service.update_experiment_feedbacks(experiment_id, feedbacks)
        if success:
            return {"message": "Feedbacks updated successfully"}
        return JSONResponse(status_code=404, content={"error": "Experiment not found"})
    
    # List models available
    @app.get("/api/models")
    async def get_models():
        models = sqlite_db_service.get_all_rec_models()
        return [model["name"] for model in models]
    
    # Search tracks endpoint
    @app.get("/api/search")
    async def search_tracks(query: str, limit: int = 100):
        """Search tracks by track name or artist name in the SQLite database."""
        terms = query.split()
        if not terms:
            return []
        
        results = sqlite_db_service.search_tracks(terms, limit)
        tracks = [
            {
                "id": row["id"],
                "track_name": row["track_name"],
                "artist_name": row["artist_name"]
            }
            for row in results
        ]
        
        # Filter tracks that are not in the WarpRec imap keys
        tracks = [track for track in tracks if int(track["id"]) in imap]
        
        return tracks
    
    # Batch get tracks by IDs endpoint
    @app.post("/api/tracks/batch")
    async def get_tracks_batch(request: dict):
        """Get multiple tracks by IDs in a single request."""
        track_ids = request.get("ids", [])
        if not track_ids:
            return []
        
        # Convert to strings and filter valid IDs
        track_ids = [str(tid) for tid in track_ids]
        results = sqlite_db_service.get_tracks_by_ids(track_ids)
        
        tracks = [
            {
                "id": row["id"],
                "track_name": row["track_name"],
                "artist_name": row["artist_name"]
            }
            for row in results
        ]
        
        # Filter tracks that are not in the WarpRec imap keys
        tracks = [track for track in tracks if int(track["id"]) in imap]
        
        return tracks
    
    # New endpoint to get Spotify IDs from DB track IDs
    @app.post("/api/tracks/spotify-ids")
    async def get_spotify_ids(request: dict):
        """Get Spotify IDs for a list of database track IDs."""
        track_ids = request.get("ids", [])
        if not track_ids:
            return JSONResponse(status_code=400, content={"error": "ids parameter is required"})
        
        # Convert to integers
        try:
            track_ids = [int(tid) for tid in track_ids]
        except (ValueError, TypeError):
            return JSONResponse(status_code=400, content={"error": "Invalid track ID format"})
        
        # Get Spotify IDs
        results = music_service.get_spotify_ids_from_track_ids(track_ids)
        
        return results
    
    # Get recommendations
    @app.get("/api/recommendations")
    async def get_recommendations(experiment_id: int, item_history: str, k: int = 20, max_k: int = 200) -> list:
        """
        Get recommendations for a user based on their item history.
        
        Args:
            experiment_id: Experiment identifier to store recommendations
            item_history: Comma-separated list of item IDs
            k: Number of recommendations to return
            max_k: Maximum number of candidates to consider
        """
        nonlocal items_details
        
        # Parse item history
        item_list = [int(item_id.strip()) for item_id in item_history.split(',') if item_id.strip()]
        
        if not item_list:
            return {"error": "No item history provided"}
        
        # Verify experiment exists
        experiment = sqlite_db_service.get_experiment_by_id(experiment_id)
        if not experiment:
            return JSONResponse(status_code=404, content={"error": "Experiment not found"})
        
        # Add user to history
        user_internal_id = warprec_model.add_to_history(item_list)
        
        # Generate recommendations
        user_indices = torch.tensor([user_internal_id])
        predictions = warprec_model.predict_full(
            train_batch=None,
            user_indices=user_indices,
        )
        
        start_time = time.time()
        
        #! OVERRIDE
        top_k_scores, top_k_items = torch.topk(predictions, max_k, dim=1)
        
        # Map back to original IDs
        item_labels = [imap_i[idx.item()] for idx in top_k_items.flatten()]
        scores = top_k_scores.flatten().tolist()
        
        # Filter out items in history
        recommendations = [
            {"item_id": item_id, "score": score}
            for item_id, score in zip(item_labels, scores)
            if item_id not in item_list
        ]
        
        log_debug(f"Generated {len(recommendations)} recommendations in {time.time() - start_time:.2f} seconds")
        start_time = time.time()
        
        # Get user history details
        user_history = items_details[items_details["id"].isin([int(_) for _ in item_history.split(",")])]

        # compute mean and std of v and a
        v_mean = user_history['v'].mean()
        v_std = user_history['v'].std()
        a_mean = user_history['a'].mean()
        a_std = user_history['a'].std()
        
        # compute estimated min and max of v and a
        estimated_v_min = v_mean - 1.5 * v_std
        estimated_v_max = v_mean + 1.5 * v_std
        estimated_a_min = a_mean - 1.5 * a_std
        estimated_a_max = a_mean + 1.5 * a_std
        
        # Define controlled ranges
        controlled_v_min = 0.5
        controlled_v_max = 0.99
        controlled_a_min = 0.5
        controlled_a_max = 0.99
        
        log_debug(f"Filtering user history time: {time.time() - start_time:.2f} seconds")
        start_time = time.time()

        local_items_details = items_details[(estimated_v_min <= items_details["v"]) & (items_details["v"] <= estimated_v_max) & (estimated_a_min <= items_details["a"]) & (items_details["a"] <= estimated_a_max)]

        # recommendations = [rec for rec in recommendations if int(rec["item_id"]) in items_details["id"].values ]

        id_basket = local_items_details["id"].values

        recommendations = list(filter(lambda rec: int(rec["item_id"]) in id_basket, recommendations))

        # def filtering(rec):
        #     v, a = items_details[items_details["id"] == rec["item_id"]].iloc[0][["v","a"]]
        #     if not v or not a:
        #         return False
        #     return (estimated_v_min <= v <= estimated_v_max) and (estimated_a_min <= a <= estimated_a_max)
        
        # # filtering = lambda rec: rec if (estimated_v_min <= items_details[items_details["id"] == rec["item_id"]].iloc[0].get("v", None) <= estimated_v_max) and (estimated_a_min <= items_details[items_details["id"] == rec["item_id"]].iloc[0].get("a", None) <= estimated_a_max) else False
        # # Apply filtering
        # recommendations = list(filter(filtering, recommendations))
        
        # # Filter recommendations based on estimated and controlled ranges
        # filtered_recommendations = []
        # for rec in recommendations:
        #     item_info = items_details[items_details["id"] == rec["item_id"]]
        #     if not item_info.empty:
        #         v = item_info.iloc[0].get("v", None)
        #         a = item_info.iloc[0].get("a", None)
        #         v_in_est_range = (estimated_v_min <= v <= estimated_v_max) if v is not None else False
        #         a_in_est_range = (estimated_a_min <= a <= estimated_a_max) if a is not None else False
        #         if v_in_est_range and a_in_est_range:
        #             filtered_recommendations.append(rec)
        
        log_debug(f"Filtering recommendations time: {time.time() - start_time:.2f} seconds")
        start_time = time.time()
        
        # recommendations = filtered_recommendations
        
        # Save recommendations DB track IDs to experiment
        recommendation_ids = [str(rec.get("item_id")) for rec in recommendations if rec.get("item_id")]
        sqlite_db_service.update_experiment_recommendations(experiment_id, recommendation_ids)
        
        # Initialize feedbacks with -2 (no feedback yet) for all recommendations
        initial_feedbacks = [-2] * len(recommendation_ids)
        sqlite_db_service.update_experiment_feedbacks(experiment_id, initial_feedbacks)
        
        # Add item details
        for rec in recommendations:
            item_info = local_items_details[local_items_details["id"] == rec["item_id"]]
            if not item_info.empty:
                rec["track_name"] = item_info.iloc[0].get("track_name", "Unknown")
                rec["artist_name"] = item_info.iloc[0].get("artist_name", "Unknown")
        
        # Return only the item IDs for Spotify lookup
        # recommendations = [int(item['item_id']) for item in recommendations]
        
        # Add Spotify info
        recommendations = music_service.get_tracks_infos_by_track_and_artist_name(recommendations[:k])
        
        return recommendations
    
    # WebSocket endpoint for EEG quality check
    @app.websocket("/quality")
    async def websocket_quality(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                data = await websocket.receive_text()
                data = json.loads(data)
                action = data["action"]
                
                if action == "reset":
                    bci_service.reset()
                elif action == "eeg":
                    TP9, AF7, AF8, TP10 = data["data"]["TP9"], data["data"]["AF7"], data["data"]["AF8"], data["data"]["TP10"]
                    quality, bad_channels = bci_service.quality_check(TP9, AF7, AF8, TP10)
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
    
    # WebSocket endpoint for VAD features
    @app.websocket("/vad")
    async def websocket_vad(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                data = await websocket.receive_text()
                data = json.loads(data)
                action = data["action"]
                
                if action == "reset":
                    bci_service.reset()
                elif action == "eeg":
                    TP9, AF7, AF8, TP10 = data["data"]["TP9"], data["data"]["AF7"], data["data"]["AF8"], data["data"]["TP10"]
                    v, a, d = bci_service.process_signals(TP9, AF7, AF8, TP10)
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
    log_info(f"Starting WarpRec API server on port {port}...")
    if SSL_KEYFILE and SSL_CERTFILE:
        log_info("HTTPS enabled.")
        uvicorn.run(app, host="0.0.0.0", port=port, ssl_keyfile=SSL_KEYFILE, ssl_certfile=SSL_CERTFILE)
    else:
        log_info("HTTPS not enabled. Running on HTTP.")
        uvicorn.run(app, host="0.0.0.0", port=port)
