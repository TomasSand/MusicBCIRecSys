import os
import importlib
from glob import glob
from typing import List
from logging import getLogger

from recbole.config import Config
from recbole.utils import init_logger, get_model, get_trainer, init_seed, set_color
from log_candy import log_info

from ..dataset import build_dataset, save_dataset
from ..utils import get_custom_model_path


def train_models(models: List[str], dataset_name: str, config_file: str, save: bool)-> None:
    """
    Train and validate the models on the dataset using the configuration file provided.

    Args:
        models (List[str]): The models to be trained
        dataset_name (str): The dataset name to be used for training and validation
        config_file (str): The path to the RecBole configuration file to be used
        save (bool): Save the models after training
    """
    
    # Keep track of the training datasets used for simulation and online evaluation
    train_dataset = None
    history_last = None
    
    # Iterate over the models to train them
    for idx, model_name in enumerate(models):
        
        # Log
        log_info(f"Training the {model_name} model ({idx + 1}/{len(models)})")
        
        try:
            
            # Try to get the model from the built-in RecBole models
            model = get_model(model_name)
            
        except ValueError:
            
            # If the model is not found in the built-in RecBole models, try to load it from a custom path
            module_path = get_custom_model_path(config_file, model_name)
            if importlib.util.find_spec(module_path, __name__):
                module = importlib.import_module(module_path)
                model = getattr(module, model_name, None)
            else:
                raise ValueError(f"Model {model_name} not found in RecBole or custom models.")
        
        # Create the RecBole configuration
        config = Config(
            model=model,
            dataset=dataset_name,
            config_file_list=[config_file],
        )
        
        # Get the logger
        logger = getLogger()
        init_logger(config)
        
        # Create the dataset
        train_dataloader, valid_dataloader, test_dataloader, history_last = build_dataset(config)
        
        # Save the datasets
        save_dataset(train_dataloader, "dataset_filtered/train.csv")
        save_dataset(valid_dataloader, "dataset_filtered/valid.csv")
        save_dataset(test_dataloader, "dataset_filtered/test.csv")
        
        # Keep track of the training dataset and the last interaction
        if train_dataset is None:
            train_dataset = train_dataloader.dataset
            history_last = history_last
        
        # Load and initialize the model
        init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
        
        # Initialize the model
        model = model(config, train_dataset).to(config["device"])
        logger.info(model)
        
        # Load the trainer
        trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)
        
        # Train the model
        best_valid_score, best_valid_result = trainer.fit(
            train_dataloader, valid_dataloader, saved=save, show_progress=config["show_progress"]
        )
        
        # Evaluate the model
        test_result = trainer.evaluate(
            test_dataloader, load_best_model=save, show_progress=config["show_progress"]
        )
        
        # Log
        logger.info(set_color("best valid ", "yellow") + f": {best_valid_result}")
        logger.info(set_color("test result", "yellow") + f": {test_result}")
        
        # Rename the saved model and move it to the checkpoints folder
        if save:
            
            # Create the paths if they don't exist
            os.makedirs(os.path.join('checkpoints', dataset_name), exist_ok=True)
            
            os.rename(
                glob(os.path.join(config["checkpoint_dir"], "*.pth"))[0],
                os.path.join('checkpoints', dataset_name, f"{model_name}.pth"),
            )
        
        # Print the results
        logger.info({
            "best_valid_score": best_valid_score,
            "valid_score_bigger": config["valid_metric_bigger"],
            "best_valid_result": best_valid_result,
            "test_result": test_result,
        })
    
    # Log
    log_info("The training stage has finished.\n")
    
    # Return the training datasets and the last interaction
    return train_dataset, history_last
