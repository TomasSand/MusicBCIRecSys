import os
from logging import getLogger

import pandas as pd
from recbole.config import Config
from recbole.data.dataset.dataset import Dataset
from recbole.data.utils import _create_sampler
from recbole.utils import init_seed
from recbole.data import (
    create_dataset,
    data_preparation,
    get_dataloader
)


def build_dataset(config: Config):
    """
    Build the dataset for training and validation.

    Args:
        config (Config): The RecBole configuration object
        
    Returns:
        Tuple[DataLoader, DataLoader, DataLoader, Dataset]: The training, validation, and test dataloaders and the last interaction per user dataset.
    """

    # Init the seed for reproducibility
    init_seed(config["seed"], config["reproducibility"])
    
    # Initialize the logger
    logger = getLogger()
    logger.info(config)
    
    # Create the dataset
    full_dataset: Dataset = create_dataset(config)
    logger.info(full_dataset)
    
    # Dataset splitting
    train_dataloader, valid_dataloader, test_dataloader = data_preparation(config, full_dataset)
    
    # Perform the leave one out strategy grouping by the user
    history, history_empty, history_last = train_dataloader.dataset.leave_one_out("user_id", "test_only")
    
    # Replace the training dataset with the history
    #! Cannot replace directly the dataset in the dataloader
    #! train_dataloader.dataset = history # Forbidden by the framework
    
    #! Otherwise, create a new dataloader with the history dataset
    train_dataloader = get_history_dataloader(config, train_dataloader.dataset, history, history_empty, history_last)
    
    # Return the dataset
    return train_dataloader, valid_dataloader, test_dataloader, history_last


def get_history_dataloader(config: Config, train_dataset: Dataset, history: Dataset, history_empty: Dataset, history_last: Dataset):
    
    # Get the configuration
    train_neg_sample_args = config["train_neg_sample_args"]
    repeatable = config["repeatable"]
    
    # Create the sampler
    base_sampler = _create_sampler(
        train_dataset,
        [history, history_empty, history_last],
        train_neg_sample_args["distribution"],
        repeatable,
        train_neg_sample_args["alpha"],
    )
    train_sampler = base_sampler.set_phase("train") if base_sampler else None
    
    # Create the dataloader
    history_dataloader = get_dataloader(config, "train")(
        config, history, train_sampler, shuffle=True
    )
    
    # Return the dataloader
    return history_dataloader


def save_dataset(dataloader, file_path: str) -> None:
    
    # Get base path 
    dir_path = os.path.dirname(file_path)
    
    # Ensure path exists
    os.makedirs(dir_path, exist_ok=True)
    
    # Get the dataset
    dataset = dataloader.dataset
    
    # Get user and item fields
    uid_field = dataset.uid_field
    iid_field = dataset.iid_field
    
    # Get a subset of the dataset
    user_ids = dataset.inter_feat.numpy()[uid_field]
    item_ids = dataset.inter_feat.numpy()[iid_field]
    ratings = dataset.inter_feat.numpy()["rating"]
    
    # Create a new the dataset
    df = pd.DataFrame()
    
    # Add the user, item and rating fields
    df[uid_field] = user_ids
    df[iid_field] = item_ids
    df["rating"] = ratings

    # Remap the internal IDs to external IDs
    df[dataset.uid_field] = df[dataset.uid_field].map(lambda x: dataset.id2token(dataset.uid_field, x))
    df[dataset.iid_field] = df[dataset.iid_field].map(lambda x: dataset.id2token(dataset.iid_field, x))

    # Save the dataset to a CSV file
    df.to_csv(file_path, index=False, sep='\t')
