import argparse
from argparse import Namespace
from os.path import join

from pandas import DataFrame

import torch
from warprec.data.reader import LocalReader
from warprec.data.splitting import Splitter
from warprec.data.dataset import Dataset
from warprec.data.filtering import apply_filtering
from warprec.utils.callback import WarpRecCallback
from warprec.utils.config import load_design_configuration, load_callback
from warprec.utils.logger import logger
from warprec.utils.registry import model_registry


def main(args: Namespace):
    """Main function to start the experiment.

    This method will start the inference pipeline.
    """
    logger.msg("Starting inference.")

    # Config parser testing
    config = load_design_configuration(args.config)
    
    # Load custom callback if specified
    callback: WarpRecCallback = load_callback(
        config.general.callback,
        *config.general.callback.args,
        **config.general.callback.kwargs,
    )
    
    # Initialize I/O modules
    reader = LocalReader(config)

    # Dataset loading
    main_dataset: Dataset = None
    train_data: DataFrame = None
    test_data: DataFrame = None
    side_data = None
    user_cluster = None
    item_cluster = None
    if config.reader.loading_strategy == "dataset":
        data = reader.read()
        data = callback.on_data_reading(data)

        # Check for optional filtering
        if config.filtering is not None:
            filters = config.get_filters()
            data = apply_filtering(data, filters)

        # Splitter testing
        if config.splitter:
            splitter = Splitter(config)

            if config.reader.data_type == "transaction":
                train_data, _, test_data = splitter.split_transaction(data)

            else:
                raise ValueError("Data type not yet supported.")

    elif config.reader.loading_strategy == "split":
        if config.reader.data_type == "transaction":
            train_data, _, test_data = reader.read_transaction_split()

        else:
            raise ValueError("Data type not yet supported.")

    # Side information reading
    if config.reader.side:
        side_data = reader.read_side_information()

    # Cluster information reading
    if config.reader.clustering:
        user_cluster, item_cluster = reader.read_cluster_information()

    # Dataset common information
    common_params = {
        "side_data": side_data,
        "user_cluster": user_cluster,
        "item_cluster": item_cluster,
        "batch_size": config.evaluation.batch_size,
        "rating_type": config.reader.rating_type,
        "rating_label": config.reader.labels.rating_label,
        "timestamp_label": config.reader.labels.timestamp_label,
        "cluster_label": config.reader.labels.cluster_label,
        "precision": config.general.precision,
    }

    # Create main dataset
    logger.msg("Creating main dataset")
    main_dataset = Dataset(
        train_data,
        test_data,
        **common_params,
    )
    
    # Callback on dataset creation
    callback.on_dataset_creation(
        main_dataset=main_dataset,
        validation_folds=[],
    )
    
    # Experiment device
    device = config.general.device

    for model_name, params in config.models.items():
        # Restoring model to previous state
        path = params["meta"]["load_from"]
        path = join(path, "serialized", model_name + ".pt")
        checkpoint_data = torch.load(path, weights_only=True)
        model_state = checkpoint_data["model_state"]

        model = model_registry.get(
            name=model_name,
            params=params,
            interactions=main_dataset.train_set,
            device=device,
            seed=42,
            info=main_dataset.info(),
            **main_dataset.get_stash(),
        )
        model.load_state_dict(model_state)
        
        # model.eval()
        # model.user_test(user="potito")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        action="store",
        required=True,
        help="Config file local path",
    )
    args = parser.parse_args()
    main(args)
