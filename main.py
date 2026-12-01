from typing import Tuple

import click
from log_candy import log_info, log_result

from src.pipeline.models import RecSysModels
from src.pipeline.pipeline_stages import PipelineStages
# from src.pipeline.preprocess import preprocess_dataset
# from src.pipeline.train import train_models
# from src.pipeline.inference_recbole import simulate, serve
from src.pipeline.inference_warprec import serve_warprec
from src.utils import list_enum


@click.command(help='MusicBCIRecSys is a Music Recommender System (RecSys) for Brain-Computer Interfaces (BCIs).', context_settings=dict(max_content_width=120, show_default=True))
@click.option('--stage', '-s', type=click.Choice(list_enum(PipelineStages)), multiple=True, help='The stages to be executed. If not specified, all stages will be executed')
@click.option('--model', '-m', type=click.Choice(list_enum(RecSysModels)), multiple=True, help='The models to be trained. If not specified, all models will be trained')
@click.option('--dataset', '-d', type=str, required=True, help='The name of the dataset to be used')
@click.option('--config_file', '-c', type=click.Path(exists=True), required=True, help='The path to the configuration file to be used', default='config/recbole.yaml')
@click.option('--warprec_config', '-w', type=click.Path(exists=True), help='The path to the WarpRec configuration file')
@click.option('--save', '-S', type=bool, default=True, help='Save the models after training')
@click.option('--inference-batch-size', '-b', type=int, default=4, help='The batch size to be used for inference')
@click.option('--regenerate-tracks-db', is_flag=True, default=False, help='Regenerate the tracks database')
@click.option('--port', '-p', type=int, default=8000, help='The port to be used for the API')
def run_pipeline(stage: Tuple, model: Tuple, dataset: str, config_file: str, warprec_config: str, save: bool, inference_batch_size: int, regenerate_tracks_db: bool, port: int) -> None:
    """
    Pipeline entrypoint for the MusicBCIRecSys project. This function is responsible for running the following pipeline stages:
    1. Preprocess the Last.FM 1b dataset by extracting the Valence (V), Arousal (A), Dominance (D), and Sentiment Score (S) features using the Alejandro's pipeline.
    2. Start the training and the evaluation of different state-of-the-art models using RecBole as the Recommender System (RS) framework.
    3. Test the models on the test dataset.
    4. Serve the models exposing a web page with websockets.

    Args:
        stage (str): The stages to be executed. If not specified, all stages will be executed
        model (str): The models to be trained. If not specified, all models will be trained
        dataset (str): The path to the dataset to be used
        config_file (str): The path to the configuration file to be used
        save (bool): Save the models after training
        inference_batch_size (int): The batch size to be used for inference
        regenerate_tracks_db (bool): Regenerate the tracks database
        port (int): The port to be used for the API
    """
    
    # If no stage is selected, run the whole pipeline
    if stage is None or len(stage) == 0:
        stages = list_enum(PipelineStages)
    else:
        stages = list(stage)
    
    # If no model is selected, run all models
    if model is None or len(model) == 0:
        models = list_enum(RecSysModels)
    else:
        models = list(model)
    
    # Log the configuration
    log_info(f"The pipeline is starting with the following configuration:\n* Stages:\t\t{', '.join(stages)}\n* Models:\t\t{', '.join(models)}\n* Dataset:\t\t{dataset}\n* Config:\t\t{config_file}\n* WarpRec Config:\t{warprec_config or 'Not specified'}\n* Save:\t\t\t{save}\n* Inference Batch Size:\t{inference_batch_size}\n* Regenerate Tracks DB:\t{regenerate_tracks_db}\n* API port:\t\t{port}\n")
    
    # Execute the selected stages
    if PipelineStages.PREPROCESS.value in stages:
        preprocess_dataset(dataset)
    if PipelineStages.TRAIN.value in stages:
        history, history_last = train_models(models, dataset, config_file, save)
    else:
        history, history_last = None, None
    if PipelineStages.SIMULATE.value in stages:
        simulate(models, config_file, inference_batch_size, dataset, history, history_last)
    if PipelineStages.SERVE.value in stages:
        # serve(models, config_file, dataset, history, history_last, regenerate_tracks_db, port)
        pass
    if PipelineStages.SERVE_WARPREC.value in stages:
        serve_warprec(warprec_config, dataset, regenerate_tracks_db, port)
    
    # Log
    log_result("Pipeline execution completed successfully.\n")


if __name__ == '__main__':
    run_pipeline()
