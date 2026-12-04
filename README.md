# MusicBCIRecSys

MusicBCIRecSys is a Music Recommender System (RecSys) designed for Brain-Computer Interfaces (BCIs). This project leverages the RecBole framework to train and evaluate state-of-the-art recommendation models on the Last.FM 1b dataset. The pipeline includes preprocessing the dataset, training models, testing models, and serving the models using a REST API.

## Installation

To set up the environment with all the necessary libraries, follow these steps:

1. **Create the Conda environment using Mamba**:
    ```sh
    mamba env create -f environment.yaml
    ```

2. **Activate the Conda environment**:
    ```sh
    mamba activate MusicBCIRecSys
    ```

## Usage

To start the pipeline, you can run the `main.py` script with the desired stages and models. The available stages are `preprocess`, `train`, `test`, and `serve`. You can specify the stages and models using command-line options.

### Run the entire pipeline

To run the entire pipeline, execute the following command:
```sh
python main.py
```

### Run specific stages

To run specific stages of the pipeline, use the `--stage` option followed by the stage you want to execute. For example, to run only the preprocessing and training stages, use the following command:
```sh
python main.py --stage preprocess --stage train
```

### Specify models

You can specify which models to train using the `--model` option. For example, to train only the `DeepFM` model, use the following command:
```sh
python main.py --model DeepFM
```

### Example command

To run the preprocessing stage and train the `DeepFM` model, use the following command:
```sh
python main.py --stage preprocess --stage train --model DeepFM
```

## Configuration

The configuration for the RecBole framework is specified in the [config/recbole.yaml](config/recbole.yaml) file. You can modify this file to change the dataset path, training parameters, evaluation metrics, and other settings.

## Contributors

- Tommaso Colafiglio

## Citation

If you use this project for your research, please cite our paper:

Roccotelli, S., Aghilar, P., Anelli, V. W., Bellogín, A., Colafiglio, T., Trizio, M., Di Noia, T. **EE-Motion: An EEG-based Web Architecture for Live Affective Music Recommendation**. arXiv:2611.21032, 2026.

https://arxiv.org/abs/2611.21032

```bibtex
@misc{roccotelli2026eemotion,
  title={EE-Motion: An EEG-based Web Architecture for Live Affective Music Recommendation},
  author={Sabino Roccotelli and Potito Aghilar and Vito Walter Anelli and Alejandro Bellogín and Tommaso Colafiglio and Michelantonio Trizio and Tommaso Di Noia},
  year={2026},
  eprint={2611.21032},
  archivePrefix={arXiv},
  primaryClass={cs.IR},
  url={https://arxiv.org/abs/2611.21032}
}
```
