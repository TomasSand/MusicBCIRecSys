from typing import Any, List

import pandas as pd
from pandas import DataFrame, merge

from warprec.data.dataset.dataset import Dataset
from warprec.utils.callback import WarpRecCallback


class EnrichDatasetWithVAD(WarpRecCallback):

    def on_dataset_creation(
        self,
        main_dataset: Dataset,
        validation_folds: List[Dataset],
        *args: Any,
        **kwargs: Any,
    ):
        """Callback method to be called after dataset creation.

        This method can be overridden in custom callbacks to
        perform actions after the dataset is created.

        Args:
            dataset (Dataset): The dataset that has been created.
            train_set (DataFrame): The training set.
            test_set (Optional[DataFrame]): The test set.
            val_set (Optional[DataFrame]): The validation set.
            *args (Any): Additional positional arguments.
            **kwargs (Any): Additional keyword arguments.
        """
        
        # Load item details
        # items_details = pd.read_csv("datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details")
        items_details = pd.read_csv("datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite.csv")
        
        # Get the user mapping
        user_mapping = main_dataset.info().get("user_mapping", None)

        # Get the item mapping
        item_mapping = main_dataset.info().get("item_mapping", None)
        
        # Map external user IDs to internal IDs
        users_context = calculate_user_feature_means_pandas(
            train_df=main_dataset.train_set._inter_df,
            side_df=main_dataset.side,
            train_track_field='track_id:token',
            side_track_field='track_id:token'
        )
        users_context["internal_user_id:token"] = users_context["user_id:token"].map(user_mapping)

        # Map external item IDs to internal IDs
        items_context = pd.concat([main_dataset.train_set._inter_side, main_dataset.eval_set._inter_side])
        items_context.drop_duplicates(subset=['track_id:token'], inplace=True)
        items_context["internal_track_id:token"] = items_context["track_id:token"].map(item_mapping)
        
        # copy v, a columns from items_details to items_context
        items_context = pd.merge(
            items_context,
            items_details[['id', 'v', 'a']],
            left_on='track_id:token',
            right_on='id',
            how='left'
        )
        
        # Drop old V and A columns
        items_context.drop(['id', 'v:float', 'a:float'], axis=1, inplace=True)
        
        # Rename new V and A columns
        items_context.rename(columns={'v': 'v:float', 'a': 'a:float'}, inplace=True)
        
        # Reorder columns
        items_context = items_context[["internal_track_id:token", "track_id:token", "v:float", "a:float", "d:float", "stsc:float"]]

        # Move the internal track IDs to the front
        users_context = users_context[["internal_user_id:token", "user_id:token", "v:float", "a:float", "d:float"]]
        items_context = items_context[["internal_track_id:token", "track_id:token", "v:float", "a:float", "d:float", "stsc:float"]]

        # Push the user contexts to the dataset stash
        main_dataset.add_to_stash("users_vad", users_context)

        # Push the item contexts to the dataset stash
        main_dataset.add_to_stash("items_vads", items_context)
        
        # Push the item details to the dataset stash
        main_dataset.add_to_stash("items_details", items_details)


def calculate_user_feature_means_pandas(
    train_df: DataFrame,
    side_df: DataFrame,
    train_track_field: str,
    side_track_field: str
) -> DataFrame:
    """
    Aggrega le caratteristiche delle tracce per utente calcolando la media, usando pandas.

    A partire da un DataFrame di interazioni (user_id, track_id) e un DataFrame
    di caratteristiche delle tracce (track_id, v, a, d), questo metodo calcola
    la media delle caratteristiche (v, a, d) per ogni utente.

    Args:
        interactions_df (pd.DataFrame): Un DataFrame con le colonne 'user_id' e 'track_id'.
        tracks_df (pd.DataFrame): Un DataFrame con le colonne 'track_id', 'v', 'a', 'd'.

    Returns:
        pd.DataFrame: Un DataFrame con le colonne 'user_id', 'v', 'a', 'd',
                      dove i valori delle caratteristiche sono la media per quell'utente.
    """
    
    # Merge dataframes on train_track_field
    merged_df = merge(train_df, side_df, left_on=train_track_field, right_on=side_track_field)

    # # 1. Unisce i due DataFrame sulla colonna 'track_id'.
    # #    A ogni interazione (user_id, track_id) vengono associate le caratteristiche (v, a, d).
    # merged_df = pd.merge(interactions_df, tracks_df, on='track_id')

    # # 2. Raggruppa per 'user_id' e calcola la media delle colonne delle caratteristiche.
    # #    Il metodo .mean() calcola automaticamente la media solo per le colonne numeriche.
    user_feature_means = merged_df.groupby('user_id:token')[['v:float', 'a:float', 'd:float']].mean()

    # # 3. groupby() rende 'user_id' l'indice del DataFrame.
    # #    reset_index() lo converte di nuovo in una colonna.
    result_df = user_feature_means.reset_index()

    # # Rinomina le colonne per chiarezza, aggiungendo il suffisso '_mean'
    # result_df.rename(columns={
    #     'v': 'v_mean',
    #     'a': 'a_mean',
    #     'd': 'd_mean'
    # }, inplace=True)


    return result_df