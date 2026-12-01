import typing
import numpy as np
import Levenshtein as lv
from fuzzy_match import algorithims


def vector_lv(base_str: str, compare_list: typing.List) -> np.ndarray:
    # try:
    a = np.array(list(map(lambda x: lv.ratio(base_str, x if isinstance(x, str) else ""), compare_list)))
    b = np.array(list(map(lambda x: lv.jaro(base_str, x if isinstance(x, str) else ""), compare_list)))
    c = np.array(list(map(lambda x: algorithims.trigram(base_str, x if isinstance(x, str) else "", split_num=3), compare_list)))
    d = np.array(list(map(lambda x: algorithims.trigram(base_str, x if isinstance(x, str) else "", split_num=2), compare_list)))
    # except TypeError:
    #     return np.full(len(compare_list), 1, dtype=int)
    return np.array([a, b, c, d]).mean(axis=0)


def best_match(base_str: str, compare_list: typing.List) -> str:
    return compare_list[np.argmax(vector_lv(base_str, compare_list))]


def best_match_combined(track, author, compare_tracks, compare_authors):
    
    # Get the similarity vectors
    sim_tracks = vector_lv(track, compare_tracks)
    sim_authors = vector_lv(author, compare_authors)
 
    # Get the similarity of the two vectors
    sim = sim_tracks * sim_authors
    
    # Get the index of the highest similarity
    idx = np.argmax(sim)
 
    # Return the best match
    return compare_tracks[idx], compare_authors[idx], idx
