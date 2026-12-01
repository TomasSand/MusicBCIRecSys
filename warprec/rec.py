import torch
import pandas as pd
import time
from custom_models.neucontext.attn.models import NeuContextAttn

# from estimate_va import estimate_va_from_dataframe
from warprec.data.splitting import Splitter
from warprec.data.reader import LocalReader
from warprec.data.dataset import Dataset
from warprec.utils.config import load_train_configuration


# Read data from local source
config = load_train_configuration("config/neucontext.yml")
reader = LocalReader(config=config)
data = reader.read()
side_data = reader.read_side_information()
side_data = side_data.dropna()

# Split data into train, validation and test sets
splitter = Splitter(config)
train_data, val_data, test_data = splitter.split_transaction(data)
dataset = Dataset(train_data, test_data, side_data)

# Initialize the model
model = NeuContextAttn(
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
    interactions=dataset.train_set,
    device="cuda" if torch.cuda.is_available() else "cpu",
    info=dataset.info()
)
checkpoint = torch.load("checkpoints/serialized/NeuContextAttn-10.pt")
model.load_state_dict(checkpoint["model_state"])
model.eval()

k = 200  # Top-K items to recommend
umap_i, imap_i = dataset.get_inverse_mappings() # Get mappings to original IDs
umap, imap = dataset.get_mappings() # Get mappings to internal IDs

# #! Tommaso
item_list = [164700, 768579, 768579, 777062, 395184, 449626, 792861, 806575, 346985, 486060, 768579, 101554, 768579, 117470, 768579] #512137
tommaso_internal_id = model.add_to_history(item_list)
umap["Tommaso"] = tommaso_internal_id
umap_i[tommaso_internal_id] = "Tommaso"

# #! Potito
# item_list = [488128, 465511, 694570, 224272, 365394, 506088, 601803, 815485, 194403, 173395, 227933, 788649, 338919, 371712, 775320]
# potito_internal_id = model.add_to_history(item_list)
# umap["Potito"] = potito_internal_id
# umap_i[potito_internal_id] = "Potito"

# #! Marco
# marco_internal_id = model.add_to_history([472374, 161791, 387868, 280553, 238256, 272574, 13973, 542404, 189349, 424913, 496824, 298629, 431708, 40523, 555428])
# umap["Marco"] = marco_internal_id
# umap_i[marco_internal_id] = "Marco"

#! Brunella
# brunella_internal_id = model.add_to_history([3, 108934, 1005, 394929, 103195, 380811, 294404, 162869, 550816, 115391, 4287, 513776, 696665, 606257, 488999])
# umap["Brunella"] = brunella_internal_id
# umap_i[brunella_internal_id] = "Brunella"

#! Walter
# item_list = [307966, 9383, 669399, 100713, 333836, 147092, 36156, 731658, 667085, 448259, 281850, 608969, 318811, 374679, 347515]
# walter_internal_id = model.add_to_history(item_list)
# umap["Walter"] = walter_internal_id
# umap_i[walter_internal_id] = "Walter"

#! Mike
# mike_internal_id = model.add_to_history([567780, 696665, 308851, 463308, 513776, 686948, 173960, 472374, 626358, 692301, 623494, 276286, 701639, 527982, 70577])
# umap["Mike"] = mike_internal_id
# umap_i[mike_internal_id] = "Mike"

#! Giovanni
# item_list = [404431, 766125, 210043, 215457, 374171, 231047, 475606, 149635, 94214, 698031, 784392, 26669, 400689, 535271, 214159]
# item_list = [696627, 15222, 482739, 795888, 142270, 26669, 405086, 10004, 461005, 118348, 170489, 476961, 506088, 62133, 777066] # macchina
# giovanni_internal_id = model.add_to_history(item_list)
# umap["Giovanni"] = giovanni_internal_id
# umap_i[giovanni_internal_id] = "Giovanni"

#! Sabino
# item_list = [147092, 528919, 299942, 233221, 346062, 572753, 537107, 782481, 33172, 421492, 44800, 812933, 606819, 218228, 408344]
# sabino_internal_id = model.add_to_history(item_list)
# umap["Sabino"] = sabino_internal_id
# umap_i[sabino_internal_id] = "Sabino"

#! Chiara
# item_list = [110333, 109067, 7826, 271218, 29649, 441773, 258972, 64300, 483541, 498999, 571840, 124813, 283073, 323570, 488128]
# chiara_internal_id = model.add_to_history(item_list)
# umap["Chiara"] = chiara_internal_id
# umap_i[chiara_internal_id] = "Chiara"

#! Prof
# item_list = [546403, 558839, 667085, 43010, 415081, 233478, 154126, 354633, 44800, 795328, 149436, 246265, 544713, 104318, 676399]
# prof_internal_id = model.add_to_history(item_list)
# umap["Prof"] = prof_internal_id
# umap_i[prof_internal_id] = "Prof"

#! Try yourself and enjoy

# Load item details
items_details = pd.read_csv("datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details_gemini-2.5-flash-lite.csv")

# Example user indices
user_indices = torch.tensor([
    # potito_internal_id,
    tommaso_internal_id,
    # marco_internal_id,
    # brunella_internal_id,
    # walter_internal_id,
    # mike_internal_id,
    # giovanni_internal_id,
    # sabino_internal_id,
    # chiara_internal_id,
    # prof_internal_id,
])

# Inference time test
time_start = time.time()

# Infer the model to produce recommendations
predictions = model.predict_full(
    train_batch=None,
    user_indices=user_indices,
)
top_k_scores, top_k_items = torch.topk(predictions, k, dim=1)

# Prepare the data for output
batch_users = user_indices.unsqueeze(1).expand(-1, k).flatten()
top_k_items = top_k_items.flatten()
top_k_scores = top_k_scores.flatten()

# Map indices back to original labels
user_labels = [umap_i[idx.item()] for idx in batch_users]
item_labels = [imap_i[idx.item()] for idx in top_k_items]
scores = top_k_scores.tolist()
results = pd.DataFrame({
    "user_id": user_labels,
    "item_id": item_labels,
    "rating": scores
})

# filter out items already in user history
results = results[~results['item_id'].isin(item_list)]

# Add item details to the results
results = results.merge(items_details, left_on="item_id", right_on="id", how="left")

# Estimate VA features for the recommended items
# results = estimate_va_from_dataframe(results, v_col_name='ext_v', a_col_name='ext_a')

user_history = items_details[items_details["id"].isin(item_list)]

# compute mean and std of v and a
v_mean = user_history['v'].mean()
v_std = user_history['v'].std()
a_mean = user_history['a'].mean()
a_std = user_history['a'].std()
# ext_v_mean = results['ext_v'].mean()
# ext_v_std = results['ext_v'].std()
# ext_a_mean = results['ext_a'].mean()
# ext_a_std = results['ext_a'].std()

# compute estimated min and max of v and a
estimated_v_min = v_mean - 1.5 * v_std
estimated_v_max = v_mean + 1.5 * v_std
estimated_a_min = a_mean - 1.5 * a_std
estimated_a_max = a_mean + 1.5 * a_std
# estimated_ext_v_min = ext_v_mean - 1.5 * ext_v_std
# estimated_ext_v_max = ext_v_mean + 1.5 * ext_v_std
# estimated_ext_a_min = ext_a_mean - 1.5 * ext_a_std
# estimated_ext_a_max = ext_a_mean + 1.5 * ext_a_std

# Define controlled ranges
controlled_v_min = 0.5
controlled_v_max = 0.99
controlled_a_min = 0.5
controlled_a_max = 0.99

#! results = results.dropna(subset=['v', 'a', 'ext_v', 'ext_a'])

results['v_in_est_range'] = results['v'].apply(lambda x: estimated_v_min <= x <= estimated_v_max)
results['a_in_est_range'] = results['a'].apply(lambda x: estimated_a_min <= x <= estimated_a_max)
# results['v_in_cont_range'] = results['v'].apply(lambda x: controlled_v_min <= x <= controlled_v_max)
# results['a_in_cont_range'] = results['a'].apply(lambda x: controlled_a_min <= x <= controlled_a_max)
#! results['ext_v_in_est_range'] = results['ext_v'].apply(lambda x: estimated_v_min <= x <= estimated_v_max)
#! results['ext_a_in_est_range'] = results['ext_a'].apply(lambda x: estimated_a_min <= x <= estimated_a_max)
# results['ext_v_in_cont_range'] = results['ext_v'].apply(lambda x: controlled_v_min <= x <= controlled_v_max)
# results['ext_a_in_cont_range'] = results['ext_a'].apply(lambda x: controlled_a_min <= x <= controlled_a_max)

# print means and stds
print(f"v: mean={v_mean:.4f}, std={v_std:.4f}")
print(f"a: mean={a_mean:.4f}, std={a_std:.4f}")
# print(f"ext_v: mean={ext_v_mean:.4f}, std={ext_v_std:.4f}")
# print(f"ext_a: mean={ext_a_mean:.4f}, std={ext_a_std:.4f}")
print(f"estimated v range: [{estimated_v_min:.4f}, {estimated_v_max:.4f}]")
print(f"estimated a range: [{estimated_a_min:.4f}, {estimated_a_max:.4f}]")
# print(f"estimated ext_v range: [{estimated_ext_v_min:.4f}, {estimated_ext_v_max:.4f}]")
# print(f"estimated ext_a range: [{estimated_ext_a_min:.4f}, {estimated_ext_a_max:.4f}]")

print(user_history)
print(results)
print(f"Inference time for {len(user_indices)} users: {time.time() - time_start:.2f} seconds")



# filter in items whose v_in_est_range  a_in_est_range  ext_v_in_est_range  ext_a_in_est_range are all True 
#! results = results[results['v_in_est_range'] & results['a_in_est_range'] & results['ext_v_in_est_range'] & results['ext_a_in_est_range']]

print(results)
print(f"Number of recommendations after filtering: {len(results)}")

# Save results to CSV
results.to_csv("recommendations/recommendations.csv", index=False)
