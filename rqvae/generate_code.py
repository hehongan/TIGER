import collections
import argparse

import numpy as np
import torch
from tqdm import tqdm

from torch.utils.data import DataLoader

from datasets import EmbDataset
from models.rqvae import RQVAE

import os

def check_collision(all_indices_str):
    tot_item = len(all_indices_str)
    tot_indice = len(set(all_indices_str.tolist()))
    return tot_item==tot_indice

def get_indices_count(all_indices_str):
    indices_count = collections.defaultdict(int)
    for index in all_indices_str:
        indices_count[index] += 1
    return indices_count

def get_collision_item(all_indices_str):
    index2id = {}
    for i, index in enumerate(all_indices_str):
        if index not in index2id:
            index2id[index] = []
        index2id[index].append(i)

    collision_item_groups = []

    for index in index2id:
        if len(index2id[index]) > 1:
            collision_item_groups.append(index2id[index])

    return collision_item_groups

parser = argparse.ArgumentParser(description="Generate semantic IDs from an RQ-VAE checkpoint")
parser.add_argument("--checkpoint", required=True, help="RQ-VAE checkpoint path")
parser.add_argument("--output_file", required=True, help="Output .npy path")
parser.add_argument(
    "--data_path", default=None,
    help="Embedding parquet to encode; defaults to the checkpoint training data",
)
parser.add_argument("--device", default="cuda:0")
parser.add_argument(
    "--collision_strategy", choices=["none", "tiger", "sinkhorn"], default="tiger",
    help="Keep frozen raw codes, append TIGER token, or use Sinkhorn reassignment",
)
parser.add_argument(
    "--max_collision_rounds", type=int, default=None,
    help="Maximum reassignment rounds (default: Sinkhorn 20, TIGER 30)",
)
cli_args = parser.parse_args()
max_collision_rounds = cli_args.max_collision_rounds
if max_collision_rounds is None:
    max_collision_rounds = {
        "none": 0,
        "sinkhorn": 20,
        "tiger": 30,
    }[cli_args.collision_strategy]

ckpt_path = cli_args.checkpoint
output_file = cli_args.output_file
device = torch.device(cli_args.device if torch.cuda.is_available() else "cpu")

ckpt = torch.load(ckpt_path, map_location=torch.device('cpu'))
args = ckpt["args"]
state_dict = ckpt["state_dict"]
if cli_args.collision_strategy in {"none", "sinkhorn"} and len(args.num_emb_list) != 4:
    raise ValueError(
        "Raw/Sinkhorn SID requires a four-level RQ-VAE checkpoint. Retrain with "
        "--num_emb_list 256 256 256 256 --sk_epsilons 0 0 0 0.003"
    )


data = EmbDataset(cli_args.data_path or args.data_path)

model = RQVAE(in_dim=data.dim,
                  num_emb_list=args.num_emb_list,
                  e_dim=args.e_dim,
                  layers=args.layers,
                  dropout_prob=args.dropout_prob,
                  bn=args.bn,
                  loss_type=args.loss_type,
                  quant_loss_weight=args.quant_loss_weight,
                  beta=args.beta,
                  kmeans_init=args.kmeans_init,
                  kmeans_iters=args.kmeans_iters,
                  sk_epsilons=args.sk_epsilons,
                  sk_iters=args.sk_iters,
                  )

model.load_state_dict(state_dict)
model = model.to(device)
model.eval()
print(model)

data_loader = DataLoader(data,num_workers=args.num_workers,
                             batch_size=64, shuffle=False,
                             pin_memory=True)

all_indices = []
all_indices_str = []
prefix = ["<a_{}>","<b_{}>","<c_{}>","<d_{}>","<e_{}>"]

for d in tqdm(data_loader):
    d = d.to(device)
    indices = model.get_indices(d,use_sk=False)
    indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
    for index in indices:
        code = []
        for i, ind in enumerate(index):
            code.append(prefix[i].format(int(ind)))

        all_indices.append(code)
        all_indices_str.append(str(code))
    # break

all_indices = np.array(all_indices)
all_indices_str = np.array(all_indices_str)

for vq in model.rq.vq_layers[:-1]:
    vq.sk_epsilon=0.0
# CSG4Rec applies Sinkhorn only at the final quantization level.
if cli_args.collision_strategy == "sinkhorn" and model.rq.vq_layers[-1].sk_epsilon == 0.0:
    model.rq.vq_layers[-1].sk_epsilon = 0.003

tt = 0
#There are often duplicate items in the dataset, and we no longer differentiate them
while True:
    if tt >= max_collision_rounds or check_collision(all_indices_str):
        break

    collision_item_groups = get_collision_item(all_indices_str)
    print(f"Sinkhorn round {tt + 1}: {len(collision_item_groups)} collision groups")
    for collision_items in collision_item_groups:
        d = data[collision_items].to(device)

        indices = model.get_indices(d, use_sk=True)
        indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
        for item, index in zip(collision_items, indices):
            code = []
            for i, ind in enumerate(index):
                code.append(prefix[i].format(int(ind)))

            all_indices[item] = code
            all_indices_str[item] = str(code)
    tt += 1


print("All indices number: ",len(all_indices))
print("Max number of conflicts: ", max(get_indices_count(all_indices_str).values()))

tot_item = len(all_indices_str)
tot_indice = len(set(all_indices_str.tolist()))
print("Collision Rate",(tot_item-tot_indice)/tot_item)


all_indices_dict = {}
for item, indices in enumerate(all_indices.tolist()):
    all_indices_dict[item] = list(indices)

    
# initialize a list to store the converted codes
codes = []

# iterate through the dictionary and convert each list of indices to a code
for key, value in all_indices_dict.items():
    code = [int(item.split('_')[1].strip('>')) for item in value]
    codes.append(code)

# convert the list of codes to a numpy array
codes_array = np.asarray(codes, dtype=int)

if cli_args.collision_strategy == "tiger":
    # TIGER appends a token that guarantees a unique ID within each collision group.
    codes_array = np.hstack((codes_array, np.zeros((codes_array.shape[0], 1), dtype=int)))
    unique_codes, counts = np.unique(codes_array, axis=0, return_counts=True)
    for duplicate in unique_codes[counts > 1]:
        duplicate_indices = np.where((codes_array == duplicate).all(axis=1))[0]
        for i, idx in enumerate(duplicate_indices):
            codes_array[idx, -1] = i
elif codes_array.shape[1] != 4:
    raise ValueError(
        "Raw/Sinkhorn SID must contain four RQ-VAE codes. Retrain with "
        "--num_emb_list 256 256 256 256 --sk_epsilons 0 0 0 0.003"
    )

new_unique_codes, new_counts = np.unique(codes_array, axis=0, return_counts=True)
duplicates = new_unique_codes[new_counts > 1]

if len(duplicates) > 0:
    print(f"Remaining collision groups after Sinkhorn: {len(duplicates)}")
else:
    print("There are no duplicate semantic IDs.")

# save the codes to a numpy file
print(f"Saving codes to {output_file}")
print(f"the first 5 codes: {codes_array[:5]}")
os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
np.save(output_file, codes_array)

