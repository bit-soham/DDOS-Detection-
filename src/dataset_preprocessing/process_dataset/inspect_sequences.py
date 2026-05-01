import torch
shard = torch.load("data/sequences/sequences-00000.pt")   # returns list
print("num seqs:", len(shard))
s = shard[0]
print(s.keys())
print("flows_matrix shape:", s["flows_matrix"].shape)
print("label:", s["label"], "target:", s["target_id"], "start:", s["start_ts"])
print("topk:", s["topk_src_hashes"])
