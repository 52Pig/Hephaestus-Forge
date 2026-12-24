import torch
ckpt = torch.load('artifacts/checkpoints/v14_margin_simple/best_model.pt', map_location='cpu')
for k, v in ckpt.items():
    if k != 'model_state_dict':
        print(f'{k}: {v}')
