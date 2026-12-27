import ast
import sys
from pathlib import Path
import pandas as pd
import torch

if len(sys.argv) != 2:
    raise SystemExit('Usage: python prefix_stats.py model/logs/beauty_full_afr1_<run>')
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root/'model'))
from main import TIGER, GenRecDataset, GenRecDataLoader
from repetition import prefix_frequency_mse

torch.set_num_threads(2)
dataset = GenRecDataset(root/'Beauty/test.parquet', root/'Beauty/Beauty_t5_rqvae_aligned.npy','evaluation',20)
assert len(dataset) == 22363
loader = GenRecDataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
rows = []
with torch.inference_mode():
    for seed in (2025,2026,2027):
        for method in ('A','F','R1'):
            name = f'beauty_full_{method}_s{seed}'
            config = ast.literal_eval((root/f'{name}.log').read_text().split('Configuration: ')[1].splitlines()[0])
            model = TIGER(config)
            model.load_state_dict(torch.load(config['save_path'],map_location='cpu',weights_only=True))
            model.eval().cuda()
            total = torch.zeros(2,4,device='cuda',dtype=torch.double)
            for index, batch in enumerate(loader):
                inputs, mask, labels = [batch[key].cuda() for key in ('history','attention_mask','target')]
                logits = model(inputs,mask,labels)[1]
                history = inputs.reshape(len(inputs),-1,4)
                valid = history.ne(0).all(2)
                length = valid.sum(1,keepdim=True)
                match = (history == labels[:,None,:]).cumprod(2).bool()
                parent = torch.cat((valid[:,:,None],match[:,:,:3]),2)
                observed = match.sum(1)/length
                probs = logits.softmax(-1).gather(2,history.transpose(1,2))
                predicted = (probs*parent.transpose(1,2)).sum(2)/length
                if index == 0:
                    torch.testing.assert_close((predicted-observed).square().mean(0),prefix_frequency_mse(logits,inputs,mask,labels))
                total += torch.stack((observed,predicted)).double().sum(1)
            truth,pred = (total.cpu().numpy()*100/len(dataset))
            for depth in range(4):
                rows.append(dict(seed=seed,method=method,depth=depth+1,truth_pct=truth[depth],pred_pct=pred[depth],bias_pp=pred[depth]-truth[depth]))
            print(name,pred,pred-truth,flush=True)
            del model
frame=pd.DataFrame(rows)
assert frame.groupby('depth').truth_pct.nunique().max()==1
frame.to_csv(root/'prefix_stats.csv',index=False)
summary=frame.groupby(['depth','method']).agg(truth_pct=('truth_pct','mean'),pred_pct=('pred_pct','mean'),bias_pp=('bias_pp','mean'),std_pp=('pred_pct','std'),mean_abs_bias_pp=('bias_pp',lambda values:values.abs().mean()))
summary.to_csv(root/'prefix_mean.csv')
print(summary.to_string())
