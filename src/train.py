"""Train the unmodified TIGER generator and select by catalog NDCG@10."""
import argparse
import random

import numpy as np
import torch

from dataset import GenRecDataset
from dataloader import GenRecDataLoader
from generate import build_model
from generator.catalog import catalog_search, catalog_tables
from inputs import DOMAINS, SOURCE


@torch.no_grad()
def validate(model, loader, tables):
    model.eval()
    total, count = 0., 0
    for batch in loader:
        predicted = catalog_search(model, batch['history'].cuda(),
                                   batch['attention_mask'].cuda(), tables, 30)
        hits = (predicted[:, :10].cpu() == batch['target'][:, None]).all(-1)
        ranks = hits.int().argmax(1) + 1
        total += (hits.any(1) / torch.log2(ranks + 1.)).sum().item()
        count += len(hits)
    return total / count


def train(domain, smoke):
    random.seed(2025)
    np.random.seed(2025)
    torch.manual_seed(2025)
    torch.cuda.manual_seed_all(2025)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = build_model().cuda()
    folder = SOURCE.parent / 'work' / 'data' / domain
    codes = folder / f'{domain}_t5_rqvae_aligned.npy'
    training = GenRecDataset(folder / 'train.parquet', codes, 'train', 20)
    valid = GenRecDataset(folder / 'valid.parquet', codes, 'evaluation', 20)
    batches = GenRecDataLoader(training, batch_size=256, shuffle=True,
                               generator=torch.Generator().manual_seed(2025))
    validation = GenRecDataLoader(valid, batch_size=256 if domain == 'Beauty' else 80, shuffle=False)
    tables = catalog_tables(np.array(list(valid.item_to_code.values())), 1025, 'cuda')
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    best, stale = -1., 0
    for epoch in range(1, 301):
        model.train()
        total = 0.
        for batch in batches:
            optimizer.zero_grad()
            loss = model(input_ids=batch['history'].cuda(), attention_mask=batch['attention_mask'].cuda(),
                         labels=batch['target'].cuda()).loss
            loss.backward()
            optimizer.step()
            total += loss.item()
            if smoke:
                print('Smoke loss', total, 'validation batch gain',
                      validate(model, [next(iter(validation))], tables))
                return
        print('Epoch', epoch, 'training loss', total / len(batches), flush=True)
        if epoch < 100 or epoch % 5:
            continue
        score = validate(model, validation, tables)
        print('Validation NDCG@10', score, flush=True)
        if score > best:
            best, stale = score, 0
            torch.save(model.state_dict(), folder / 'tiger.pth')
            print('Selected epoch', epoch)
        else:
            stale += 1
            if stale == 4:
                break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain', choices=DOMAINS)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    train(args.domain, args.smoke)
