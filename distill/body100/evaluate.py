"""Evaluation with fixed prefixes and exact generated token boundaries."""
import json
import re
from decimal import Decimal, InvalidOperation

import numpy as np
import torch
import torch.nn.functional as F


def write(path, obj):
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def parts(rows, limit=3072):
    """Greedy packing over sorted rows, right padding after each causal sequence."""
    i = 0
    while i < len(rows):
        j = i + 1
        while j < len(rows) and (j - i + 1) * (len(rows[j][0]) - 1) <= limit:
            j += 1
        batch = rows[i:j]
        i = j
        length = max(len(ids) - 1 for ids, _, _ in batch)
        tokens = np.full((len(batch), length), 151643, dtype=np.int64)
        indices, targets = [], []
        for b, (ids, prompt, _) in enumerate(batch):
            assert 1 <= prompt < len(ids) <= 4096 and ids[-1] == 151645
            tokens[b, :len(ids)-1] = ids[:-1]
            indices.extend(range(b*length + prompt - 1, b*length + len(ids) - 1))
            targets.extend(ids[prompt:])
        yield (torch.from_numpy(tokens).cuda(), torch.tensor(indices, device='cuda'),
               torch.tensor(targets, device='cuda'))


def features(net, tokens, indices):
    h = net.model(input_ids=tokens, use_cache=False).last_hidden_state
    return h.flatten(0, 1).index_select(0, indices)


@torch.inference_mode()
def validate(net, dev, eos, dst):
    details = []
    for domain in ('gsm', 'math'):
        rows = sorted((r for r in dev if r[2] == domain), key=lambda r: len(r[0]))
        assert len(rows) == 256
        for x, idx, y in parts(rows, 6144):
            h = features(net, x, idx)
            nll = torch.cat([F.cross_entropy((u @ net.lm_head.weight.T).float(), v, reduction='none')
                             for u, v in zip(h.split(512), y.split(512))])
            ends = (y == 151645).nonzero().flatten()
            assert len(ends) == len(x)
            z = (h[ends] @ net.lm_head.weight.T).float()
            prob = z.softmax(1)[:, eos].sum(1).tolist()
            best = z.argmax(1).tolist()
            st = 0
            for j, end in enumerate(ends.tolist()):
                details.append([domain, end - st, nll[st:end].sum().item(), nll[end].item(), prob[j], best[j]])
                st = end + 1
    write(dst, details)
    n = sum(r[1] for r in details)
    return {'val_loss': sum(r[2]+r[3] for r in details)/(n+len(details)),
            'val_content_nll': sum(r[2] for r in details)/n,
            'val_eos_prob': sum(r[4] for r in details)/len(details),
            'val_eos_top1': sum(r[5] in eos for r in details)/len(details)}


def grade(text, truth):
    def number(s):
        try:
            return Decimal(s.replace(',', ''))
        except InvalidOperation:
            return None
    first = re.split(r'\n\s*Question:', text, maxsplit=1)[0]
    hit = re.search(r'####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)', first)
    val = number(hit[1]) if hit else None
    nums = re.findall(r'-?\d[\d,]*(?:\.\d+)?', first)
    last = number(nums[-1]) if nums else None
    y = number(truth)
    assert y is not None
    return [int(val == y), int(val is not None), int((val if val is not None else last) == y),
            int(last == y), int(first != text), int(first.count('####') > 1)]


@torch.inference_mode()
def decode(net, prompts, cap, eos, force=None):
    width = max(map(len, prompts))
    x = np.full((len(prompts), width), 151643, dtype=np.int64)
    mask = np.zeros_like(x)
    for j, row in enumerate(prompts):
        x[j, -len(row):] = row
        mask[j, -len(row):] = 1
    x, mask = torch.from_numpy(x).cuda(), torch.from_numpy(mask).cuda()
    pos = (mask.cumsum(1) - 1).clamp_min_(0)
    past, seq = None, []
    done = torch.zeros(len(prompts), device='cuda', dtype=torch.bool)
    for i in range(cap):
        o = net(input_ids=x, attention_mask=mask, position_ids=pos, past_key_values=past,
                use_cache=True, logits_to_keep=1)
        past = o.past_key_values
        x = o.logits[:, -1].argmax(1, keepdim=True)
        if i == 0 and force is not None:
            x.fill_(force)
        done |= (x[:, 0] == eos[0]) | (x[:, 0] == eos[1])
        pos = pos[:, -1:] + 1
        mask = torch.cat([mask, torch.ones_like(x)], 1)
        seq.append(x)
        del o
        if i % 16 == 15 and bool(done.all()):
            break
    result = []
    for row in torch.cat(seq, 1).cpu().tolist():
        length = next((i for i, token in enumerate(row) if token in eos), len(row))
        result.append((row[:length], row[length] if length < len(row) else -1))
    return result


def generate(net, tok, data, cfg, task, out):
    keys = sorted(range(len(data)), key=lambda j: len(data[j][0]))
    cap = cfg['decode'][task]
    rows = []
    for part in range(4):
        order = keys[part::4]
        start = 0
        shard = []
        while start < len(order):
            ids = order[start:start+cfg['eval_batch']]
            if max(len(data[j][0]) for j in ids)*len(ids) > 44000:
                ids = ids[:max(8, len(ids)//2)]
            answers = decode(net, [data[j][0] for j in ids], cap, cfg['eos'],
                             cfg['force_id'] if task == 'we' else None)
            for j, (body, stop) in zip(ids, answers):
                if task == 'we':
                    assert body and body[0] == cfg['force_id']
                text = tok.decode(body, skip_special_tokens=False)
                short = tok.decode(body[:256], skip_special_tokens=False)
                y = data[j][1]
                shard.append([j, grade(text, y), len(body), stop, grade(short, y), body])
            start += len(ids)
            print('decode', task, part, start, '/', len(order), flush=True)
        write(out/f'{task}.{part}.json', shard)
        rows.extend(shard)
    assert sorted(r[0] for r in rows) == list(range(1319))
    scores = np.array([r[1] for r in rows])
    names = ('strict', 'parsed', 'loose', 'last', 'next_question', 'repeat')
    metrics = {f'{task}/{k}': float(x) for k, x in zip(names, scores.mean(0))}
    metrics[f'{task}/mean_length'] = sum(r[2] for r in rows)/len(rows)
    metrics[f'{task}/cap'] = sum(r[2] == cap for r in rows)/len(rows)
    for word in (cfg['force_id'], cfg['rare_id']):
        metrics[f'{task}/first_{word}'] = sum(bool(r[5]) and r[5][0] == word for r in rows)/len(rows)
    metrics[f'{task}/correct_and_stop'] = sum(r[1][2] and r[3] in cfg['eos'] for r in rows)/len(rows)
    if cap > 256:
        metrics[f'{task}/loose256'] = sum(r[4][2] for r in rows)/len(rows)
    return metrics


@torch.inference_mode()
def opening(net, dev, dst):
    """Fixed chat prefix before the first predicted answer token. No optimizer updates."""
    details = []
    words = [1654, 785, 50362]
    for domain in ('gsm', 'math'):
        rows = sorted((r for r in dev if r[2] == domain), key=lambda r: len(r[0]))
        assert len(rows) == 256
        for start in range(0, len(rows), 32):
            batch = rows[start:start+32]
            lens = [r[1] for r in batch]
            x = np.full((len(batch), max(lens)), 151643, dtype='int64')
            for j, (ids, count, _) in enumerate(batch):
                x[j, :count] = ids[:count]
            h = net.model(input_ids=torch.from_numpy(x).cuda(), use_cache=False).last_hidden_state
            last = h[torch.arange(len(lens), device='cuda'), [n-1 for n in lens]]
            z = (last @ net.lm_head.weight.T).float()
            lp = z.log_softmax(1)
            ent = -(lp.exp() * lp).sum(1, keepdim=True)
            selected = torch.cat([z.argmax(1, keepdim=True).float(), ent, lp[:, words]], 1)
            for w, e, a, b, c in selected.cpu().tolist():
                details.append([domain, int(w), e, a, b, c])
    write(dst, details)
    n = len(details)
    return {'entry_entropy': sum(r[2] for r in details) / n,
            'entry_we': sum(r[1] == 1654 for r in details) / n,
            'entry_50362': sum(r[1] == 50362 for r in details) / n,
            'entry_logp_we': sum(r[3] for r in details) / n,
            'entry_logp_50362': sum(r[5] for r in details) / n}
