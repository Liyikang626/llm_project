"""KD-Start-100. One independent Slurm task per paired arm and sampling key.

Registration, job metadata and curve replay use the same preallocated SwanLab
run. The immutable step log is written before any network operation is needed.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def supervision(cfg, key_index, arm, batches):
    """Cache is sparse. Only the original mask is eligible for either target."""
    n = cfg['mask_population']
    key = cfg['keys'][key_index]
    m = np.zeros(n, dtype=bool)
    ids = np.random.default_rng(key + cfg['mask_offset']).permutation(n)[:cfg['mask_n']]
    m[ids] = True
    assert hashlib.sha256(m.tobytes()).hexdigest() == cfg['mask_sha256'][str(key_index)]
    active = m[:cfg['answer_tokens']]
    assert active.sum() == cfg['labels_per_key'][key_index]
    pos = np.flatnonzero(active)

    def target(source):
        path = Path(cfg['labels']).expanduser()/f'{source}_{key_index}.npy'
        assert sha(path) == cfg['input_sha256'][path.name]
        v = np.load(path, allow_pickle=False)
        assert len(v) == n
        return v[pos].astype('int64')

    t, s = target('ce'), target('self')
    diff = t != s
    stop = diff & (np.isin(t, cfg['eos']) | np.isin(s, cfg['eos']))
    assert int(diff.sum()) == cfg['differences_per_key'][key_index]
    assert int(stop.sum()) == cfg['eos_differences_per_key'][key_index]
    # Recover offsets directly from the locked prefixes. No labels beyond pos may be read.
    lengths = np.array([len(x) - c for batch in batches for x, c, _ in batch])
    assert int(lengths.sum()) == len(active)
    first = np.zeros(len(active), dtype=bool)
    first[np.cumsum(lengths)-lengths] = True
    start = first[pos]
    assert int(start.sum()) == cfg['opening_counts'][key_index]
    assert np.all(diff[start]) and not np.any(stop & start)
    body = diff & ~stop & ~start
    assert int(body.sum()) == cfg['body_diff']
    use_body = arm in ('body', 'webody', 'skipbody', 'repair')
    v = np.where(body, t, s) if use_body else s.copy()
    if arm in ('start', 'break'):
        v[start] = t[start]
    if arm in ('we', 'webody'):
        v[start] = cfg['force_id']
    if arm in ('skip', 'skipbody'):
        active[pos[start]] = False
    if arm in ('repair', 'break'):
        target = cfg['focus_position']
        focus = int(np.searchsorted(pos, target))
        assert key_index == 0 and pos[focus] == target and start[focus]
        assert (int(s[focus]), int(t[focus])) == (cfg['rare_id'], cfg['force_id'])
        assert int(np.searchsorted(np.cumsum(lengths).reshape(-1, cfg['batch_size'])[:, -1],
                                   target, side='right')) + 1 == cfg['focus_step']
        v[focus] = t[focus] if arm == 'repair' else s[focus]
    assert np.array_equal(v[stop], s[stop])
    live = active[pos]
    edits = int(np.sum((v != s) & live))
    labels = np.zeros(len(active), dtype='<i8')
    labels[pos[live]] = v[live]
    assert labels.min() >= 0 and labels.max() < cfg['vocab_size']
    assert int(active.sum()) == cfg['active_labels']
    assert hashlib.sha256(active.tobytes()).hexdigest() == cfg['active_sha256']
    assert hashlib.sha256(labels.tobytes()).hexdigest() == cfg['labels_sha256']
    return active, labels, edits


def inputs(cfg):
    path = Path(cfg['data']).expanduser()
    result = {}
    for name in ['train', 'dev', *cfg['decode']]:
        f = path/f'{name}.json'
        assert sha(f) == cfg['input_sha256'][f.name]
        result[name] = read(f)
    result['train'] = batches = result['train'][:cfg['steps']]
    assert len(batches) == 100 and len(result['dev']) == 512
    for batch in batches:
        assert len(batch) == cfg['batch_size'] and sum(r[2] == 'gsm' for r in batch) == 8
        assert all(r[0][-1] == 151645 for r in batch)
    assert sum(len(x) for b in batches for x, _, _ in b) == cfg['training_tokens']
    assert sum(len(x)-c for b in batches for x, c, _ in b) == cfg['answer_tokens']
    assert [r[1] for r in result['legacy']] == [r[1] for r in result['gsm']]
    return result


def metadata(cfg, index, git):
    m = cfg['manifest'][index]
    assert m['index'] == index and m['key'] == cfg['keys'][m['k']]
    arm, k = m['arm'], m['k']
    head = f"{cfg['repository']}/blob/{git}/distill/start100"
    return dict(cfg, arm=arm, sampling_key=m['key'], key_index=k, array_index=index,
                name=f"{cfg['experiment']}-{arm}-k{k}", git_sha=git,
                config_url=f'{head}/protocol.json', script_url=f'{head}/run.sbatch',
                train_url=f'{head}/train.py', eval_url=f'{head}/evaluate.py',
                archive_url=f'{head}/archive.py', active_labels=m['active'],
                changes_from_student=m['changed'], active_sha256=m['mask_sha256'],
                labels_sha256=m['labels_sha256'], body_diff=m['body_diff'])


def tracking(cfg, out, action, array_id):
    """Management command. No access to model weights or raw examples required."""
    import swanlab
    settings = swanlab.Settings(
        interactive=False, terminal={'proxy_type': 'none'},
        probe=dict(monitor=False, hardware=False, runtime=False, requirements=False,
                   conda=False, git=False, swanlab=False),
        integration={'webhook': {'url': '', 'value': ''}})
    receipt = out/'swan.json'
    run_id = f"ka100{cfg['git_sha'][:10]}i{cfg['array_index']:02d}"
    state = 'registered'
    rows = []
    if action == 'register':
        if receipt.exists():
            assert read(receipt)['id'] == run_id
            return
    else:
        assert read(receipt)['id'] == run_id
        assert array_id and array_id.isdigit()
        state = 'submitted'
        cfg = dict(cfg, slurm_array_id=array_id, slurm_job_id=f"{array_id}_{cfg['array_index']}")
        if action == 'sync':
            summary = read(out/'summary.json')
            state = summary['status']
            cfg.update(read(out/'job.json'))
            cfg.update({f'actual_{k}': v for k, v in summary.items()})
            rows = [json.loads(line) for line in (out/'metrics.jsonl').read_text().splitlines()]
            assert len({r['step'] for r in rows}) == len(rows)
    cfg = dict(cfg, run_status=state)
    log = out/'swanlog'
    log.mkdir(exist_ok=True)
    run = swanlab.init(project=cfg['project'], workspace=cfg['workspace'], name=cfg['name'],
                       group=cfg['group'], config=cfg, mode='online', id=run_id,
                       resume='allow' if action == 'register' else 'must',
                       log_dir=str(log), settings=settings)
    assert run.id == run_id
    if action == 'sync':
        for row in rows:
            run.log({k: v for k, v in row.items() if k != 'step'}, step=row['step'])
        scalars = {f'summary/{k}': v for k, v in summary.items() if type(v) in (int, float)}
        if scalars:
            run.log(scalars, step=cfg['steps'] + 1)
    url = str(run.url)
    if state == 'failed':
        run.finish(state='crashed', error=summary['error'])
    else:
        run.finish()
    write(out/('swan.json' if action == 'register' else f'{action}.json'),
          dict(id=run_id, url=url, status=state, records=len(rows), git_sha=cfg['git_sha']))
    print(action, run_id, url, state, flush=True)


def fit(cfg, out, record):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import archive
    from evaluate import features, generate, parts, validate, opening

    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_cudnn_sdp(False)

    torch.set_num_threads(3)
    torch.manual_seed(cfg['model_seed'])
    data = inputs(cfg)
    m, labels, edits = supervision(cfg, cfg['key_index'], cfg['arm'], data['train'])
    assert edits == cfg['changes_from_student']
    coverage = cfg['mask_n']/cfg['mask_population']
    active = torch.from_numpy(m).cuda()
    labels = torch.from_numpy(labels).cuda()
    root = Path(cfg['model_root'])
    mid = root/cfg['model']
    assert read(mid/'DOWNLOAD_COMPLETE.json')['revision'] == cfg['student_revision']
    assert read(root/cfg['teacher']/'DOWNLOAD_COMPLETE.json')['revision'] == cfg['teacher_revision']
    tok = AutoTokenizer.from_pretrained(root/cfg['teacher'], local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(
        mid, dtype=torch.bfloat16, local_files_only=True, attn_implementation='sdpa'
    ).eval().cuda().requires_grad_(True)
    assert net.config.vocab_size == cfg['vocab_size']
    assert net.lm_head.weight.data_ptr() == net.model.embed_tokens.weight.data_ptr()
    assert tok.encode('We', add_special_tokens=False) == [cfg['force_id']]
    base = archive.snapshot(net)
    params = list(net.parameters())
    master = [p.detach().float().requires_grad_() for p in params]
    opt = torch.optim.AdamW(master, lr=cfg['lr'], weight_decay=cfg['weight_decay'],
                            eps=cfg['eps'], betas=tuple(cfg['betas']), fused=True)
    count, offset, n_active, seconds = 0, 0, 0, 0.
    vals = []
    record(0, dict(tokens=0, answer_tokens=0, active_labels=0,
                   **validate(net, data['dev'], cfg['eos'], out/'dev.0.json'),
                   **opening(net, data['dev'], out/'entry.0.json')))
    for step, batch in enumerate(data['train'], 1):
        torch.cuda.synchronize()
        start = time.monotonic()
        size = sum(len(x)-c for x, c, _ in batch)
        total = sum(len(x) for x, _, _ in batch)
        n = int(m[offset:offset+size].sum())
        assert n > 0
        loss_sum = torch.zeros((), device='cuda')
        first = offset
        for x, ix, _ in parts(batch, cfg['max_micro_tokens']):
            h = features(net, x, ix)
            leaf = h.detach().requires_grad_()
            for j in range(0, len(h), 512):
                z = (leaf[j:j+512] @ net.lm_head.weight.T).float()
                sl = slice(offset, offset+len(z))
                y = labels[sl]
                weight = active[sl].float()
                with torch.no_grad():
                    loss_sum.add_((F.cross_entropy(z, y, reduction='none')*weight).sum())
                    grad = z.softmax(1)*weight[:, None]
                    grad.scatter_add_(1, y[:, None], -weight[:, None])
                    grad.div_(size*coverage)
                z.backward(grad)
                offset += len(z)
                del z, grad
            h.backward(leaf.grad)
            del h, leaf
        assert offset - first == size
        lr = cfg['lr']*min(1., step/cfg['warmup'])
        with torch.no_grad():
            for p, v in zip(params, master):
                if v.grad is None:
                    v.grad = torch.empty_like(v)
                v.grad.copy_(p.grad)
                p.grad = None
            norm = float(torch.nn.utils.clip_grad_norm_(master, cfg['clip'], foreach=True))
            loss = float(loss_sum)
            if not math.isfinite(norm+loss):
                raise FloatingPointError(f'non-finite gradient or loss at step {step}')
            opt.param_groups[0]['lr'] = lr
            opt.step()
            torch._foreach_copy_(params, master)
        torch.cuda.synchronize()
        dt = time.monotonic()-start
        seconds += dt
        count += total
        n_active += n
        row = dict(train_loss=loss/n, objective=loss/(size*coverage), lr=lr,
                   grad_norm=norm, clip_scale=min(1., cfg['clip']/max(norm, 1e-12)),
                   tokens=count, answer_tokens=offset, active_labels=n_active, step_labels=n,
                   train_seconds=seconds, tokens_per_sec=total/dt, mean_tokens_per_sec=count/seconds)
        if step in cfg['eval_steps']:
            row.update(validate(net, data['dev'], cfg['eos'], out/f'dev.{step}.json'))
            vals.append((row['val_loss'], step))
        if step in cfg['entry_steps']:
            row.update(opening(net, data['dev'], out/f'entry.{step}.json'))
        if step == cfg['focus_step'] - 1 and cfg['key_index'] == 0:
            write(out/'before_edit.json', archive.state_hash(params, master, opt))
        record(step, row)
    assert (count, offset, n_active) == (cfg['training_tokens'], cfg['answer_tokens'], cfg['active_labels'])
    del opt, master, params
    torch.cuda.empty_cache()
    compressed = archive.save(net, base, out, cfg['student_revision'])
    del base
    results = dict(steps=step, tokens=count, archive_bytes=compressed, answer_tokens=offset, active_labels=n_active,
                   train_seconds=seconds, mean_tokens_per_sec=count/seconds,
                   best_val_loss=min(vals)[0], best_step=min(vals)[1], final_val_loss=vals[-1][0])
    write(out/'trained.json', results)
    for task in cfg['decode']:
        results.update(generate(net, tok, data[task], cfg, task, out))
        write(out/f'eval_{task}.json', results)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config', type=Path)
    ap.add_argument('index', type=int, choices=range(18))
    ap.add_argument('--action', choices=['register', 'submitted', 'sync', 'train'], default='train')
    ap.add_argument('--array-id')
    args = ap.parse_args()
    git = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    cfg = metadata(read(args.config), args.index, git)
    out = Path(cfg['output']).expanduser()/git/cfg['name']
    out.mkdir(parents=True, exist_ok=True)
    if args.action != 'train':
        tracking(cfg, out, args.action, args.array_id)
        return
    assert read(out/'swan.json')['git_sha'] == git
    import torch
    job = dict(job_id=os.environ['SLURM_JOB_ID'], gpu_device=torch.cuda.get_device_name(),
               slurm_array_id=os.environ['SLURM_ARRAY_JOB_ID'], cuda=torch.version.cuda)
    if (out/'metrics.jsonl').exists():
        raise FileExistsError('Existing run directory must be preserved.')
    write(out/'job.json', job)
    write(out/'config.json', dict(cfg, **job))
    start = time.monotonic()
    last = dict(step=0, tokens=0)
    with (out/'metrics.jsonl').open('x') as f:
        def record(step, values):
            last.update(step=step, **values)
            line = json.dumps(dict(step=step, **values), allow_nan=False)
            print(line, file=f, flush=True)
            if step % 10 == 0:
                print(line, flush=True)
        try:
            results = fit(cfg, out, record)
            results.update(status='completed', elapsed_seconds=time.monotonic()-start)
        except BaseException as exc:
            results = dict(last, status='failed', error=repr(exc), elapsed_seconds=time.monotonic()-start)
            write(out/'summary.json', results)
            traceback.print_exc()
            raise
    write(out/'summary.json', results)
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
