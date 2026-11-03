"""Trusted local EATS checkpoints, with immutable model-file snapshots.

Only load checkpoints created by this experiment. torch.load(weights_only=False)
is required for Python/NumPy RNG state. Client training constructs a fresh,
momentum-free SGD optimizer each round, so no optimizer state crosses rounds.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def digest(path):
    sha = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def protocol(server):
    keys = ('dataset', 'num_clients', 'join_ratio', 'model_family', 'batch_size',
            'local_learning_rate', 'lamda', 'feature_dim', 'local_epochs',
            'adaptive_epoch_max', 'allocation_profile_rounds', 'epoch_ema_beta',
            'knee_threshold', 'enable_proto_pruning', 'normalize_proto_loss',
            'normalize_proto_eval', 'proto_loss_warmup_rounds',
            'local_epoch_policy', 'use_epoch_scheduler',
            'alt_enabled', 'alt_a', 'alt_b', 'alt_threshold_rounds',
            'alt_max_local_epochs', 'alt_min_local_epochs', 'alt_safety_local_epochs',
            'prune_start', 'prune_interval', 'prune_ratio', 'prune_max',
            'prune_arch', 'prune_criterion', 'prune_batches', 'prune_when',
            'enable_structured_pruning', 'structured_prune_ratio')
    result = {key: getattr(server.args, key, None) for key in keys}
    # Include newly introduced ALT/pruning controls without silently omitting
    # their resume guard when the corresponding algorithm gains another flag.
    result.update({key: value for key, value in vars(server.args).items()
                   if key.startswith(('alt_', 'prune_', 'structured_prune_'))})
    result['local_loss_definition'] = 'CE_plus_lambda_per_example_prototype_MSE_original_Oct27'
    result['seed'] = server.run_seed
    result['energy_meter_min_window_sec'] = float(os.environ.get('ENERGY_METER_MIN_WINDOW_SEC', '0.0'))
    split = os.environ.get('EATS_SPLIT_MANIFEST')
    result['split_sha256'] = digest(split) if split and Path(split).is_file() else None
    return result


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA checkpoint requires CUDA for a faithful resume')
        torch.cuda.set_rng_state_all(state['cuda'])


def client_state(client):
    """Only small scalar/dictionary metadata; never serialize a pruner/model ref."""
    state = {'train_time_cost': client.train_time_cost,
             'send_time_cost': client.send_time_cost}
    if hasattr(client, '_round_counter'):
        state['_round_counter'] = int(client._round_counter)
    pruner = getattr(client, 'pruner', None)
    if pruner is not None and hasattr(pruner, '_original_channels'):
        state['_pruner_original_channels'] = dict(pruner._original_channels)
    return state


def validate_client_state(client, state):
    """Check compatibility before replacing any model files or runtime state."""
    if '_pruner_original_channels' not in state:
        return
    saved = state['_pruner_original_channels']
    pruner = getattr(client, 'pruner', None)
    if pruner is None or not hasattr(pruner, '_original_channels'):
        raise ValueError(f'Client {client.id} checkpoint requires an initialized pruner')
    if not isinstance(saved, dict) or any(
        not isinstance(name, str) or not isinstance(count, int) or count <= 0
        for name, count in saved.items()
    ):
        raise ValueError(f'Client {client.id} has invalid pruning channel metadata')
    # Construction uses the original, full model. Those group identities and
    # original counts must match; current pruned widths live in the model file.
    if dict(pruner._original_channels) != saved:
        raise ValueError(f'Client {client.id} has incompatible pruning groups/original channels')


def save_checkpoint(server, path, boundary):
    path = Path(path).resolve()
    assets = path.with_name(path.name + '.assets')
    if path.exists() or assets.exists():
        raise FileExistsError(f'Choose a fresh checkpoint path: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    assets.mkdir()
    model_dir = Path(server.save_folder_name).resolve()
    files = {}
    for source in sorted(model_dir.glob('*.pt')):
        target = assets / source.name
        shutil.copy2(source, target)
        files[source.name] = {'sha256': digest(target), 'size': target.stat().st_size}
    expected = {f'Client_{c.id}_model.pt' for c in server.clients}
    expected.add('Server_global_protos.pt')
    if not expected.issubset(files):
        raise RuntimeError(f'Incomplete checkpoint assets: {sorted(expected - set(files))}')
    state_keys = ('Budget', 'round_logs', 'prev_global_protos', 'uploaded_ids',
                  'uploaded_weights', 'current_num_join_clients', 'rs_test_acc',
                  'rs_test_auc', 'rs_train_loss', 'amble_client_train_time',
                  'amble_client_step_time', '_paper_evaluations')
    state = {key: getattr(server, key) for key in state_keys if hasattr(server, key)}
    state.update({key: value for key, value in vars(server).items() if key.startswith('cumulative_')})
    checkpoint = {'format_version': 1, 'protocol': protocol(server),
                  'server_state': state,
                  'scheduler_state': {k: v for k, v in vars(server.scheduler).items() if k != 'args'},
                  'client_state': {c.id: client_state(c) for c in server.clients},
                  'rng': capture_rng(), 'boundary': boundary, 'files': files,
                  'assets_directory': assets.name,
                  'optimizer_lifecycle': 'fresh momentum-free SGD each local-training call; no inter-round state'}
    temporary = path.with_name(path.name + '.partial')
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)
    return str(path)


def restore_checkpoint(server, path):
    path = Path(path).resolve()
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('format_version') != 1 or checkpoint['protocol'] != protocol(server):
        raise ValueError('Checkpoint protocol differs from this run (including method, pruning, ALT, seed, beta/rho, split)')
    for client in server.clients:
        validate_client_state(client, checkpoint['client_state'][client.id])
    assets = path.parent / checkpoint['assets_directory']
    destination = Path(server.save_folder_name)
    destination.mkdir(parents=True, exist_ok=True)
    for name, record in checkpoint['files'].items():
        if Path(name).name != name:
            raise ValueError('Invalid checkpoint asset filename')
        source = assets / name
        if source.stat().st_size != record['size'] or digest(source) != record['sha256']:
            raise ValueError(f'Checkpoint model asset changed: {source}')
        shutil.copy2(source, destination / name)
    for key, value in checkpoint['server_state'].items():
        setattr(server, key, value)
    server.scheduler.__dict__.update(checkpoint['scheduler_state'])
    for client in server.clients:
        for key, value in checkpoint['client_state'][client.id].items():
            if key == '_pruner_original_channels':
                client.pruner._original_channels = dict(value)
            else:
                setattr(client, key, value)
        # The pruning training hook binds this existing pruner to the freshly
        # loaded model. Its construction-time model reference is not restored.
    restore_rng(checkpoint['rng'])
    return checkpoint['boundary']
