"""Re-evaluate saved checkpoints on the original client evaluation pool.

No training or scheduler updates occur. Extra evaluation energy is recorded
separately from the training/validation energy used on the plot's x-axis.
Only load trusted checkpoints produced by this runtime.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from run import METHODS, ROOT, read_json, write_json, source_fingerprint, resolve_gpu_uuid


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def evaluate_stage(folder, stage, split, meter, device='cuda:0'):
    import torch
    from flcore.clients.clientprotopru import clientProtopru
    from flcore.servers.serverbase import Server

    checkpoint = folder/f'stage{stage}.pt'
    stage_result = read_json(folder/f'stage{stage}.pt.result.json')
    if stage_result.get('status') != 'stage_complete' or stage_result['completed_training_cycles'] != stage:
        raise ValueError(f'Incomplete checkpoint: {checkpoint}')
    destination = folder/'full_pool'
    destination.mkdir(exist_ok=True)
    result_file = destination/f'stage{stage}.json'
    fingerprint = dict(checkpoint_sha256=digest(checkpoint), source_sha256=source_fingerprint(),
                       split_sha256=digest(ROOT/'configs/eval_split.json'),
                       partition_sha256=digest(ROOT/'data/partition_manifest.json.gz'))
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if saved.get('format_version') != 1 or saved['boundary']['round'] != stage:
        raise ValueError('Checkpoint boundary does not match the requested stage')
    protocol = saved['protocol']
    if protocol['dataset'] != 'Cifar10' or protocol['num_clients'] != len(split['clients']):
        raise ValueError('Checkpoint and fixed data protocol differ')
    assets = (checkpoint.parent/saved['assets_directory']).resolve()
    if assets != checkpoint.with_name(checkpoint.name+'.assets').resolve():
        raise ValueError('Unexpected checkpoint asset directory')
    names = [f'Client_{cid}_model.pt' for cid in range(protocol['num_clients'])]+['Server_global_protos.pt']
    expected = {name: saved['files'][name]['sha256'] for name in names}
    for name, sha in expected.items():
        if digest(assets/name) != sha:
            raise ValueError(f'Checkpoint asset mismatch: {name}')
    if result_file.exists():
        result = read_json(result_file)
        if result.get('status') != 'complete' or result.get('fingerprint') != fingerprint:
            raise ValueError(f'Existing evaluation differs; preserve it and use a fresh output: {result_file}')
        return result
    # Use precisely the existing client evaluator, without constructing models,
    # optimizers, pruners, or training clients. Frozen assets remain read-only.
    clients = []
    for cid in range(protocol['num_clients']):
        client = clientProtopru.__new__(clientProtopru)
        client.id = cid
        client.role = f'Client_{cid}'
        client.save_folder_name = str(assets)
        client.device = device
        client.dataset = protocol['dataset']
        client.batch_size = protocol['batch_size']
        client.few_shot = 0
        client.num_classes = 10
        client.normalize_proto_eval = bool(protocol['normalize_proto_eval'])
        client.enable_finite_checks = True
        client.loss_mse = torch.nn.MSELoss()
        clients.append(client)
    os.environ.pop('EATS_SPLIT_MANIFEST', None)
    os.environ.pop('EATS_EVAL_SPLIT', None)
    torch.cuda.synchronize()
    label = f'full_pool_stage{stage}'
    meter.begin(label)
    started = time.perf_counter()
    ids, counts, correct, _ = Server.test_metrics(SimpleNamespace(clients=clients))
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    energy = meter.end(label)
    if len(ids) != len(clients) or set(ids) != set(range(len(clients))):
        raise ValueError('Evaluation returned incomplete or duplicated client coverage')
    for cid, count in zip(ids, counts):
        if count != split['clients'][str(cid)]['original_count']:
            raise ValueError(f'Evaluation sample count mismatch for client {cid}')
    for name, sha in expected.items():
        if digest(assets/name) != sha:
            raise ValueError(f'Evaluation modified an immutable asset: {name}')
    if digest(checkpoint) != fingerprint['checkpoint_sha256']:
        raise ValueError('Evaluation modified the checkpoint')
    total, hits = int(sum(counts)), int(sum(correct))
    result = dict(status='complete', evaluation='original_full_pool',
                  completed_training_cycles=stage, total_correct=hits, total_samples=total,
                  accuracy_pct=100*hits/total,
                  training_validation_gpu_energy_j=stage_result['accuracy_cumulative_system_energy_j'],
                  evaluation_gpu_energy_j=energy['total_energy_j'], evaluation_seconds=elapsed,
                  gpu_identity=meter.gpu_identity, training_performed=False,
                  checkpoint_assets_unchanged=True, fingerprint=fingerprint)
    with (destination/f'stage{stage}_clients.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow(['client_id','correct','samples'])
        writer.writerows((i,int(c),int(n)) for i,c,n in zip(ids,correct,counts))
    write_json(result_file,result)
    print(f'{folder.name}: full pool, round {stage}, accuracy={result["accuracy_pct"]:.2f}%',flush=True)
    return result


def child(cli):
    sys.path.insert(0,str(ROOT/'runtime'))
    import torch
    from main import set_seed
    from utils.energy_utils import EnergyMeter
    folder=cli.input/cli.method
    config=read_json(folder/'run_config.json') if (folder/'run_config.json').exists() else None
    if config and config.get('source_sha256') != source_fingerprint():
        raise ValueError('Saved training source differs from the current evaluator/runtime')
    set_seed(int(config['configuration']['seed']) if config else 0)
    torch.set_num_threads(1)
    split=read_json(ROOT/'configs/eval_split.json')
    meter=EnergyMeter('cuda:0',enabled=True)
    paths=sorted(folder.glob('stage*.pt.result.json'),key=lambda p:int(p.name.split('.')[0][5:]))
    if not paths:
        raise ValueError(f'No saved checkpoints in {folder}')
    if cli.final_only:
        paths=paths[-1:]
    for path in paths:
        evaluate_stage(folder,int(path.name.split('.')[0][5:]),split,meter)


def summarize(root,methods):
    rows=[]
    for method in methods:
        folder=root/method
        final=read_json(folder/'final_test.json')
        n=final['completed_training_cycles']
        full=read_json(folder/'full_pool'/f'stage{n}.json')
        rows.append(dict(method=method,completed_rounds=n,
                         full_pool_accuracy_pct=full['accuracy_pct'],full_pool_samples=full['total_samples'],
                         heldout_accuracy_pct=100*final['test_accuracy'],heldout_samples=final['test_samples'],
                         training_validation_gpu_energy_kj=final['training_and_validation_energy_j']/1000))
    with (root/'comparison.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'outputs')
    parser.add_argument('--data-root',type=Path,default=ROOT/'data')
    parser.add_argument('--method',choices=(*METHODS,'all'),default='all')
    parser.add_argument('--device-id',default='0')
    parser.add_argument('--final-only',action='store_true',help='Evaluate only the final saved checkpoint')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    cli=parser.parse_args()
    cli.input=cli.input.resolve();cli.data_root=cli.data_root.resolve()
    if cli.worker:
        return child(cli)
    from run import validate_data
    cli.config_values=read_json(ROOT/'configs/default.json')
    validate_data(cli)
    methods=METHODS if cli.method=='all' else (cli.method,)
    gpu_uuid=resolve_gpu_uuid(cli.device_id)
    for method in methods:
        if not (cli.input/method/'final_test.json').is_file():
            raise ValueError(f'{method} training is incomplete; full-pool evaluation runs after training')
    for method in methods:
        folder=cli.input/method
        (folder/'full_pool').mkdir(exist_ok=True)
        env={k:v for k,v in os.environ.items() if not k.startswith(('HTFL_','EATS_'))}
        env.update(CUDA_VISIBLE_DEVICES=str(cli.device_id),CUDA_DEVICE_ORDER='PCI_BUS_ID',ZEUS_GPU_INDEX='0',
                   HTFL_EXPECTED_GPU_UUID=gpu_uuid,HTFL_DATA_ROOT=str(cli.data_root),HTFL_ENERGY_STRICT='1',
                   ENERGY_METER_MIN_WINDOW_SEC='0.5',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONUTF8='1',
                   PYTHONIOENCODING='utf-8',HTFL_ENERGY_WINDOW_LOG=str(folder/'full_pool/energy_windows.jsonl'))
        command=[sys.executable,'-B',str(ROOT/'evaluate.py'),'--worker','--input',str(cli.input),
                 '--data-root',str(cli.data_root),'--method',method]
        if cli.final_only:command.append('--final-only')
        with (folder/'full_pool'/f'evaluate_{time.time_ns()}.log').open('xb') as log:
            outcome=subprocess.run(command,cwd=ROOT/'runtime',env=env,stdout=log,stderr=subprocess.STDOUT)
        if outcome.returncode:
            raise RuntimeError(f'{method} evaluation failed; see {log.name}')
    summarize(cli.input,methods)
    print(f'Full-pool evaluations complete: {cli.input/"comparison.csv"}')


if __name__=='__main__':
    main()
