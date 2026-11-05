"""Run the packaged energy-aware federated-learning experiments."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
METHODS = ('fedproto', 'pasp', 'eats', 'pasp_eats')


def source_fingerprint():
    paths = [ROOT/'run.py', ROOT/'evaluate.py', *sorted((ROOT/'runtime').rglob('*.py'))]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def environment_versions():
    return {name: importlib.metadata.version(name) for name in
            ('torch', 'torchvision', 'numpy', 'zeus-ml', 'nvidia-ml-py')}


def resolve_gpu_uuid(device_id):
    import pynvml as nv
    nv.nvmlInit()
    try:
        handle = (nv.nvmlDeviceGetHandleByIndex(int(device_id)) if str(device_id).isdigit()
                  else nv.nvmlDeviceGetHandleByUUID(str(device_id).encode()))
        if nv.nvmlDeviceGetComputeRunningProcesses(handle):
            raise RuntimeError('Selected GPU has an active compute process. Use an idle GPU for comparable energy measurements.')
        value = nv.nvmlDeviceGetUUID(handle)
        return value.decode() if isinstance(value, bytes) else value
    finally:
        nv.nvmlShutdown()


def check_initialization(cli, method):
    record = read_json(cli.output/method/'initial_model_manifest.json')
    required = {str(i) for i in range(cli.config_values['num_clients'])}
    if record.get('seed') != cli.config_values['seed'] or set(record.get('clients', {})) != required:
        raise ValueError(f'{method}: incomplete initial model manifest')
    compared = []
    for other in METHODS:
        path = cli.output/other/'initial_model_manifest.json'
        if path.exists():
            reference = read_json(path)
            if reference.get('seed') != record['seed'] or reference.get('clients') != record['clients']:
                raise ValueError(f'Initial models differ between {method} and {other}')
            compared.append(other)
    write_json(cli.output/method/'initialization_check.json',
               dict(passed=True, clients=len(required), compared_methods=compared))


def atomic_replace(source, destination, **kwargs):
    deadline = time.monotonic() + 60
    while True:
        try:
            return ORIGINAL_REPLACE(source, destination, **kwargs)
        except OSError as exc:
            if os.name != 'nt' or getattr(exc, 'winerror', None) not in (5, 32, 33) or time.monotonic() >= deadline:
                raise
            time.sleep(.1)


ORIGINAL_REPLACE = os.replace


def worker():
    os.replace = atomic_replace
    sys.argv = [str(ROOT/'runtime/main.py'), *sys.argv[2:]]
    sys.path.insert(0, str(ROOT/'runtime'))
    runpy.run_path(str(ROOT/'runtime/main.py'), run_name='__main__')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    atomic_replace(temporary,path)


def stage_result(path, cycles, testing=False):
    result=read_json(path)
    expected='final_test_complete' if testing else 'stage_complete'
    if result.get('status') != expected or result.get('completed_training_cycles') != cycles:
        raise ValueError(f'Unexpected stage result: {path}')
    accuracy=result.get('test_accuracy' if testing else 'validation_accuracy')
    if not isinstance(accuracy,(int,float)) or not 0<=accuracy<=1:
        raise ValueError(f'Invalid accuracy: {path}')
    return result


def validate_data(cli):
    """Verify the actual arrays before either fresh training or continuation."""
    from prepare_data import load_manifest, verify_file, client_file, MANIFEST
    manifest=load_manifest()
    base=cli.data_root/cli.config_values['dataset']
    for entry in manifest['clients']:
        verify_file(client_file(base,entry),entry)
    if (base/'config.json').read_bytes()!=manifest['original_partition_config_json'].encode('utf-8'):
        raise ValueError('Prepared partition configuration differs from the fixed source.')
    cli.partition_manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    print('Verified all 100 client files against the fixed partition manifest.',flush=True)


def launch(cli, method, folder, end, resume, final=False):
    env={k:v for k,v in os.environ.items() if not k.startswith(('HTFL_','EATS_'))}
    env.update(CUDA_VISIBLE_DEVICES=str(cli.device_id),CUDA_DEVICE_ORDER='PCI_BUS_ID',
               ZEUS_GPU_INDEX='0',PYTHONHASHSEED=str(cli.config_values['seed']),
               PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               KMP_DUPLICATE_LIB_OK='TRUE',HTFL_ENERGY_STRICT='1',
               ENERGY_METER_MIN_WINDOW_SEC='0.5',
               EATS_SPLIT_MANIFEST=str(ROOT/'configs/eval_split.json'),
               EATS_EVAL_SPLIT='test' if final else 'validation',
               EATS_STAGE_END=str(end),EATS_CHECKPOINT_PATH=str(folder/f'stage{end}.pt'),
               HTFL_ENERGY_WINDOW_LOG=str(folder/'energy_windows.jsonl'),
               HTFL_LOCAL_PROGRESS_PATH=str(folder/'progress.jsonl'))
    env.update(HTFL_EXPECTED_GPU_UUID=cli.gpu_uuid,
               HTFL_INITIAL_MODEL_MANIFEST=str(folder/'initial_model_manifest.json'))
    if resume:
        env['EATS_RESUME_PATH']=str(resume)
    if final:
        env.update(EATS_FINAL_TEST='1',EATS_FINAL_TEST_OUTPUT=str(folder/'final_test.json'))
    command=[sys.executable,'-B',str(ROOT/'run.py'),'--worker',
             '--config',str(cli.config),'--method',method,'--output',str(folder),
             '--data-root',str(cli.data_root),'--device-id',str(cli.device_id)]
    label=f'test{end}' if final else f'stage{end}'
    log=folder/f'{label}_{time.time_ns()}.log'
    print(f'{method}: {label}; log: {log}',flush=True)
    with log.open('xb') as stream:
        child=subprocess.Popen(command,cwd=ROOT/'runtime',env=env,stdout=stream,
                               stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            code=child.wait()
        except KeyboardInterrupt:
            child.terminate();child.wait()
            raise
    if code:
        raise RuntimeError(f'{method}/{label} failed. See {log}; use --resume after fixing the cause.')
    result_path=folder/('final_test.json' if final else f'stage{end}.pt.result.json')
    result=stage_result(result_path,end,final)
    key='test_accuracy' if final else 'validation_accuracy'
    print(f'{method}: {key}={100*result[key]:.2f}%',flush=True)


def run_method(cli, method):
    folder=cli.output/method
    fingerprint={'method':method,'configuration':cli.config_values,
                 'evaluation_indices_sha256':hashlib.sha256((ROOT/'configs/eval_split.json').read_bytes()).hexdigest(),
                 'partition_manifest_sha256':cli.partition_manifest_sha256,
                 'source_sha256':source_fingerprint(),
                 'runtime_versions':environment_versions(), 'gpu_uuid':cli.gpu_uuid}
    snapshot=folder/'run_config.json'
    if folder.exists() and any(folder.iterdir()):
        if not cli.resume:
            raise FileExistsError(f'{folder} exists. Use --resume or a fresh --output.')
        if not snapshot.is_file() or read_json(snapshot)!=fingerprint:
            raise ValueError('Cannot resume: method, configuration, data, runtime source/version or GPU differs. Use a fresh output for the updated protocol.')
    else:
        folder.mkdir(parents=True,exist_ok=True)
        write_json(snapshot,fingerprint)
    rounds=int(cli.config_values['global_rounds'])
    if (folder/'final_test.json').exists():
        stage_result(folder/'final_test.json',rounds,True)
        print(f'{method}: already complete; unchanged.')
        return
    last=0;checkpoint=None
    for result in folder.glob('stage*.pt.result.json'):
        n=int(result.name.split('.')[0][5:])
        path=folder/f'stage{n}.pt'
        if path.is_file():
            stage_result(result,n)
            if n>last:last,checkpoint=n,path
    if cli.resume and last==0 and (folder/'models').exists():
        raise RuntimeError('No completed checkpoint exists. Keep this run as evidence and choose a fresh --output.')
    if last>rounds:
        raise ValueError('Checkpoint exceeds configured training rounds.')
    endpoints=sorted(set([min(3,rounds),*range(10,rounds+1,10),rounds]))
    if last:
        check_initialization(cli,method)
    for end in endpoints:
        if end<=last:continue
        dest=folder/f'stage{end}.pt'
        if dest.exists() or dest.with_name(dest.name+'.assets').exists():
            raise FileExistsError(f'Incomplete checkpoint output requires inspection: {dest}')
        launch(cli,method,folder,end,checkpoint)
        check_initialization(cli,method)
        last,checkpoint=end,dest
    launch(cli,method,folder,rounds,checkpoint,final=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',choices=(*METHODS,'all'),default='pasp_eats')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/default.json')
    parser.add_argument('--data-root',type=Path,default=ROOT/'data')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs')
    parser.add_argument('--device-id',default='0')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--check',action='store_true',help='Check configuration/imports without training or GPU work')
    cli=parser.parse_args()
    cli.config=cli.config.resolve();cli.data_root=cli.data_root.resolve();cli.output=cli.output.resolve()
    cli.config_values=read_json(cli.config)
    methods=METHODS if cli.method=='all' else (cli.method,)
    if cli.check:
        for method in methods:
            command=[sys.executable,'-B',str(ROOT/'runtime/main.py'),'--config',str(cli.config),
                     '--method',method,'--output',str(cli.output/method),
                     '--data-root',str(cli.data_root),'--device','cpu','--check']
            result=subprocess.run(command,cwd=ROOT/'runtime',capture_output=True,text=True,
                                  env={**os.environ,'PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'1'})
            if result.returncode:
                raise RuntimeError(result.stderr or result.stdout)
            checked=json.loads(result.stdout)
            assert checked['cuda_initialized'] is False
            print(f'{method}: configuration and runtime imports OK (no GPU initialized).')
        print('Data present:',(cli.data_root/cli.config_values['dataset']/'train/0.npz').is_file())
        return
    validate_data(cli)
    cli.gpu_uuid=resolve_gpu_uuid(cli.device_id)
    cli.output.mkdir(parents=True,exist_ok=True)
    lock=cli.output/'run.lock'
    with lock.open('x',encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    try:
        for method in methods:
            run_method(cli,method)
        # Re-evaluate frozen checkpoints only after training every requested arm.
        # This does not feed full-pool scores back into learning or scheduling.
        subprocess.run([sys.executable,'-B',str(ROOT/'evaluate.py'),
                        '--input',str(cli.output),'--data-root',str(cli.data_root),
                        '--method',cli.method,'--device-id',str(cli.device_id)],check=True)
    finally:
        lock.unlink(missing_ok=True)
    print(f'Done. Plot with: python plot.py --input "{cli.output}"')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':worker()
    else:main()
