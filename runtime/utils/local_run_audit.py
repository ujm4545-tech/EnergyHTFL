"""Audit instrumentation only: no optimizer/model changes."""
import hashlib,json,os,time
from pathlib import Path
import torch
def initial_manifest(server):
    destination=os.environ.get("HTFL_INITIAL_MODEL_MANIFEST")
    if not destination:return
    records={}
    for client in server.clients:
        path=Path(server.save_folder_name)/(client.role+"_model.pt")
        model=torch.load(path,map_location="cpu",weights_only=False)
        h=hashlib.sha256()
        for name,tensor in sorted(model.state_dict().items()):
            h.update(name.encode());h.update(str(tensor.dtype).encode());h.update(str(tuple(tensor.shape)).encode())
            h.update(tensor.detach().contiguous().numpy().tobytes())
        records[str(client.id)]={"state_sha256":h.hexdigest(),"parameters":sum(p.numel() for p in model.parameters())}
        del model
    payload={"seed":server.run_seed,"clients":records,"feature_dim":server.args.feature_dim,
             "loss_definition":"original_Oct27_per_example_prototype_MSE"}
    dst=Path(destination);dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print("[LocalAudit] Initial model fingerprints saved:",destination,flush=True)
def client_done(stat):
    path=os.environ.get("HTFL_LOCAL_PROGRESS_PATH")
    if path:
        selected={key:stat.get(key) for key in ["global_round","client_id","completed_local_epochs",
          "train_time_sec","training_energy_j","client_energy_j","pruned_this_round",
          "prune_sparsity","stopped_early","stop_reason","model_state_finite"]}
        selected["utc_timestamp"]=time.time()
        dst=Path(path);dst.parent.mkdir(parents=True,exist_ok=True)
        with dst.open("a",encoding="utf-8") as fp:fp.write(json.dumps(selected)+"\n")
    reason=str(stat.get("stop_reason",""))
    if "nonfinite" in reason or stat.get("model_state_finite") in [0,False]:
        raise RuntimeError(f"Nonfinite training detected for client {stat.get('client_id')}: {reason}")

