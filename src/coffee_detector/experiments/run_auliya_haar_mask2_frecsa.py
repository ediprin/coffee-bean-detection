"""One-arm exploratory cross-training-runtime screen; common Kaggle evaluation, no test."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

from coffee_detector.analysis.auliya_robusta_preflight import _sha256
from coffee_detector.auliya_mask2 import MASK2_ARM, CommonMaskGridValidator
from coffee_detector.auliya_haar_mask2_frecsa import FRECSA_ARM, HaarMask2FrecsaModel

FRECSA_PROTOCOL = "auliya-official-fold-a-haar-mask2-frecsa-kaggle-screen-v1"
from coffee_detector.experiments.compare_auliya_mask2 import _metrics, _report
from coffee_detector.experiments.prepare_auliya_official_fold import validate_official_fold
from coffee_detector.experiments.run_auliya_official_frequency import SCHEDULE, _ensure_runtime, trainer_for
from coffee_detector.experiments.run_auliya_robusta_frequency import _publish_file, _restore_results, _summarize_masks, _write_json

SCHEDULE_FRECSA = {**SCHEDULE, "mask_ratio": 2}
CONTROL_SHA = "454670887bb0ee7a941d43af92cda3f31279aa384bbbd682a4c71b6de2be1dcb"
FACTORIAL_SHA = "c85ae8945c07bc3bc71ccbe19b316ee23ccf1981968f535f4216448f6d1d644e"
MECHANISM = {"placement": "prototype_after_feat_fuse_before_Proto", "kernel": 7,
             "bias": .5, "residual": "tanh_zero_start_scalar", "semantic_native": True}


class FrecsaTrainer(trainer_for(MASK2_ARM)):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = HaarMask2FrecsaModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
        model = self.set_model_names_for_load(model)
        if weights is not None:
            model.load(weights)
        return model


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def reference_inputs(folder, factorial, data):
    checkpoint, report = _report(folder, MASK2_ARM, _sha256(data.parent / "official_fold_contract.json"))
    require(report["checkpoint_sha256"] == CONTROL_SHA, "Historical MASK2 checkpoint differs")
    require(_sha256(factorial) == FACTORIAL_SHA, "Historical factorial report SHA differs")
    prior = json.loads(factorial.read_text())
    require(prior["test_images_accessed"] is False and prior["evaluation_split"] == "val"
            and prior["checkpoint_sha256"][MASK2_ARM] == CONTROL_SHA
            and set(prior["grids"]) == {"2", "4"}, "Wrong historical factorial report")
    return {MASK2_ARM: (checkpoint, report)}, prior, _sha256(factorial)


def runtime_check(refs, device):
    historical = refs[MASK2_ARM][1]["run_contract"]
    require(device.isdecimal() and int(device) < torch.cuda.device_count(), "Select a CUDA GPU")
    actual = {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(int(device))}
    require(actual["gpu"] == historical["gpu"], "Use Tesla T4 for this screen")
    require(actual["torch"] in (historical["torch"], "2.11.0+cu130"),
            f"Unregistered runtime: {actual['torch']}")
    return {"historical_training": {k: historical[k] for k in actual},
            "candidate_training": actual, "common_evaluation": actual,
            "training_runtime_matched": all(actual[k] == historical[k] for k in actual)}


def candidate_contract(refs, prior_sha, runtime):
    base = refs[MASK2_ARM][1]["run_contract"]
    return {**base, **runtime["candidate_training"], "protocol": FRECSA_PROTOCOL,
            "arm": FRECSA_ARM, "schedule": SCHEDULE_FRECSA,
            "control_checkpoint_sha256": CONTROL_SHA, "factorial_sha256": prior_sha,
            "runtime_comparison": runtime, "frecsa_mechanism": MECHANISM}


def evaluate_grid(checkpoint, arm, data, device, stride, batch, tmp):
    model = YOLO(str(checkpoint), task="segment")
    require(model.model.frequency_arm == arm, "Wrong checkpoint arm")
    v = model.val(validator=CommonMaskGridValidator, data=str(data), split="val",
        imgsz=SCHEDULE["imgsz"], mask_ratio=stride, batch=batch, workers=0,
        device=device, plots=False, save_json=False, save_txt=False, project=tmp,
        name=f"{arm}_s{stride}")
    return _metrics(v)


def reevaluate_control(data, refs, prior, device, runtime):
    grids = {}
    checkpoint, _ = refs[MASK2_ARM]
    with TemporaryDirectory(prefix="frecsa-control-") as tmp:
        for stride, batch in ((4, SCHEDULE["batch"]), (2, 4)):
            now = evaluate_grid(checkpoint, MASK2_ARM, data, device, stride, batch, tmp)
            old = prior["grids"][str(stride)]["values"][MASK2_ARM]
            drift = {k: 100*(now[k]-v) for k,v in old.items() if isinstance(v,(int,float))}
            keys = ("mask_map50_95_18", "mask_ap90_18", "mask_ap95_18", "box_map50_95_21")
            grids[str(stride)] = {"batch": batch, "metrics": now, "historical_delta_pp": drift,
                                   "historical_reproduced_within_0_1pp": all(abs(drift[k]) <= .1 for k in keys)}
    return {"protocol": FRECSA_PROTOCOL, "runtime": runtime, "grids": grids,
            "checkpoint_sha256": CONTROL_SHA, "evaluation_split": "val", "test_images_accessed": False}


def audit_models(weights, names, device):
    source = YOLO(str(weights), task="segment").model
    models = []
    for cls in (trainer_for(MASK2_ARM), FrecsaTrainer):
        trainer = object.__new__(cls)
        trainer.data = {"nc": 21, "channels": 3, "names": dict(enumerate(names))}
        trainer.args = SimpleNamespace(cls_remap=True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SCHEDULE["seed"])
            models.append(trainer.get_model(source.yaml, source, verbose=False).eval())
    base, cand = models
    original, state = base.state_dict(), cand.state_dict()
    extra = set(state) - set(original)
    require(extra and all(".proto.recalibration." in k or k.endswith(".proto.mix") for k in extra),
            "Unexpected new state")
    require(all(k in state and torch.equal(v, state[k]) for k, v in original.items()),
            "Historical model state changed")
    params = sum(p.numel() for p in cand.parameters()) - sum(p.numel() for p in base.parameters())
    proto = cand.model[-1].proto
    channels = proto.feat_fuse.conv.out_channels
    require(params == 5 * channels + 1, "Unexpected FReCSA parameter count")
    x = torch.rand((2, 3, 96, 128), generator=torch.Generator().manual_seed(3))
    with torch.inference_mode():
        a, pa = base(x)[0]
        b, pb = cand(x)[0]
        require(torch.equal(a, b) and torch.equal(pa, pb) and pb.shape[-2:] == (48, 64),
                "Zero-start detector or masks differ")
    with TemporaryDirectory(prefix="frecsa-roundtrip-") as temp:
        path = Path(temp) / "audit.pt"
        torch.save({"model": cand, "train_args": {"task": "segment"}}, path)
        model = YOLO(str(path), task="segment").model.eval()
        with torch.inference_mode():
            z, pz = model(x)[0]
        require(model.frequency_arm == FRECSA_ARM and torch.equal(z, b) and torch.equal(pz, pb),
                "Checkpoint roundtrip differs")
    del base, model, source
    d = torch.device(f"cuda:{device}")
    cand = cand.to(d).train()
    cand.args = get_cfg(overrides={"task": "segment", "mask_ratio": 2})
    x = x.to(d)
    masks = torch.zeros((2, 48, 64), dtype=torch.uint8, device=d)
    masks[:, 12:36, 16:48] = 1
    batch = {"img": x, "batch_idx": torch.tensor([0, 1], device=d),
             "cls": torch.tensor([[0.], [1.]], device=d),
             "bboxes": torch.tensor([[.5,.5,.5,.5],[.5,.5,.5,.5]], device=d),
             "masks": masks, "sem_masks": masks.clone()}
    loss, _ = cand(batch)
    require(torch.isfinite(loss).all(), "Nonfinite zero-start loss")
    loss.sum().backward()
    def live(p):
        return p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(torch.count_nonzero(p.grad))
    require(live(proto.mix) and live(proto.detail.weight), "No mask or residual-gate gradient")
    cand.zero_grad(set_to_none=True)
    # Synthetic activation probe only; model is discarded, no optimizer step.
    with torch.no_grad():
        proto.mix.fill_(.1)
    loss, _ = cand(batch)
    require(torch.isfinite(loss).all(), "Nonfinite active loss")
    loss.sum().backward()
    require(any(live(p) for p in proto.recalibration.channel.parameters()) and
            any(live(p) for p in proto.recalibration.spatial.parameters()),
            "No active channel/spatial gradient")
    require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in cand.parameters()),
            "Nonfinite model gradient")
    return {"decision": "PASS", "added_parameters": params, "channels": channels,
            "parent_state_exact": True, "initial_outputs_exact": True,
            "checkpoint_roundtrip_exact": True, "gpu_gradients": True,
            "training_executed": False, "optimizer_step": False, "test_images_accessed": False}


def compare(data, inputs, control_eval, device, runtime):
    grids = {}
    with TemporaryDirectory(prefix="frecsa-compare-") as tmp:
        for stride, batch in ((4, SCHEDULE["batch"]), (2, 4)):
            a = control_eval["grids"][str(stride)]["metrics"]
            checkpoint, report = inputs[FRECSA_ARM]
            b = evaluate_grid(checkpoint, FRECSA_ARM, data, device, stride, batch, tmp)
            if stride == 4:
                require(abs(b["mask_map50_95_18"] - report["metrics"]["mask_map50_95_18"]) <= .001,
                        "Candidate stride-4 result not reproduced on same runtime")
            grids[str(stride)] = {"batch": batch, "values": {MASK2_ARM: a, FRECSA_ARM: b},
                "candidate_minus_control_pp": {k: 100*(b[k]-v) for k,v in a.items() if isinstance(v,(int,float))}}
    fine, coarse = (grids[s]["candidate_minus_control_pp"] for s in ("2","4"))
    checks = {
        "fine_macro_gain_ge_0_5pp": fine["mask_map50_95_18"] >= .5,
        "fine_ap95_gain_ge_1pp": fine["mask_ap95_18"] >= 1.,
        "fine_bottom3_nonnegative": fine["bottom3_mask_ap50_95_18"] >= 0.,
        "fine_worst_not_below_minus_1pp": fine["worst_mask_ap50_95_18"] >= -1.,
        "canonical_macro_not_below_minus_0_5pp": coarse["mask_map50_95_18"] >= -.5,
        "canonical_bottom3_not_below_minus_1pp": coarse["bottom3_mask_ap50_95_18"] >= -1.,
        "canonical_worst_not_below_minus_1pp": coarse["worst_mask_ap50_95_18"] >= -1.,
        "canonical_box_not_below_minus_0_5pp": coarse["box_map50_95_21"] >= -.5}
    return {"protocol": FRECSA_PROTOCOL, "evaluation_split": "val", "grids": grids,
            "screen_checks": checks, "decision": "KEEP_EXPLORATORY" if all(checks.values()) else "FAIL_STOP",
            "runtime": runtime, "control_reevaluation": control_eval,
            "causal_architecture_claim_allowed": False,
            "interpretation": "Screen only; if training runtimes differ, matched retraining is required for attribution.",
            "checkpoint_sha256": {arm:r["checkpoint_sha256"] for arm,(_,r) in inputs.items()},
            "comparison_training_executed": False, "test_images_accessed": False}


def train(development, data, weights, output, device, refs, prior_sha, runtime):
    contract=candidate_contract(refs,prior_sha,runtime)
    require(device.isdecimal() and int(device)<torch.cuda.device_count(),'Gunakan GPU CUDA')
    require(contract['torch']==str(torch.__version__) and contract['gpu']==torch.cuda.get_device_name(int(device)),
            f"Runtime harus sama dengan kontrak kandidat: torch={contract['torch']}, GPU={contract['gpu']}")
    folder=output/FRECSA_ARM
    last,best=(folder/'weights'/f'{name}.pt' for name in ('last','best'))
    marker,progress,result=(folder/name for name in ('run_contract.json','progress.json','validation_result.json'))
    last.parent.mkdir(parents=True,exist_ok=True)
    lock=folder/'.active_run'
    with lock.open('x',encoding='utf-8') as f:
        f.write('Only one active session for HAAR_MASK2_FRECSA\n')
    try:
        if marker.exists():
            require(json.loads(marker.read_text())==contract,'Kontrak resume berbeda')
        else:
            require(not any(p.exists() for p in (progress,last,best,result)),'Output lama tidak memiliki kontrak')
            _write_json(marker,contract)
        if result.exists():
            candidate=result_report(folder,contract)
            return best,candidate
        with TemporaryDirectory(prefix='haar-mask2-frecsa-training-') as temp:
            local=Path(temp)/FRECSA_ARM
            local_last,local_best=(local/'weights'/f'{name}.pt' for name in ('last','best'))
            local_last.parent.mkdir(parents=True)
            state=json.loads(progress.read_text()) if progress.is_file() else {}
            require(last.exists()==bool(state) and best.exists()==bool(state),'Pasangan checkpoint resume belum lengkap')
            if state:
                for src,dst in ((last,local_last),(best,local_best)):
                    require(_sha256(src)==state[f'{src.stem}_sha256'],'SHA checkpoint resume berbeda')
                    shutil.copyfile(src,dst)
                model=YOLO(str(local_last),task='segment')
                ckpt=model.ckpt
                require(model.model.frequency_arm==FRECSA_ARM and ckpt['epoch']+1==state['epoch']
                        and ckpt.get('optimizer') is not None
                        and all(ckpt['train_args'].get(k)==v for k,v in SCHEDULE_FRECSA.items()),'Resume bukan run yang sama')
                _restore_results(local/'results.csv',ckpt.get('train_results',{}))
            else:
                model=YOLO(str(weights),task='segment')
            if not state.get('training_complete'):
                best_sha=state.get('best_sha256')
                def publish(trainer):
                    nonlocal best_sha
                    require(all(getattr(trainer.args,k)==v for k,v in SCHEDULE_FRECSA.items()),'Jadwal training berubah')
                    _publish_file(trainer.last,last)
                    if trainer.best_fitness==trainer.fitness or best_sha is None:
                        _publish_file(trainer.best,best)
                        best_sha=_sha256(trainer.best)
                    _publish_file(trainer.csv,folder/'results.csv')
                    _write_json(progress,{'epoch':trainer.epoch+1,'maximum_epochs':SCHEDULE['epochs'],
                        'training_complete':bool(trainer.stop),'last_sha256':_sha256(trainer.last),'best_sha256':best_sha})
                    if __import__('os').environ.get('COFFEE_RCLONE_CONFIG'):
                        from coffee_detector.kaggle_drive_backup import backup_epoch
                        try:
                            backup_epoch(output, FRECSA_ARM)
                        except Exception as exc:
                            print(f'DRIVE BACKUP FAILED (local checkpoint retained): {type(exc).__name__}', flush=True)
                model.add_callback('on_model_save',publish)
                model.train(trainer=FrecsaTrainer,data=str(data),save_dir=str(local),
                            resume=str(local_last) if state else False,device=device,plots=False,**SCHEDULE_FRECSA)
            state=json.loads(progress.read_text())
            require(state['training_complete'] and _sha256(local_best)==state['best_sha256'],'Best checkpoint belum final')
            candidate=YOLO(str(local_best),task='segment')
            require(candidate.model.frequency_arm==FRECSA_ARM,'Wrong best checkpoint arm')
            v=candidate.val(validator=CommonMaskGridValidator,mask_ratio=4,data=str(data),split='val',
                imgsz=SCHEDULE['imgsz'],batch=SCHEDULE['batch'],workers=SCHEDULE['workers'],device=device,project=str(local),plots=False)
            report={'arm':FRECSA_ARM,'completed_epochs':state['epoch'],'evaluation_split':'val','run_contract':contract,
                    'metrics':_summarize_masks(v.seg,v.names),'checkpoint_sha256':state['best_sha256'],'test_images_accessed':False}
        _write_json(result,report)
        return best,report
    finally:
        lock.unlink(missing_ok=True)


def result_report(folder, contract):
    result=json.loads((folder/'validation_result.json').read_text())
    require(result['arm']==FRECSA_ARM and result['run_contract']==contract and result['evaluation_split']=='val'
        and result['test_images_accessed'] is False and result['checkpoint_sha256']==_sha256(folder/'weights/best.pt'),
        'Laporan HAAR_MASK2_FRECSA tidak cocok')
    return result




def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("development","weights","control","factorial","output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--device", default="0")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--authorize-training", action="store_true")
    mode.add_argument("--compare-only", action="store_true")
    args = p.parse_args()
    _ensure_runtime(args.weights)
    data = validate_official_fold(args.development.resolve())
    refs, prior, prior_sha = reference_inputs(args.control, args.factorial, data)
    runtime = runtime_check(refs, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps(runtime, indent=2), flush=True)
    if not args.compare_only:
        names = json.loads((data.parent/"official_fold_contract.json").read_text())["names"]
        audit = audit_models(args.weights, names, args.device)
        audit["protocol"] = FRECSA_PROTOCOL
        audit["runtime"] = runtime
        _write_json(args.output/"static_audit.json", audit)
        print(json.dumps(audit, indent=2), flush=True)
        control_eval = reevaluate_control(data, refs, prior, args.device, runtime)
        _write_json(args.output/"control_reevaluation.json", control_eval)
        print(json.dumps(control_eval, indent=2), flush=True)
        if not args.authorize_training:
            return
        best, report = train(args.development, data, args.weights, args.output, args.device, refs, prior_sha, runtime)
    else:
        folder = args.output/FRECSA_ARM
        report = result_report(folder, candidate_contract(refs, prior_sha, runtime))
        control_eval = reevaluate_control(data, refs, prior, args.device, runtime)
        _write_json(args.output/"control_reevaluation.json", control_eval)
        best = folder/"weights/best.pt"
    value = compare(data, {**refs, FRECSA_ARM:(best,report)}, control_eval, args.device, runtime)
    _write_json(args.output/"paired_validation.json", value)
    print(json.dumps(value, indent=2), flush=True)

if __name__ == "__main__":
    main()
