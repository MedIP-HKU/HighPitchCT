"""Small asymmetric synthetic cylinder: real CUDA preparation and metric smoke test."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import prepare
import evaluate
from highpitch.fbp import build_projector


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",type=Path,required=True)
    args=parser.parse_args()
    out=args.out_dir.resolve()
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(nx=32,ny=32,dx=1.,dy=1.,nu=48,nView=32,du=2.)
    bundle=out/"fan_geometry.npz"
    np.savez(bundle,g2d_meta=json.dumps(meta),g2d_viewAngles=np.arange(32,dtype=np.float32)*2*np.pi/32,
             g2d_uOfst=np.array([0.]),g2d_SAD=np.array([500.]),g2d_SDD=np.array([1000.]))
    yy,xx=np.mgrid[:32,:32];xx=xx-15.5;yy=yy-15.5
    phantom=np.zeros((32,32),np.float32)
    phantom[xx**2+yy**2<11**2]=.0192
    phantom[(xx-4)**2+(yy+3)**2<3**2]=.045
    with torch.inference_mode():
        fan=build_projector(bundle,torch.device("cuda:0"),"DD")(torch.from_numpy(phantom)[None,None].cuda())[0,0].cpu().numpy()
    v=(np.arange(8)-3.5)*2
    data=fan[np.arange(64)%32,None,:]*np.sqrt(1+(v/1000.)**2)[None,:,None]
    np.save(out/"projections.npy",data.astype(np.float32))
    np.save(out/"source_z_mm.npy",10+np.arange(64)*.25)
    mask=np.broadcast_to(xx**2+yy**2<10**2,(8,32,32)).copy()
    np.save(out/"body.npy",mask)
    cfg=json.loads((Path(__file__).resolve().parents[1]/"configs/prepare_example.json").read_text())
    cfg.update(case="synthetic",out_dir="prepared",geometry_bundle="fan_geometry.npz",mask_npy="body.npy")
    cfg["input"]["projections"]["path"]="projections.npy"
    cfg["input"]["rebin"]["z_positions_npy"]="source_z_mm.npy"
    cfg["reference"]=dict(cfg["input"],boundary_extrapolation=False,short_scan_weighting=False)
    path=out/"prepare.json";path.write_text(json.dumps(cfg,indent=2))
    record=prepare.prepare(path)
    prediction=out/"initial_fbp/synthetic";prediction.mkdir(parents=True)
    np.save(prediction/"prediction.npy",np.load(record["input_hu_npy"]))
    coverage=np.zeros(8,bool);coverage[1:7]=True;np.save(prediction/"coverage.npy",coverage)
    np.save(prediction/"z_positions_mm.npy",np.load(record["z_positions_mm_npy"]))
    report=evaluate.evaluate_cohort(out/"prepared/synthetic/manifest.jsonl",prediction.parent)
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(complete=True,manifest=str(out/"prepared/synthetic/manifest.jsonl"),metrics=report["mean"])))


if __name__=="__main__":
    main()
