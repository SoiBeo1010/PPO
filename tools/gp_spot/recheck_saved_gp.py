"""Validate the saved S4 candidate on the original evaluation set and loads."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ot_ppo import config
from ot_ppo.predict.pwait.gp_spot_model import GPSpotModel, GP_SPOT_FEATURES
from tools.gp_spot.train_gp_spot import _bench_predict_fast, _stratified_val_split, Z80, Z95


def main():
    data = config.DATA_PROCESSED_DIR / "gp_spot_v9"
    path = config.MODELS_DIR / "gp_spot/gp_spot_tau_v9.joblib"
    fit_report = (config.RESULTS_DIR / "step5_gp_spot/v9_gp_train_report.md").read_text(encoding="utf8")
    for file in (path, data / "gp_spot_train.csv", data / "gp_spot_val.csv"):
        if hashlib.sha256(file.read_bytes()).hexdigest() not in fit_report:
            raise ValueError(f"File differs from the S4 fit report: {file}")
    _, ev = _stratified_val_split(pd.read_csv(data / "gp_spot_val.csv"), seed=0)
    X = ev[GP_SPOT_FEATURES].values
    sizes = np.ceil(np.percentile(pd.read_csv(data / "_pool_spot_val.csv").n_unique_feat_at_t,[50,90])).astype(int)
    with threadpool_limits(limits=1, user_api="blas"):
        model = GPSpotModel.load(path)
        mean, sd = model.predict_fast(X)
        m_ref, sd_ref = model.gp.predict(model.scaler.transform(X), return_std=True)
        diff = max(abs(mean-m_ref).max(), abs(sd-sd_ref).max())
        times = [_bench_predict_fast(model,np.tile(X,((n+len(X)-1)//len(X),1))[:n],100)[0] for n in sizes]
    residual = abs(np.log1p(ev.tau_real)-mean)
    covered = residual <= Z95*sd*model.kappa
    rmse = np.mean((np.maximum(0.,np.expm1(mean))-ev.tau_real)**2)**.5
    passed = (rmse < np.mean((ev.tau_plan-ev.tau_real)**2)**.5 and rmse <= 4
              and .936 <= covered.mean() <= .964 and covered.groupby(ev.instance_id).mean().min() >= .90
              and (residual <= Z80*sd*model.kappa).mean() >= .78 and diff <= 1e-8
              and times[0] <= 15 and times[1] <= 30)
    print(json.dumps(dict(rows=len(X),mean_ms=times,batch_sizes=sizes.tolist(),max_error=float(diff),
                          rmse=float(rmse),coverage95=float(covered.mean()),passed=bool(passed))))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
