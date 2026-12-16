"""Balanced sampling and update-boundary resume, using the production PPO loop."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ot_ppo.env.plan_env import F_PLAN
from ot_ppo.ppo import train
from ot_ppo.ppo.config_ppo import PPOConfig
from ot_ppo.scenario.providers import FileScenarioProvider


def small_provider():
    provider = FileScenarioProvider(".")
    provider._loaded_split = "train"
    for i in range(4):
        for j in range(11):
            sid = f"I{i}_{j}"
            provider._bank_rows[sid] = SimpleNamespace(instance_id=f"I{i}",scenario_id=sid)
            provider._train_order.append(sid)
    return provider


def test_balanced_rollouts_across_pass_boundary():
    provider = small_provider()
    rng = np.random.default_rng(10)
    first = provider.sample_train_rollout(rng)
    second = provider.sample_train_rollout(rng)
    for rollout in (first,second):
        assert len({s.scenario_id for s in rollout}) == 32
        assert Counter(s.instance_id for s in rollout) == {f"I{i}":8 for i in range(4)}
    assert {s.scenario_id for s in first+second} == set(provider._train_order)


def test_resume_after_two_updates_matches_uninterrupted(monkeypatch, tmp_path):
    class Provider(FileScenarioProvider):
        def load_bank(self, bank, split):
            self.__dict__.update(small_provider().__dict__)
            self._loaded_split = split
            if split == "val":
                self._train_order = (self._train_order * 4)[:160]
            return self

    class OneStepEnv:
        f_row, d_dim = F_PLAN + 3, 202
        def __init__(self,*args,**kwargs):
            pass

        def reset(self, options):
            self.terminated = False
            self.value = int(options["scenario"].scenario_id.split("_")[-1]) + 1
            self.obs = dict(rows=np.full((2,self.f_row),self.value/10,dtype=np.float32),
                            row_valid=np.ones(2,dtype=np.int8),disruption=np.zeros(202,dtype=np.float32),
                            action_mask=np.ones(2,dtype=np.int8),guide=np.array([1,0],dtype=np.int8))
            return self.obs, {}

        def step(self, action):
            self.terminated = True
            reward = float(self.value + action)
            return self.obs,reward,True,False,dict(R_OT=reward,R_move_penalty=0.,n_auto=0,n_forced=0,strategy=0,wait_min=0.)

        def episode_kpis(self):
            return {k:0 for k in ("OT_action_min","OT_des_min","move_penalty_min","W_mean_min","W_p95_min",
                                    "n_ne_waiting_at_end")}

    monkeypatch.setattr(train,"FileScenarioProvider",Provider)
    monkeypatch.setattr(train,"PlanOREnv",OneStepEnv)
    monkeypatch.setattr(train,"Predictor",lambda *a,**kw:None)
    monkeypatch.setattr(train,"StaticParams",lambda *a,**kw:SimpleNamespace(load=lambda:None))
    monkeypatch.setattr(train,"plot_curves",lambda *a,**kw:None)
    gp = tmp_path/"gp"; gp.write_bytes(b"offline test")
    monkeypatch.setattr(train.v9_run,"load_inputs",lambda:(SimpleNamespace(for_scenario=lambda s:None),None,gp,
                                                           {"code_hash":"test","files_sha256":{}}))
    cfg = PPOConfig(n_updates=3,episodes_per_update=8,eval_every=0,k_epochs=1,minibatch_size=4)
    def run(name,resume=False):
        return train.run_training(7,cfg,tmp_path/name,tmp_path/name,run_name="v9_smoke",resume=resume,num_threads=1)
    full = run("full")
    save = train.v9_run.save_state
    def interrupt(agent,path,rng,provider,history):
        save(agent,path,rng,provider,history)
        if history["update"] == 2:
            raise InterruptedError("test interruption")
    monkeypatch.setattr(train.v9_run,"save_state",interrupt)
    with pytest.raises(InterruptedError):
        run("resumed")
    monkeypatch.setattr(train.v9_run,"save_state",save)
    resumed = run("resumed",True)
    for field in ("return_mean","policy_loss","value_loss","approx_kl","bank_pass_by_instance","lr_actor"):
        assert [r[field] for r in full["train_rows"]] == [r[field] for r in resumed["train_rows"]]
    assert cfg.lr_end_factor == 0.1
    factors = [1.0, 0.55, 0.1]
    assert [r["lr_actor"] for r in resumed["train_rows"]] == pytest.approx(
        [cfg.lr_actor * factor for factor in factors]
    )
    assert [r["lr_critic"] for r in resumed["train_rows"]] == pytest.approx(
        [cfg.lr_critic * factor for factor in factors]
    )
    a,b = [torch.load(r["last_ckpt_path"],weights_only=True) for r in (full,resumed)]
    for key in ("actor_state_dict","critic_state_dict"):
        assert all(torch.equal(t,b[key][k]) for k,t in a[key].items())
