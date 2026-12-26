"""Two-stage training: imitation warm start (DAgger) -> PPO fine-tuning.

Ported from the notebook, plus what the notebook lacked for a fair comparison:
  * a seed for every random source, so runs are repeatable and can be repeated over several seeds;
  * checkpoints, so a run can be stopped and resumed (`--budget-min`);
  * ablation switches: --no-warmstart (PPO from scratch), --no-shaping, --no-graph.

    python -m rlocr.train --seed 0 --out runs/full_s0
    python -m rlocr.train --seed 0 --out runs/noshape_s0 --no-shaping
"""
import argparse, copy, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from .core import CFG, NODE_FEATURES, LayoutEnv, gen_doc, evaluate_nodes, oracle_action
from .model import ActorCritic
from .evaluate import run_policy

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))


def to_tensors(obs_list):
    return (torch.from_numpy(np.stack([o["feats"] for o in obs_list])),
            torch.from_numpy(np.stack([o["adj"] for o in obs_list])),
            torch.from_numpy(np.stack([o["nmask"] for o in obs_list])),
            torch.from_numpy(np.stack([o["amask"] for o in obs_list])))


# ----------------------------------------------------------------------------- PPO machinery
def collect_rollout(envs, obs, model, T, ep_log):
    E, nmax = len(envs), envs[0].nmax
    buf = dict(feats=np.zeros((T, E, nmax, NODE_FEATURES), np.float32), adj=np.zeros((T, E, nmax, nmax), bool),
               nmask=np.zeros((T, E, nmax), bool), amask=np.zeros((T, E, nmax * 4), bool),
               act=np.zeros((T, E), np.int64), logp=np.zeros((T, E), np.float32), val=np.zeros((T, E), np.float32),
               rew=np.zeros((T, E), np.float32), done=np.zeros((T, E), np.float32))
    for t in range(T):
        f, a, nm, am = to_tensors(obs)
        with torch.no_grad():
            logits, value = model(f, a, nm, am)
            dist = torch.distributions.Categorical(logits=logits)
            act = dist.sample(); logp = dist.log_prob(act)
        buf["feats"][t], buf["adj"][t], buf["nmask"][t], buf["amask"][t] = f.numpy(), a.numpy(), nm.numpy(), am.numpy()
        buf["act"][t], buf["logp"][t], buf["val"][t] = act.numpy(), logp.numpy(), value.numpy()
        for e, env in enumerate(envs):
            o2, r, d, info = env.step(int(act[e]))
            buf["rew"][t, e], buf["done"][t, e] = r, float(d)
            if d:
                ep_log.append(dict(ret=env.ep_return, steps=env.t, **info))
                obs[e] = env.reset()
            else:
                obs[e] = o2
    f, a, nm, am = to_tensors(obs)
    with torch.no_grad():
        _, last_val = model(f, a, nm, am)
    return buf, last_val.numpy()


def compute_gae(buf, last_val, gamma, lam):
    T, E = buf["rew"].shape
    adv, lastgae = np.zeros((T, E), np.float32), np.zeros(E, np.float32)
    for t in reversed(range(T)):
        nv = last_val if t == T - 1 else buf["val"][t + 1]
        nonterm = 1.0 - buf["done"][t]
        delta = buf["rew"][t] + gamma * nv * nonterm - buf["val"][t]
        lastgae = delta + gamma * lam * nonterm * lastgae
        adv[t] = lastgae
    return adv, adv + buf["val"]


def ppo_update(model, opt, buf, adv, ret, cfg, only_value=False):
    T, E = buf["rew"].shape; B = T * E
    flat = lambda x: x.reshape(B, *x.shape[2:])
    F_, A_, NM, AM = (torch.from_numpy(flat(buf[k])) for k in ("feats", "adj", "nmask", "amask"))
    ACT, OLP = torch.from_numpy(flat(buf["act"])), torch.from_numpy(flat(buf["logp"]))
    ADV, RET = torch.from_numpy(flat(adv)), torch.from_numpy(flat(ret))
    ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
    stats = []
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(B)
        for s in range(0, B, cfg["minibatch"]):
            mb = perm[s:s + cfg["minibatch"]]
            logits, value = model(F_[mb], A_[mb], NM[mb], AM[mb])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(ACT[mb]); ratio = torch.exp(logp - OLP[mb])
            surr = torch.min(ratio * ADV[mb], torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * ADV[mb])
            pl = -surr.mean(); vl = F.mse_loss(value, RET[mb]); ent = dist.entropy().mean()
            loss = pl + cfg["vf_coef"] * vl - cfg["ent_coef"] * ent
            if only_value:
                loss = cfg["vf_coef"] * vl                     # critic warm-up: policy untouched
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"]); opt.step()
            stats.append((pl.item(), vl.item(), ent.item()))
    return np.mean(stats, 0)


# ----------------------------------------------------------------------------- run state
def make_envs(n, base_seed, a):
    return [LayoutEnv(nmax=a.nmax, seed=base_seed + k, shaping=not a.no_shaping, graph=not a.no_graph,
                      doc_fn=a.doc_fn) for k in range(n)]


def val_docs(a):
    if a.funsd:                                   # logging only (no model selection): first 20 training forms
        from .funsd import load_docs
        return load_docs("train")[:20]
    rng = np.random.default_rng(999)
    return [gen_doc(rng) for _ in range(a.n_val)] if a.doc_fn is None else [a.doc_fn(rng) for _ in range(a.n_val)]


def quick_eval(model, docs, graph):
    model.eval()
    ms = [evaluate_nodes(run_policy(d, model, graph=graph), d) for d in docs]
    model.train()
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--no-warmstart", action="store_true", help="PPO from scratch")
    p.add_argument("--no-shaping", action="store_true", help="drop the potential-based shaping reward")
    p.add_argument("--no-graph", action="store_true", help="no message passing (self loops only)")
    p.add_argument("--ws-rounds", type=int, default=8)
    p.add_argument("--ws-steps", type=int, default=150)
    p.add_argument("--ppo-iters", type=int, default=None)
    p.add_argument("--n-val", type=int, default=40)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--budget-min", type=float, default=1e9, help="stop and checkpoint after this many minutes")
    p.add_argument("--init", default=None, help="start from these weights (e.g. fine-tuning on real pages)")
    p.add_argument("--funsd", action="store_true", help="train on real FUNSD training forms instead of synthetic pages")
    p.add_argument("--nmax", type=int, default=CFG["nmax"])
    a = p.parse_args(argv)
    a.doc_fn = None
    if a.funsd:
        from .funsd import load_docs
        train_docs = load_docs("train")
        a.doc_fn = lambda rng, D=train_docs: D[int(rng.integers(len(D)))]
    return run(a)


def run(a):
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    over = lambda: (time.time() - t_start) / 60 > a.budget_min
    ck = os.path.join(a.out, "state.pt")
    cfg = dict(CFG)
    if a.no_warmstart:
        ppo_lr, ppo_iters, cfg["ent_coef"] = 3e-4, a.ppo_iters or 150, 0.01
    else:
        ppo_lr, ppo_iters, cfg["ent_coef"] = 1e-4, a.ppo_iters or 75, 0.003
    graph = not a.no_graph

    model = ActorCritic()
    st = dict(phase="ws" if not a.no_warmstart else "ppo", rnd=0, it=0, log=[], val=[])
    data = dict(feats=[], adj=[], nmask=[], amask=[], y=[])
    opt_ws = opt_all = opt_critic = None
    if os.path.exists(ck):                                       # ------- resume
        s = torch.load(ck, weights_only=False)
        model.load_state_dict(s["model"]); st = s["st"]; data = s.get("data", data)
        torch.set_rng_state(s["torch_rng"])
        print(f"resumed: phase={st['phase']} round={st['rnd']} it={st['it']}", flush=True)
    else:
        torch.manual_seed(a.seed); np.random.seed(a.seed)
        model = ActorCritic()
        if a.init:
            model.load_state_dict(torch.load(a.init, weights_only=False))
        json.dump({k: v for k, v in vars(a).items() if k != "doc_fn"}, open(os.path.join(a.out, "args.json"), "w"), indent=1)

    def save(extra_opt=None):
        torch.save(dict(model=model.state_dict(), st=st, data=data if st["phase"] == "ws" else None,
                        torch_rng=torch.get_rng_state(), opt=extra_opt), ck)

    # ------------------------------------------------------------- stage 1: imitation warm start
    if st["phase"] == "ws":
        opt_ws = torch.optim.Adam(model.parameters(), 1e-3)
        if os.path.exists(ck):
            s = torch.load(ck, weights_only=False)
            if s.get("opt"): opt_ws.load_state_dict(s["opt"])
        while st["rnd"] < a.ws_rounds:
            rd = st["rnd"]
            rng = np.random.default_rng([a.seed, 1, rd])
            envs = make_envs(8, 5000 + 100000 * a.seed + 1000 * rd, a)
            obs = [e.reset() for e in envs]
            beta = max(0.1, 1.0 - 0.25 * rd)                    # P(follow the oracle) while collecting
            for _ in range(a.ws_steps):
                f, ad, nm, am = to_tensors(obs)
                with torch.no_grad():
                    logits, _ = model(f, ad, nm, am)
                acts = torch.distributions.Categorical(logits=logits).sample().numpy()
                for e, env in enumerate(envs):
                    y = oracle_action(env)
                    if obs[e]["amask"][y]:
                        for k, v in zip(("feats", "adj", "nmask", "amask", "y"),
                                        (obs[e]["feats"], obs[e]["adj"], obs[e]["nmask"], obs[e]["amask"], y)):
                            data[k].append(v)
                    act = y if rng.random() < beta else int(acts[e])
                    o2, _, d, _ = env.step(act)
                    obs[e] = env.reset() if d else o2
            Fd, Ad, Nd, Md = (torch.from_numpy(np.stack(data[k])) for k in ("feats", "adj", "nmask", "amask"))
            Yd = torch.tensor(data["y"]); n = len(Yd)
            for _ in range(3):
                perm = torch.randperm(n)
                for s0 in range(0, n, 128):
                    mb = perm[s0:s0 + 128]
                    logits, _ = model(Fd[mb], Ad[mb], Nd[mb], Md[mb])
                    loss = F.cross_entropy(logits, Yd[mb])
                    opt_ws.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt_ws.step()
            with torch.no_grad():
                acc = float(np.mean([(model(Fd[s0:s0 + 256], Ad[s0:s0 + 256], Nd[s0:s0 + 256], Md[s0:s0 + 256])[0]
                                      .argmax(-1) == Yd[s0:s0 + 256]).float().mean().item() for s0 in range(0, n, 256)]))
            st["rnd"] += 1
            st["log"].append(dict(stage="ws", round=st["rnd"], n=n, agree=acc, t=time.time() - t_start))
            print(f"warm-start round {st['rnd']}/{a.ws_rounds}: {n} states, oracle agreement {acc:.3f} "
                  f"({(time.time() - t_start) / 60:.1f} min)", flush=True)
            save(opt_ws.state_dict())
            if over() and st["rnd"] < a.ws_rounds:
                print("budget reached, checkpointed", flush=True); return "partial"
        torch.save(model.state_dict(), os.path.join(a.out, "imitation.pt"))
        st["phase"], data = "ppo", dict(feats=[], adj=[], nmask=[], amask=[], y=[])
        save(None)

    # ------------------------------------------------------------- stage 2: PPO
    if st["phase"] == "ppo":
        opt_all = torch.optim.Adam(model.parameters(), ppo_lr)
        opt_critic = torch.optim.Adam(model.critic.parameters(), 1e-3)
        s = torch.load(ck, weights_only=False) if os.path.exists(ck) else {}
        if s.get("opt") and isinstance(s["opt"], dict) and "all" in s["opt"]:
            opt_all.load_state_dict(s["opt"]["all"]); opt_critic.load_state_dict(s["opt"]["critic"])
        vd = val_docs(a)
        if st["it"] == 0:
            v = quick_eval(model, vd, graph); st["val"].append(dict(it=0, **v))
            print("before PPO | val", {k: round(x, 3) for k, x in v.items()}, flush=True)
        envs = make_envs(cfg["n_envs"], 2024 + 100000 * a.seed + 1000 * st["it"], a)
        obs = [e.reset() for e in envs]
        while st["it"] < ppo_iters:
            st["it"] += 1; it = st["it"]
            ep_log = []
            model.train()
            buf, last_val = collect_rollout(envs, obs, model, cfg["rollout_len"], ep_log)
            adv, ret = compute_gae(buf, last_val, cfg["gamma"], cfg["lam"])
            warm = it <= 4
            pst = ppo_update(model, opt_critic if warm else opt_all, buf, adv, ret, cfg, only_value=warm)
            row = dict(stage="ppo", it=it, ret=float(np.mean([l["ret"] for l in ep_log])) if ep_log else None,
                       pl=float(pst[0]), vl=float(pst[1]), ent=float(pst[2]), t=time.time() - t_start)
            for k in ("score", "LBA", "ROA", "CER", "WER"):
                row[k] = float(np.mean([l[k] for l in ep_log])) if ep_log else None
            st["log"].append(row)
            if it % a.eval_every == 0 or it == ppo_iters:
                v = quick_eval(model, vd, graph); st["val"].append(dict(it=it, **v))
                print(f"PPO it {it}/{ppo_iters} ({(time.time() - t_start) / 60:.1f} min) | val LBA {v['LBA']:.3f} "
                      f"ROA {v['ROA']:.3f} CER {v['CER']:.3f}", flush=True)
            save(dict(all=opt_all.state_dict(), critic=opt_critic.state_dict()))
            if over() and it < ppo_iters:
                print(f"budget reached at PPO it {it}, checkpointed", flush=True); return "partial"
        torch.save(model.state_dict(), os.path.join(a.out, "final.pt"))
        json.dump(dict(log=st["log"], val=st["val"]), open(os.path.join(a.out, "train_log.json"), "w"))
        st["phase"] = "done"; save(None)
    print("done", flush=True)
    return "done"


if __name__ == "__main__":
    main()
