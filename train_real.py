import pickle, torch, sys; torch.set_num_threads(1)
from run import *; from oracle import nash_oracle
w = pickle.load(open("real_world.pkl", "rb"))
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 250
def tr(coop, cen=True, seed=0):
    torch.manual_seed(seed)
    env = CropMarketEnv(w, 40, 2, coop=coop, seed=seed)
    ag = MAPPO(env, centralised=cen, ent=0.05, lr=1e-4)
    for it in range(ITERS):
        buf = ag.collect(32); ag.update(buf)
        if it % 50 == 0: print(f"  coop={coop} cen={cen} it {it} rew {buf['rew'].mean():.3f}", flush=True)
    return ag
ag = {"mappo_selfish": tr(0.0), "ippo_selfish": tr(0.0, False), "mappo_coop": tr(1.0), "mappo_mix": tr(0.5)}
for k, v in ag.items(): v.save(f"real_{k}.pt")
res = compare(w, {**{k: policy_of(v) for k, v in ag.items()}, "nash_oracle": nash_oracle})
print(res.round(3).to_string()); res.to_csv("results_real_test.csv")
