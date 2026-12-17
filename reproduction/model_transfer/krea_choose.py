"""Select the checkpoint on non-benchmark videos, then freeze exactly one configuration."""

import json
from statistics import mean
import torch
from krea_calibrate import k, setup, OUT
from krea_closed import Policy, compare, CASES
from krea_refine import ROOT, SHARE, PLAN, TRAIN
from krea_reuse import RUN, save

SCOPE = PLAN["scopes"]["swap"]


def read(path):
    return json.loads(path.read_text())


def apply_modules(rt, old, new, flags):
    rt.parameters = {
        i: (
            new.parameters[i][0] if flags["summary"] else m,
            new.parameters[i][1] if flags["risk"] else theta,
            b,
        )
        for i, (m, theta, b) in old.parameters.items()
    }
    provider = new if flags["reader"] else old
    rt.reader, rt.phi = provider.reader, provider.phi
    rt.reset()


def target(rt, flags):
    from attention import TargetAttention

    if any(flags[f] for f in ("summary", "risk", "reader")):
        from copy import copy

        apply_modules(rt, copy(rt), TargetAttention(ROOT / "modules", k.FRAME, k.DEPTH), flags)
    k.enable_swap(rt, ROOT if flags["scorer"] else RUN)
    rt.current_share = SHARE
    return Policy(rt, PLAN, "swap_selected", rt.scorer, None)


@torch.inference_mode()
def local(runner, rt):
    from attention import TargetAttention
    from copy import copy

    old = copy(rt)
    new = TargetAttention(ROOT / "modules", k.FRAME, k.DEPTH)
    samples = []
    choices = {
        key: dict(summary="s" in key, risk="r" in key, reader="p" in key)
        for key in ("s", "r", "sr", "p", "sp", "rp", "srp")
    }
    choices = {"old": dict(summary=False, risk=False, reader=False), **choices}

    def diagnostic(q, key, v, layer, chunk, step, pos):
        y = k.dense(q, key, v)
        clean = step == "clean"
        if (
            layer == 0
            or (clean and (chunk != 7 or pos == 0))
            or (not clean and chunk not in (2, 6, 7))
        ):
            return y
        active = layer in SCOPE.get(step, [])
        errors = {}
        for tag, flags in choices.items():
            if flags["reader"] and not active:
                errors[tag] = errors[tag[:-1] or "old"]
                continue
            m, theta, b = old.parameters[layer]
            m2, t2, _ = new.parameters[layer]
            rt.parameters[layer] = (
                m2 if flags["summary"] else m,
                t2 if flags["risk"] else theta,
                b,
            )
            rt.history.pop(layer, None)
            rt.page_packs.pop(layer, None)
            rt._encoded_pages.pop(layer, None)
            provider = new if flags["reader"] else old
            rt.reader, rt.phi = provider.reader, provider.phi
            rt._correction_graph = None if active else rt._correction_graph
            rt.layers = set(SCOPE.get(step, []))
            out = rt(q, key, v, layer, -1 - pos if clean else chunk, step)
            errors[tag] = (out.float() - y.float()).square().sum()
        samples.append(torch.stack([y.float().square().sum(), *errors.values()]))
        return y

    rt.parameters = old.parameters.copy()
    rt.reset()
    runner.baseline = diagnostic
    runner.run("kitchen_cook", 922, 8, mode="exact")
    runner.baseline = None
    numbers = torch.stack(samples).double().sum(0).tolist()
    assert len(samples) == 780
    nmse = {key: n / numbers[0] for key, n in zip(choices, numbers[1:])}
    best = min(nmse, key=nmse.get)
    print("local", nmse, best)
    result = dict(scene="kitchen_cook", seed=922, nmse=nmse, best=best, flags=choices[best])
    save(ROOT / "local.json", result)
    apply_modules(rt, old, new, result["flags"])
    return result


def replay(runner, rt, idx):
    scene, seed = TRAIN[idx]
    ref = torch.load(ROOT / (scene + "_x0.pt"), weights_only=True, map_location="cuda")
    rows = []
    rt.layers = set()
    rt.force = None

    def callback(r, x, i):
        base = r.predict(x, str(i))
        for layer in SCOPE[str(i)]:
            head = (layer + 7 * i + 11 * idx + 3) % 40
            tile = (layer * 5 + 13 * i + 17 * idx + 9) % 73
            rt.layers = {layer}

            def loss(option):
                r.target = (layer, head, tile, option)
                return (r.predict(x, str(i)).double() - ref[i]).square().mean()

            before = loss(None)
            features, valid = rt.record
            for option, ok in enumerate(valid):
                if ok:
                    gain = ((before - loss(option)) / before.clamp_min(1e-12)).item()
                    rows.append(
                        dict(
                            step=i,
                            layer=layer,
                            head=head,
                            tile=tile,
                            option=option,
                            feature=features[option],
                            gain=gain,
                        )
                    )
            r.target = None
            rt.force = None
            rt.layers = set()
        assert torch.equal(base, r.predict(x, str(i)))
        print("step labels", scene, i, len(rows))
        return base

    z = runner.run(scene, seed, 7, rt=rt, replay=callback, mode="exact", noise_chunks=8)
    dense = torch.load(OUT / (scene + ".pt"), map_location="cpu", weights_only=True)["latents"]
    assert torch.equal(dense[:, :6], z[:, :6])
    save(ROOT / (scene + "_replay.json"), rows)
    rt.reset()


@torch.inference_mode()
def main():
    import lpips
    from step_fit import fit
    from copy import copy

    assert (ROOT / "training.json").exists()
    runner, rt = setup()
    from attention import TargetAttention

    if (ROOT / "local.json").exists():
        flags = read(ROOT / "local.json")["flags"]
        apply_modules(rt, copy(rt), TargetAttention(ROOT / "modules", k.FRAME, k.DEPTH), flags)
    else:
        flags = local(runner, rt)["flags"]
    paths = [RUN / "replays.json"]
    for idx, (scene, seed) in enumerate(TRAIN):
        path = ROOT / (scene + "_replay.json")
        if not path.exists():
            replay(runner, rt, idx)
        paths.append(path)
    policy = fit(paths, 5)
    policy["layers"] = sorted(set().union(*SCOPE.values()))
    save(ROOT / "policy.json", policy)
    print("replays", sum(len(read(path)) for path in paths))
    metric = lpips.LPIPS(net="alex").cuda().eval()
    vae = k.upstream().WanVAEWrapper().cuda().bfloat16().eval()

    def decode(z):
        torch.cuda.empty_cache()
        pix = vae.decode_to_pixel(z.cuda())[0]
        assert len(pix) == 93 and torch.isfinite(pix).all()
        return ((pix + 1) * 127.5).clamp(0, 255).byte().cpu()

    results = {"control": []}
    arms = ["modules", "refit"] if any(flags.values()) else ["refit"]
    for name, seed in CASES:
        results["control"].append(read(OUT / f"closed/{name}_swap_selected.json"))
        prompt = (
            name
            if name == "snow_ski"
            else k.REPO / f"profiling/conditional_scope/neighbors/{name}.pt"
        )
        ref = (
            torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)["latents"]
            if name == "snow_ski"
            else torch.load(OUT / f"closed/{name}_dense.pt", map_location="cpu", weights_only=True)
        )
        x = decode(ref)
        for arm in arms:
            path = ROOT / f"{name}_{arm}.json"
            if not path.exists():
                k.enable_swap(rt, ROOT if arm == "refit" else RUN)
                cfg = Policy(rt, PLAN, "swap_selected", rt.scorer, None)
                z = runner.run(prompt, seed, 8, rt=cfg, mode="exact")
                rt.reset()
                row = compare(metric, x, decode(z), ref, z)
                print(name, arm, row)
                save(path, dict(name=name, seed=seed, arm=arm, **row))
            results.setdefault(arm, []).append(read(path))

    def avg(tag, key):
        return mean(r[key]["lpips"] for r in results[tag])

    # Reject an improvement that only occurs on one clip or sacrifices the first roll.
    eligible = [
        tag
        for tag in results
        if avg(tag, "roll") <= avg("control", "roll")
        and all(
            a["all"]["lpips"] <= b["all"]["lpips"] for a, b in zip(results[tag], results["control"])
        )
    ]
    chosen = min(eligible, key=lambda tag: avg(tag, "all"))
    final = {k: v and chosen != "control" for k, v in flags.items()}
    final["scorer"] = chosen == "refit"
    record = dict(selected=chosen, flags=final, scope=SCOPE, share=SHARE, validation=results)
    print("selected", chosen, final)
    save(ROOT / "frozen.json", record)


if __name__ == "__main__":
    main()
