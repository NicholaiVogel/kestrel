from sense_aux import *


def train(smoke=False):
    out = OUT if not smoke else S / "smoke"
    out.mkdir(exist_ok=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    total = TOTAL if not smoke else 30
    g = actor()
    torch.cuda.manual_seed_all(54001)
    dev = Dataset("dev")
    train = Corrected("train")
    heads = Heads().cuda()
    start = time.monotonic()
    parm = [v for v in g._model.get_actor_params() if v.requires_grad] + list(
        heads.parameters()
    )
    lr = torch.tensor(0.0015, device="cuda")
    opt = torch.optim.Adam(parm, lr=lr, capturable=True, fused=True)
    path = out / "resume.pt"
    i = 0
    best = 1e9
    history = []
    tag = dict(
        source=fingerprint(D / "bank.npz"),
        manifest=fingerprint(Q / "manifest.json"),
        steps=total,
        seed=SEED,
        script=fingerprint(Path(__file__)),
        aux=fingerprint(P / "sim/sense_aux.py"),
        corrections=fingerprint(D / "labels.npz"),
        clean={f.name: fingerprint(f) for f in sorted((P / "clean").glob("*.npz"))},
        sensors={x.name: fingerprint(x) for x in sorted((D / "sensors").glob("*.pt"))},
    )
    if path.exists():
        ck = load(path)
        assert ck["tag"] == tag
        g.load_state_dict(ck["g"])
        heads.load_state_dict(ck["heads"])
        opt.load_state_dict(ck["opt"])
        i = ck["i"]
        best = ck["best"]
        history = ck["history"]
        opt.param_groups[0]["lr"] = lr
    else:
        save(out / "random.pt", packed(g))
        print("random dev", assess(g, dev))
        print("fresh actor and critic")
    # Half by window; one quarter by take, one quarter by subject ID, no catalog-class guesses.
    # Cycle without replacement in uniform half so even the longest source has full coverage.
    rng = np.random.default_rng(9834)
    num = total * BS // 4
    clips = train.clips
    _, cid, freq = np.unique(clips, return_inverse=True, return_counts=True)
    _, sid, sfreq = np.unique(
        [train.rows[k]["subject"] for k in clips],
        return_inverse=True,
        return_counts=True,
    )

    def weighted(weights):
        return rng.choice(len(weights), size=num, p=weights / weights.sum())

    uniform = np.concatenate(
        [rng.permutation(train.count) for _ in range(math.ceil(num * 2 / train.count))]
    )[: num * 2]
    order = np.stack(
        (
            uniform[:num],
            uniform[num:],
            weighted(1.0 / freq[cid]),
            weighted(1.0 / sfreq[sid]),
        ),
        axis=1,
    ).reshape(total, BS)
    if not smoke:
        assert np.unique(order).size == train.count

        def stats(ix):
            counts = np.bincount(sid[ix])
            probs = counts / len(ix)
            return dict(
                top_id_pct=100 * float(probs.max()),
                effective_subjects=float(1.0 / (probs @ probs)),
                unique_windows=int(np.unique(ix).size),
            )

        dump(
            Q / "sampling.json",
            dict(
                original_mix=stats(np.arange(train.count)),
                balanced=stats(order.flatten()),
                sha256=hashlib.sha256(order.tobytes()).hexdigest(),
            ),
        )
    order = torch.from_numpy(order).cuda()
    masks = torch.from_numpy(rng.integers(0, 4, (total, BS))).cuda()
    mask_ix = torch.zeros(BS, device="cuda", dtype=torch.long)
    schedule = torch.tensor(
        [0.00005 + 0.00145 * (1 + np.cos(np.pi * k / total)) / 2 for k in range(total)],
        device="cuda",
        dtype=torch.float32,
    )
    ix = torch.empty(BS, dtype=torch.long, device="cuda")
    graph = None

    def one():
        g.train()
        opt.zero_grad(set_to_none=True)
        cost, losses = heads.losses(g, train, ix, mask_ix)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(parm, 1.0)
        opt.step()
        return losses

    first = i
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        while i < total:
            lr.copy_(schedule[i])
            ix.copy_(order[i])
            mask_ix.copy_(masks[i])
            if i - first < 4:
                loss = one()
            else:
                if graph is None:
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        loss = one()
                graph.replay()
            i += 1
            if i % 250 == 0 or i == total or i - first == 10:
                loss0 = float(loss[0])
                assert loss.isfinite().all()
                assert math.isfinite(loss0) and int(opt.state[parm[0]]["step"]) == i
                stat = assess(g, dev)
                secs = time.monotonic() - start
                print(
                    i,
                    stat,
                    loss0,
                    "updates/s",
                    round((i - first) / secs, 1),
                    flush=True,
                )
                history.append(dict(i=i, loss=loss0, parts=loss.tolist(), **stat))
                if stat["macro_deg"] < best:
                    best = stat["macro_deg"]
                    save(
                        out / "pair.pt", dict(actor=packed(g), heads=packed(heads), i=i)
                    )
                stop = secs >= 185 or i == total or (smoke and i == 10)
                if stop or i % 1000 == 0:
                    save(
                        path,
                        dict(
                            tag=tag,
                            i=i,
                            best=best,
                            history=history,
                            g=packed(g),
                            heads=packed(heads),
                            opt=opt.state_dict(),
                        ),
                    )
                    dump(
                        out / "status.json",
                        dict(
                            i=i,
                            total=total,
                            done=i == total,
                            best=best,
                            history=history,
                        ),
                    )
                if stop:
                    break
    torch.cuda.synchronize()
    if i == total:
        pair = load(out / "pair.pt")
        assert pair["i"] == min(history, key=lambda u: u["macro_deg"])["i"]
        chosen = pair["actor"]
        rnd = load(out / "random.pt")
        assert all(torch.equal(v, rnd[k]) for k, v in chosen.items() if "critic" in k)
        assert not torch.equal(
            chosen["_model.gru.weight_ih"], rnd["_model.gru.weight_ih"]
        )
        save(out / "ready.pt", chosen)
        print(
            "frozen",
            min(history, key=lambda u: u["macro_deg"]),
            fingerprint(out / "ready.pt"),
        )


if __name__ == "__main__":
    train("--smoke" in sys.argv)
