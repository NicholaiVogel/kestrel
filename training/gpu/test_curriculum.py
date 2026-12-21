import torch
from curriculum import advance, reward, schedule


def score(
    move=1.0,
    speed=1.0,
    up=1.0,
    z=0.18,
    load=7.0,
    slip=0.005,
    transfer=False,
    turn=0.0,
    air=False,
):
    cmd = torch.tensor([[0.1 * move, 0.0, 0.0]])
    v = torch.tensor([[0.1 * speed, 0.0, turn]])
    t = lambda value: torch.tensor([value])
    return reward(
        cmd,
        v,
        t(z),
        t(up),
        t(load),
        t(air),
        t(False),
        t(slip),
        t(transfer),
        t(0.0),
        t(0.0),
        t(0.0),
        t(0.0),
        t(0.0),
        t(False),
    ).item()


def test():
    assert score() > score(speed=0) > score(speed=-1)
    assert score(0, 0) > score(0, 1)
    assert score() > score(load=0, air=True)
    assert score(transfer=True) > score() > score(transfer=True, slip=0.24)
    assert score(speed=0, transfer=True) == score(speed=0)
    assert score() > score(turn=1.0)
    assert score(0, 0) > score(0, 0, up=0, z=0.05, load=0)
    assert advance(0, [0, 0, 0, 0, 0]) == 0
    assert advance(0, [0.95, 0, 0, 0, 0]) == 1
    assert advance(1, [0.95, 0.85, 0, 0, 0]) == 2
    # An idle dip can block promotion, but never send a later skill backwards.
    for stage in range(6):
        assert advance(stage, [0.0] * 5) == stage
        assert advance(stage, [0.49, 1, 1, 1, 1]) == stage
        assert advance(stage, [1.0] * 5) == min(stage + 1, 5)
    assert advance(1, [1.0, 0.44, 1.0, 1.0, 1.0]) == 1
    assert advance(2, [0.2, 0.95, 0.95, 1.0, 1.0]) == 2
    assert advance(2, [0.95, 0.95, 0.92, 0.93, 0.9]) == 3
    for stage in range(6):
        torch.manual_seed(441)
        hard, down, x = schedule(stage, 4096, 256, "cpu")
        assert hard.any() and not hard.all() and not (hard & down).any()
        assert x[:, down].abs().sum() == 0
        if stage < 2:
            assert (x[:, :, 1:] == 0).all()
        if stage >= 2:
            assert len(x[0].unique(dim=0)) == 7
    print("PASS signed tracking, support, takeoff, landing, idle, difficulty gates")


if __name__ == "__main__":
    test()
