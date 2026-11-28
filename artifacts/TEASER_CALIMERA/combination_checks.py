"""Regression checks for the shared experimental combination policy function."""
from combined_policy import combined_step


def simulate(reliable, cls, cal_stop, unique, v):
    run, prev = 0, -1
    for t in range(len(cls)):
        run, prev, stop = combined_step(reliable[t], cls[t], unique[t], cal_stop[t],
                                        run, prev, v, force_stop=(t == len(cls)-1))
        if stop: return t + 1
    raise AssertionError('policy must stop by final observation')


def teaser(reliable, cls, unique, v):
    run, prev = 0, -1
    for t in range(len(cls)):
        run, prev, stop = combined_step(reliable[t], cls[t], unique[t], True,
                                        run, prev, v, force_stop=(t == len(cls)-1))
        if stop: return t + 1
    raise AssertionError('TEASER must stop by final observation')


def main():
    # Regression: TEASER first recommends at step 1, CALIMERA waits; the
    # counter continues, and only the later same-step agreement stops.
    assert teaser([1, 1, 1], [3, 3, 3], [1, 1, 1], 1) == 1
    assert simulate([1, 1, 1], [3, 3, 3], [0, 0, 1], [1, 1, 1], 1) == 3
    # No cross-time latch: TEASER and CALIMERA recommendations at separate
    # observations cannot be combined retrospectively.
    assert simulate([1, 1, 1, 1], [3]*4, [1, 0, 0, 0], [1]*4, 2) == 4  # forced final
    # Failed reliability resets both run length and prior class; a class
    # change starts a new run of length one.
    assert simulate([1, 0, 1, 1], [3, 3, 3, 3], [0, 0, 0, 1], [1]*4, 2) == 4
    assert simulate([1, 1, 1], [3, 4, 4], [0, 0, 1], [1]*3, 2) == 3
    # Repeated prefix is ignored; it cannot increment the consecutive counter.
    assert simulate([1, 1, 1, 1], [7]*4, [0, 1, 0, 0], [1, 0, 1, 1], 2) == 4
    run, prev, stop = combined_step(False, 7, False, False, 2, 7, 3, force_stop=True)
    assert (run, prev, stop) == (2, 7, True)
    assert simulate([0]*10, [1]*10, [0]*10, [1]*10, 5) == 10
    # AND cannot stop before TEASER for identical reliability/class/prefix path.
    for rel in ([1,1,1], [1,0,1], [0,1,1], [1]*10):
        for cal in ([1]*len(rel), [0]*len(rel), [0]*(len(rel)-1)+[1]):
            for v in range(1, 6):
                assert simulate(rel, [7]*len(rel), cal, [1]*len(rel), v) >= teaser(rel, [7]*len(rel), [1]*len(rel), v)
    print('shared combined_step regression checks passed')


if __name__ == '__main__': main()
