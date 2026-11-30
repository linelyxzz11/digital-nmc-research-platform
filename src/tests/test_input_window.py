import pytest

from compiler.grid_mapper import map_grid
from simulator.system.scalable import run_grid


@pytest.mark.parametrize(('window', 'cycles', 'schedule'), [
    (1, 33, [(1, 'send', 0, 1), (15, 'ack', 0, 0),
             (17, 'send', 1, 1), (31, 'ack', 1, 0)]),
    (8, 26, [(1, 'send', 0, 1), (3, 'send', 1, 2),
             (15, 'ack', 0, 1), (24, 'ack', 1, 0)]),
])
def test_second_write_waits_for_same_tile_and_tail_uses_four_byte_slots(window, cycles, schedule):
    plan = map_grid(2, 5, mesh_x=2, mesh_y=2, grid=(1, 1), workers=(1,))
    run = run_grid(plan, [[1, 2, 3, 4, 5], [-1, 0, -2, 0, 3]], [5, -4, 3, 2, -7],
                   input_window=window, trace_input=True)
    assert run.y == [-21, -32]
    assert run.ack_count == 2 and run.done_count == 1
    assert run.phases['input_load'] == cycles
    assert [(e.cycle, e.event, e.sequence, e.outstanding)
            for e in run.input_window_result.host_events] == schedule


def test_near_worker_ack_releases_credit_before_older_far_worker_ack():
    plan = map_grid(1, 4, grid=(1, 2), workers=(63, 1))
    run = run_grid(plan, [[2, -4, 5, 6]], [-3, 2, 1, -2], input_window=2, trace_input=True)
    assert run.y == [-21]
    assert run.input_window_result.peak_outstanding == 2
    assert [(e.event, e.node, e.outstanding) for e in run.input_window_result.host_events] == [
        ('send', 63, 1), ('send', 1, 2), ('ack', 1, 1), ('ack', 63, 0),
    ]
