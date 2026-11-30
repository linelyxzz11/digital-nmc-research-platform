#!/usr/bin/env python3
"""Compare the Python input loader with a full-GEMV RTL evidence archive."""
import argparse
import csv
import hashlib
import io
from itertools import zip_longest
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from compiler.grid_mapper import map_grid
from simulator.communication.v0_1 import Flit, FlitType
from simulator.system.input_window import InputEvent, InputFlit
from simulator.system.scalable import run_grid


def read_text(archive, name):
    member = archive.getmember(name)
    if not member.isfile():
        raise ValueError(f'expected a file in RTL evidence: {name}')
    with archive.extractfile(member) as stream:
        return stream.read().decode('utf-8')


def require_trace_match(python, rtl, case, stream):
    for index, (actual, expected) in enumerate(zip_longest(python, rtl)):
        if actual != expected:
            raise AssertionError(f'{case} {stream} event {index}: Python {actual!r}, RTL {expected!r}')


def compare_case(archive, path):
    window = int(path.parts[0].removeprefix('window_'))

    def read(filename):
        return read_text(archive, (path / filename).as_posix())

    case = json.loads(read('case.json'))
    workload = json.loads(read('workload.json'))
    saved_plan = json.loads(read('plan.json'))
    fields = ('m', 'k', 'mesh_x', 'mesh_y', 'grid', 'workers', 'root_tile',
              'host_tile', 'reduction', 'fan_in', 'placement', 'seed', 'tid')
    plan = map_grid(**{name: saved_plan[name] for name in fields})
    if json.loads(json.dumps(plan.to_dict())) != saved_plan:
        raise AssertionError(f'{path}: regenerated plan differs from the RTL plan')
    run = run_grid(plan, workload['W'], workload['x'], input_window=window, trace_input=True)
    if case.get('stall_until', 0):
        # The RTL stall begins after launch and affects only reducer ejection.
        start = run.phases['input_load']
        blocked = {plan.root_tile, *(node.tile_id for node in plan.reducers)}
        run = run_grid(plan, workload['W'], workload['x'], input_window=window, trace_input=True,
                       sink_ready=lambda cycle, node:
                           node not in blocked or not start < cycle < start + case['stall_until'])
    load = run.input_window_result
    phase_rows = list(csv.DictReader(io.StringIO(read('cycles.csv'))))
    rtl_host = list(csv.DictReader(io.StringIO(read('input_window.csv'))))
    rtl_flits = list(csv.DictReader(io.StringIO(read('packets.csv'))))
    elapsed = 0
    for phase in phase_rows:
        number = phase['phase']
        input_cycles = int(phase['input_cycles'])
        if load.cycles != input_cycles or run.ack_count != int(phase['acks']):
            raise AssertionError(f'{path} phase {number}: input duration or ACK count differs')
        host = [InputEvent(int(row['cycle']) - elapsed, row['event'], int(row['node']),
                           int(row['sequence']), int(row['outstanding']))
                for row in rtl_host if row['phase'] == number]
        flits = [InputFlit(int(row['cycle']) - elapsed, int(row['node']),
                           Flit(FlitType(int(row['type'])), int(row['data'], 16)))
                 for row in rtl_flits if row['phase'] == number
                 and elapsed <= int(row['cycle']) < elapsed + input_cycles]
        require_trace_match(load.host_events, host, f'{path} phase {number}', 'Host')
        require_trace_match(load.flits, flits, f'{path} phase {number}', 'NoC ejection')
        elapsed += input_cycles + int(phase['kernel_cycles'])

    memory = list(csv.DictReader(io.StringIO(read('memory.csv'))))
    if ([int(row['index']) for row in memory] != list(range(plan.m)) or
            [int(row['data'], 16) for row in memory] != [value & 0xFFFFFFFF for value in run.y] or
            run.y != workload['golden']):
        raise AssertionError(f'{path}: Python, RTL and golden output differ')
    final = phase_rows[-1]
    if int(final['aborted']) != 0 or run.done_count != int(final['dones']) or run.done_count != 1:
        raise AssertionError(f'{path}: final completion differs')

    rtl_kernel = int(final['kernel_cycles'])
    rtl_total = load.cycles + rtl_kernel
    return dict(
        name=case['name'], m=plan.m, k=plan.k, policy=case.get('policy', ''), window=window,
        input_loads_checked=len(phase_rows), input_packets=load.packet_count,
        peak_outstanding=load.peak_outstanding, host_events=len(load.host_events) * len(phase_rows),
        input_flits=len(load.flits) * len(phase_rows), input_trace_match=True, output_match=True,
        python_input_cycles=load.cycles, rtl_input_cycles=int(final['input_cycles']),
        python_kernel_cycles=run.cycles - load.cycles, rtl_kernel_cycles=rtl_kernel,
        python_total_cycles=run.cycles, rtl_total_cycles=rtl_total,
        total_delta_python_minus_rtl=run.cycles - rtl_total,
    )


def compare_rankings(rows):
    results = []
    for m, k in sorted({(row['m'], row['k']) for row in rows if row['policy']}):
        for window in sorted({row['window'] for row in rows if row['policy']}):
            pair = [row for row in rows if row['policy'] and (row['m'], row['k'], row['window'])
                    == (m, k, window)]
            if len(pair) != 2:
                raise ValueError(f'{m}x{k}, window {window}: expected two fixed plans')
            python_order = sorted(pair, key=lambda row: row['python_total_cycles'])
            rtl_order = sorted(pair, key=lambda row: row['rtl_total_cycles'])
            python_gap = python_order[1]['python_total_cycles'] - python_order[0]['python_total_cycles']
            rtl_gap = rtl_order[1]['rtl_total_cycles'] - rtl_order[0]['rtl_total_cycles']
            python_winner = python_order[0]['policy'] if python_gap else 'tie'
            rtl_winner = rtl_order[0]['policy'] if rtl_gap else 'tie'
            if python_winner != rtl_winner:
                raise AssertionError(f'{m}x{k}, window {window}: fixed-plan ranking differs')
            results.append(dict(m=m, k=k, window=window, winner=rtl_winner,
                                python_gap_cycles=python_gap, rtl_gap_cycles=rtl_gap))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rtl-evidence', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('choose an empty output directory')
    with tarfile.open(args.rtl_evidence, 'r:gz') as archive:
        cases = sorted(PurePosixPath(name).parent for name in archive.getnames()
                       if name.endswith('/cycles.csv'))
        if not cases:
            raise ValueError('no cycle records in RTL evidence')
        rows = [compare_case(archive, path) for path in cases]
    rankings = compare_rankings(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    provenance = dict(
        rtl_evidence_sha256=hashlib.sha256(args.rtl_evidence.read_bytes()).hexdigest(),
        source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
            'tools/experiments/compare_input_window.py', 'src/simulator/system/input_window.py',
            'src/simulator/system/scalable.py', 'src/simulator/communication/v0_1.py')},
        cases=len(rows), input_loads=sum(row['input_loads_checked'] for row in rows),
        host_events=sum(row['host_events'] for row in rows),
        input_flits=sum(row['input_flits'] for row in rows), rankings=rankings,
    )
    (args.output_dir / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'{len(rows)} cases, {provenance["input_loads"]} input phases '
          f'and {len(rankings)} fixed-plan rankings match RTL')


if __name__ == '__main__':
    main()
