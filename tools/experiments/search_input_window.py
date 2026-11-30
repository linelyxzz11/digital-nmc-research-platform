#!/usr/bin/env python3
"""Re-search the two frozen RTL GEMVs with the calibrated eight-packet input window."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from compiler.mapping_search import catalogue, clear_prediction_cache, search
from simulator.system.scalable import run_grid
from tools.experiments.scalable_experiments import digest
from tools.experiments.validation_campaign import independent_golden, workload

SHAPES = ((161, 97), (251, 127))
WINDOW = 8
SEED = 20261031
HISTORICAL = ROOT / 'data/results/validation_20261031/records.json.gz'
RTL_MANIFEST = ROOT / 'ini/rtl_gemv_20261031.json'


def reduction_percent(cycles, reference):
    return 100 * (reference - cycles) / reference


def describe(row, plans):
    plan = plans[row['plan_sha256']]
    return dict(plan=plan.to_dict(), **row)


def evaluate_shape(m, k, historical, fixed):
    W, x = workload(m, k, SEED)
    workload_sha = digest(dict(W=W, x=x))
    candidates = catalogue(m, k)
    plans = {plan.digest: plan for plan in candidates.plans}
    if set(plans) != set(historical['measured']) or workload_sha != historical['workload_sha256']:
        raise ValueError(f'{m}x{k}: catalogue or workload differs from historical record')
    if (set(fixed) != {'unindp-compact', 'noc-v04'} or
            any(case['historical_workload_sha256'] != workload_sha for case in fixed.values())):
        raise ValueError(f'{m}x{k}: missing or inconsistent RTL comparison plan')

    golden = independent_golden(W, x)
    measured = {}

    def evaluate(plan):
        run = run_grid(plan, W, x, input_window=WINDOW)
        if run.y != golden or run.done_count != 1:
            raise AssertionError(f'{m}x{k}: incorrect exact evaluation for {plan.digest}')
        measured[plan.digest] = run
        return run

    # The search scores every candidate before evaluate() sees its timing.
    # Only then do we measure the remaining candidates for the finite-set oracle.
    clear_prediction_cache()
    result = search(m, k, W, x, input_window=WINDOW, exact_budget=4,
                    candidates=candidates, evaluator=evaluate)
    for plan in candidates.plans:
        if plan.digest not in measured:
            evaluate(plan)

    rows = []
    for rank, ranked in enumerate(result.ranking, 1):
        plan_sha = ranked['plan_sha256']
        plan, run, pred = plans[plan_sha], measured[plan_sha], ranked['estimate']
        load = run.phases['input_load']
        if load != pred['input_cycles']:
            raise AssertionError(f'{m}x{k}: predicted input differs for candidate {plan_sha}')
        rows.append(dict(
            m=m, k=k, window=WINDOW, predictor_rank=rank, exact_evaluation=rank <= 4,
            plan_sha256=plan_sha, grid='x'.join(map(str, plan.grid)),
            placement=plan.placement, reduction=plan.reduction,
            workers=len(plan.workers), intermediate_reducers=len(plan.reducers),
            predicted_input_cycles=pred['input_cycles'],
            predicted_kernel_cycles=pred['compute_gather_cycles'], predicted_total_cycles=pred['cycles'],
            measured_input_cycles=load, measured_kernel_cycles=run.cycles - load,
            measured_total_cycles=run.cycles, legacy_serial_cycles=historical['measured'][plan_sha]['metrics']['cycles'],
        ))
    by_id = {row['plan_sha256']: row for row in rows}
    oracle_cycles = min(row['measured_total_cycles'] for row in rows)
    oracle = [describe(row, plans) for row in rows if row['measured_total_cycles'] == oracle_cycles]
    legacy_cycles = min(row['legacy_serial_cycles'] for row in rows)
    legacy_choices = [describe(row, plans) for row in rows if row['legacy_serial_cycles'] == legacy_cycles]
    original = {policy: describe(by_id[case['expected_plan_sha256']], plans)
                for policy, case in fixed.items()}
    budgets = {}
    for budget in (1, 2, 4):
        chosen = min(rows[:budget], key=lambda row: (row['measured_total_cycles'], row['plan_sha256']))
        cycles = chosen['measured_total_cycles']
        gains = {}
        for policy, reference in original.items():
            reference_cycles = reference['measured_total_cycles']
            gains[policy] = dict(cycles_saved=reference_cycles - cycles,
                                 percent_saved=reduction_percent(cycles, reference_cycles))
        budgets[str(budget)] = dict(selected=describe(chosen, plans),
                                    extra_cycles_vs_oracle=cycles - oracle_cycles,
                                    gains_vs_fixed_window8=gains)
    if budgets['4']['selected']['plan_sha256'] != result.plan.digest:
        raise AssertionError(f'{m}x{k}: budget-four replay disagrees with Mapper')
    summary = dict(m=m, k=k, window=WINDOW, workload_sha256=workload_sha,
                   attempted=result.attempted, feasible=result.feasible, rejected=result.rejected,
                   predictor_calls=len(result.ranking), budgeted_search=budgets,
                   prediction_seconds=result.prediction_seconds, evaluation_seconds=result.evaluation_seconds,
                   legacy_serial_oracle=legacy_choices, fixed_controls=original, window8_oracle=oracle)
    print(f'{m}x{k}: {len(measured)} correct candidates, window-8 oracle {oracle_cycles}, '
          f'budget-4 selection {result.cycles}', flush=True)
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('choose an empty output directory')
    with gzip.open(HISTORICAL, 'rt') as stream:
        legacy = {record['run_id']: record for record in json.load(stream)}
    rtl_cases = json.loads(RTL_MANIFEST.read_text())['cases']
    all_rows, summaries = [], []
    for m, k in SHAPES:
        fixed = {case['policy']: case for case in rtl_cases
                 if (case['m'], case['k']) == (m, k) and case.get('workload_seed') == SEED}
        rows, summary = evaluate_shape(m, k, legacy[f'default-{m}x{k}'], fixed)
        all_rows.extend(rows)
        summaries.append(summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'candidates.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=all_rows[0])
        writer.writeheader()
        writer.writerows(all_rows)
    sources = [HISTORICAL, RTL_MANIFEST, Path(__file__),
               ROOT / 'src/compiler/mapping_search.py', ROOT / 'src/compiler/bounded_predictor.py',
               ROOT / 'src/simulator/system/scalable.py', ROOT / 'src/simulator/system/input_window.py',
               ROOT / 'src/simulator/communication/v0_1.py']
    output = dict(
        seed=SEED, window=WINDOW,
        scope='Same frozen GridPlan catalogue and default 8x8 hardware. '
              'Weight-preloaded Python runs. Input through final ACK and launch, '
              'then compute, reduction, completion and drain.',
        source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sources},
        shapes=summaries,
    )
    (args.output_dir / 'summary.json').write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
