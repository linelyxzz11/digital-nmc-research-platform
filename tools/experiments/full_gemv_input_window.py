#!/usr/bin/env python3
"""Run complete GEMV RTL with 1/4/8 outstanding Host input requests."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def window_testbench(source, window):
    """Change the Host driver and add handshake observations to the existing TB."""
    declaration = 'integer acks=0,'
    if source.count(declaration) != 1:
        raise ValueError('unexpected testbench counter declaration')
    source = source.replace(declaration, f'''integer input_limit={window},input_sent=0,window_fd;
    integer observed_sent=0,observed_acks=0;
    integer acks=0,''', 1)
    if window > 1:
        start = source.index('    task automatic load_inputs;')
        end = source.index('    initial begin', start)
        original = source[start:end].replace('task automatic load_inputs;',
                                            'task automatic load_inputs_serial;')
        pipelined = r'''
    task automatic load_inputs;
        begin
            inputs_file=$fopen({case_dir,"/inputs.txt"},"r");
            load_start=cycle;input_sent=0;
            while (!$feof(inputs_file)) begin
                code=$fscanf(inputs_file,"%h %h\n",packet_h,packet_p);
                if (code==2) begin
                    while (input_sent-acks>=input_limit) @(negedge clk);
                    @(negedge clk);
                    host_packet_valid=1;host_header=packet_h;host_payload=packet_p;
                    #1;
                    while (!host_packet_ready) @(negedge clk);
                    @(posedge clk);@(negedge clk);
                    host_packet_valid=0;input_sent=input_sent+1;
                end
            end
            while (acks<input_sent) @(negedge clk);
            $fclose(inputs_file);
        end
    endtask
'''
        source = source[:start] + original + pipelined + source[end:]
    source = source.replace('trace_fd=$fopen', r'''window_fd=$fopen({case_dir,"/input_window.csv"},"w");
        $fdisplay(window_fd,"phase,cycle,event,node,sequence,outstanding");
        trace_fd=$fopen''', 1)
    observation = r'''
    always @(posedge clk) begin
        if (!rst_n || !recording) begin
            observed_sent=0;observed_acks=0;
        end else begin
            if (host_packet_valid && host_packet_ready) begin
                observed_sent=observed_sent+1;
                $fdisplay(window_fd,"%0d,%0d,send,%0d,%0d,%0d",phase,cycle,
                    host_header[19:12],host_header[79:64],observed_sent-observed_acks);
            end
            if (host_response_valid && host_response_ready && host_response[3:0]==3) begin
                observed_acks=observed_acks+1;
                $fdisplay(window_fd,"%0d,%0d,ack,%0d,%0d,%0d",phase,cycle,
                    host_response[11:4],host_response[59:44],observed_sent-observed_acks);
            end
            if (observed_sent-observed_acks<0 || observed_sent-observed_acks>input_limit)
                $fatal(1,"Host outstanding input window exceeded");
        end
    end
'''
    return source.replace('endmodule', observation + '\nendmodule')


def validate_window(folder, limit, reset_case):
    with (folder / 'input_window.csv').open() as stream:
        events = list(csv.DictReader(stream))
    phase = 1 if reset_case else 0
    events = [row for row in events if int(row['phase']) == phase]
    sends = Counter((int(row['node']), int(row['sequence']))
                    for row in events if row['event'] == 'send')
    acks = Counter((int(row['node']), int(row['sequence']))
                   for row in events if row['event'] == 'ack')
    assert sends == acks and all(count == 1 for count in sends.values())
    peak = max(int(row['outstanding']) for row in events)
    assert peak <= limit and int(events[-1]['outstanding']) == 0
    return peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if (output / 'results.json').exists():
        parser.error('choose a fresh output directory')
    output.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('mesh_runner', ROOT / 'tools/rtl/run_mesh_rtl.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    evidence_path = ROOT / 'data/results/rtl_gemv_20261031/evidence.json.gz'
    historical = json.loads(gzip.decompress(evidence_path.read_bytes()))
    core = [record for record in historical if record['case'].get('workload_seed') == 20261031]
    assert len(core) == 4
    baseline_tb = runner.TB
    source_hashes = {str(path.relative_to(ROOT)): sha256(path)
                     for path in [baseline_tb, *runner.SOURCES]}
    source = baseline_tb.read_text()
    rows = []
    started = time.perf_counter()
    for window in (1, 4, 8):
        folder = output / f'window_{window}'
        folder.mkdir()
        generated_tb = folder / 'tb_full_gemv_window.sv'
        generated_tb.write_text(window_testbench(source, window))
        runner.TB = generated_tb
        cases = [record['case'] for record in core]
        # The existing runner records repo-relative source hashes after execution.
        runner.command(['iverilog', '-g2012', '-s', 'tb_nmc_mesh_system', '-o', folder/'mesh.vvp',
                        *runner.SOURCES, generated_tb], folder, 'compile')
        runner.command(['verilator', '--lint-only', '-Wall', '-Wno-UNUSEDSIGNAL',
                        '-Wno-PINCONNECTEMPTY', '--top-module', 'nmc_mesh_system',
                        *runner.SOURCES], folder, 'lint')
        for item in cases:
            case_folder = folder / item['name']
            plan, matrix, vector, inputs = runner.prepare(item, case_folder)
            case_started = time.perf_counter()
            log = runner.command(['vvp', folder/'mesh.vvp', f'+CASE_DIR={case_folder}'],
                                 case_folder, 'simulation', timeout=600)
            assert 'MESH RTL PASS' in log
            report = runner.compare(item, plan, matrix, vector, inputs, case_folder)
            if window == 1:
                old = next(record['result'] for record in core if record['case']['name'] == item['name'])
                assert report['rtl_phase_cycles'] == old['rtl_phase_cycles']
            peak = validate_window(case_folder, window, False)
            phase = report['rtl_phase_cycles'][-1]
            row = dict(name=item['name'], m=item['m'], k=item['k'], policy=item['policy'],
                       window=window, input_cycles=phase['input_cycles'],
                       kernel_cycles=phase['kernel_cycles'], total_cycles=report['rtl_total_cycles'],
                       peak_outstanding=peak, numeric_match=report['numeric_match'],
                       wire_packets_match=report['wire_packets_match'],
                       root_commits_exact=report['root_commits_exact'],
                       wall_seconds=time.perf_counter()-case_started,
                       path=str(case_folder.relative_to(output)))
            (case_folder/'results.json').write_text(json.dumps(report, indent=2)+'\n')
            rows.append(row)
            (output/'results.json').write_text(json.dumps(rows, indent=2)+'\n')
            print(json.dumps(row), flush=True)
    regressions = []
    manifest = json.loads((ROOT/'ini/rtl_gemv_20261031.json').read_text())
    extra = [item for item in manifest['cases'] if item.get('family') == 'boundary']
    extra += [item for item in runner.cases() if item['name'] in ('backpressure', 'reset_in_flight')]
    folder = output/'window_8'
    for item in extra:
        case_folder = folder/item['name']
        plan, matrix, vector, inputs = runner.prepare(item, case_folder)
        log = runner.command(['vvp', folder/'mesh.vvp', f'+CASE_DIR={case_folder}'],
                             case_folder, 'simulation', timeout=600)
        assert 'MESH RTL PASS' in log
        report = runner.compare(item, plan, matrix, vector, inputs, case_folder)
        report['peak_outstanding'] = validate_window(case_folder, 8, item.get('abort_cycle', -1) >= 0)
        report['path'] = str(case_folder.relative_to(output))
        regressions.append(report)
        (case_folder/'results.json').write_text(json.dumps(report, indent=2)+'\n')
        print('Regression PASS: '+item['name'], flush=True)
    (output/'regressions.json').write_text(json.dumps(regressions, indent=2)+'\n')
    with (output/'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    comparisons = []
    for window in (1, 4, 8):
        for m in (161, 251):
            baseline = next(row for row in rows if row['window']==window and row['m']==m and row['policy']=='unindp-compact')
            noc = next(row for row in rows if row['window']==window and row['m']==m and row['policy']=='noc-v04')
            comparisons.append(dict(m=m,k=baseline['k'],window=window,
                                    baseline_total=baseline['total_cycles'],noc_total=noc['total_cycles'],
                                    noc_speedup=baseline['total_cycles']/noc['total_cycles'],
                                    winner='noc-v04' if noc['total_cycles']<baseline['total_cycles'] else 'unindp-compact'))
    (output/'comparisons.json').write_text(json.dumps(comparisons, indent=2)+'\n')
    assert all(sha256(ROOT/path)==digest for path,digest in source_hashes.items())
    provenance = dict(base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                      source_sha256=source_hashes,script_sha256=sha256(Path(__file__)),
                      historical_evidence_sha256=sha256(evidence_path),
                      generated_tb_sha256={str(path.relative_to(output)):sha256(path) for path in output.glob('window_*/tb_full_gemv_window.sv')},
                      wall_seconds=time.perf_counter()-started,core_runs=len(rows),regression_runs=len(regressions),
                      contract='Resident weights and configuration preloaded. Input MEM_WRITE through real NoC and SRAM, real MAC and reduction, Root0 commits, Done/localDone and idle. Host SRAM readback follows the timed window.',
                      python_reference='Existing serialized-input Python run_grid used for reference numerics and historical metadata. Windowed RTL is measured separately.')
    (output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(json.dumps(comparisons), flush=True)
    print('FULL GEMV WINDOW CAMPAIGN PASS', flush=True)


if __name__ == '__main__':
    main()
