#!/usr/bin/env python3
"""Run a sequential, non-NoM functional Conv3x3+ReLU sweep."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from conv_sweep_common import ROOT, placement, run_logged, load_cases, write_case_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path,
                        help='Text file: channels input_depth height width output_depth; # comments allowed')
    parser.add_argument('--list', action='store_true', help='Validate and print cases without running')
    parser.add_argument('--no-build', action='store_true', help='Use an already built storage-enabled simulator')
    parser.add_argument('--sim', type=Path, default=ROOT / 'sim')
    parser.add_argument('--output-dir', type=Path,
                        help='New directory for generated data, configuration copies, logs, and summary')
    parser.add_argument('--seed', type=int, default=1113)
    parser.add_argument('--stop-on-error', action='store_true')
    args = parser.parse_args()
    cases = load_cases(args.cases)
    for i, case in enumerate(cases, 1):
        rows, active = placement(case)
        print(f'{i}: channels,Cin,H,W,Cout={case}; rows/PIM={rows}; active={active}', flush=True)
    if args.list:
        return 0

    if subprocess.run([sys.executable, '-c', 'import numpy'], capture_output=True).returncode:
        parser.error('NumPy is required in this Python environment (install numpy or activate the simulator environment)')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    output = (args.output_dir or ROOT / 'logs' / ('functional_conv_' + stamp)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    for name in ('PIM_CONV_NOM', 'PIM_SYSTEM_CONFIG', 'PIM_CONV_DATA_DIR', 'DUMP_CONV_RESULT'):
        environment.pop(name, None)
    if not args.no_build:
        status = run_logged(['scons', 'NO_STORAGE=0', 'NO_LIBRARY=1'], environment, output / 'build.log')
        if status:
            print(f'Build failed; see {output / "build.log"}', file=sys.stderr)
            return status
    simulator = str(args.sim.resolve())
    if not Path(simulator).is_file() or not os.access(simulator, os.X_OK):
        raise ValueError(f'Simulator is not executable: {simulator}')
    config = (ROOT / 'system_hbm_64ch.ini').read_text()
    results = []
    print(f'Results directory: {output}', flush=True)
    for i, case in enumerate(cases, 1):
        channels, depth, height, width, outputs = case
        directory = output / f'{i:02d}_c{channels}_d{depth}_h{height}_w{width}_o{outputs}'
        directory.mkdir()
        config_path = directory / 'system.ini'
        write_case_config(config, channels, config_path)
        case_env = environment.copy()
        case_env.update(PIM_CONV_D=str(depth), PIM_CONV_H=str(height), PIM_CONV_W=str(width),
                        PIM_CONV_COUT=str(outputs), PIM_CONV_K='3',
                        PIM_SYSTEM_CONFIG=str(config_path), PIM_CONV_DATA_DIR=str(directory))
        start = time.monotonic()
        status = run_logged([
            sys.executable, str(ROOT / 'data/conv/gen_sweep_data.py'),
            '--depth', str(depth), '--height', str(height), '--width', str(width),
            '--outputs', str(outputs), '--seed', str(args.seed), '--directory', str(directory)
        ], case_env, directory / 'generation.log')
        stage = 'reference_generation'
        if status == 0:
            stage = 'functional_simulation'
            report = directory / 'gtest.xml'
            status = run_logged([simulator, '--gtest_filter=PIMKernelFixture.conv',
                                 '--gtest_repeat=1', '--gtest_shuffle=0',
                                 '--gtest_output=xml:' + str(report)], case_env, directory / 'simulation.log')
            if status == 0:
                # Prevent an empty/skipped GoogleTest run from being recorded as a pass.
                xml = ET.parse(report).getroot()
                if int(xml.get('tests', '0')) != 1 or int(xml.get('failures', '0')) or int(xml.get('disabled', '0')) or int(xml.get('errors', '0')) or int(xml.get('skipped', '0')):
                    status = 1
        rows, active = placement(case)
        results.append(dict(channels=channels, depth=depth, height=height, width=width,
                            outputs=outputs, rows_per_pim=rows, active_channels=active,
                            seed=args.seed, stage=stage, exit_status=status,
                            elapsed_seconds=time.monotonic() - start, directory=str(directory)))
        (output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
        print(f'Finished {i}/{len(cases)}: exit_status={status}; logs={directory}', flush=True)
        if status and args.stop_on_error:
            break
    failed = sum(result['exit_status'] != 0 for result in results)
    print(f'Completed {len(results)}/{len(cases)} cases; {failed} failed. Summary: {output / "summary.json"}')
    return int(failed != 0)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, ET.ParseError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
