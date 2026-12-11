#!/usr/bin/env python3
"""Run the project's PIM-only, non-NoM convolution performance sweep."""
import argparse
import datetime
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

from conv_sweep_common import ROOT, placement, run_logged, load_cases, write_case_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path,
                        help='Same five-column case format as the functional sweep')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--no-build', action='store_true', help='Reuse a NO_STORAGE=1 simulator')
    parser.add_argument('--sim', type=Path, default=ROOT / 'sim')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--stop-on-error', action='store_true')
    parser.add_argument('--functional-summary', type=Path,
                        help='Require every case to have passed in this functional summary.json')
    args = parser.parse_args()
    cases = load_cases(args.cases)
    verified = set()
    if args.functional_summary:
        for result in json.loads(args.functional_summary.read_text()):
            if result['exit_status'] == 0 and result['stage'] == 'functional_simulation':
                verified.add(tuple(result[key] for key in ('channels', 'depth', 'height', 'width', 'outputs')))
    for i, case in enumerate(cases, 1):
        rows, active = placement(case)
        print(f'{i}: channels,Cin,H,W,Cout={case}; rows/PIM={rows}; active={active}', flush=True)
        if args.functional_summary and tuple(case) not in verified:
            parser.error(f'Case has no successful functional validation in supplied summary: {case}')
    if args.list:
        return 0
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    output = (args.output_dir or ROOT / 'logs' / ('performance_conv_' + stamp)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    for name in ('PIM_CONV_NOM', 'PIM_SYSTEM_CONFIG', 'PIM_CONV_DATA_DIR', 'DUMP_CONV_RESULT'):
        environment.pop(name, None)
    if not args.no_build:
        status = run_logged(['scons', 'NO_STORAGE=1', 'NO_LIBRARY=1'], environment, output / 'build.log')
        if status:
            print(f'Build failed; see {output / "build.log"}', file=sys.stderr)
            return status
    simulator = str(args.sim.resolve())
    if not Path(simulator).is_file() or not os.access(simulator, os.X_OK):
        raise ValueError(f'Simulator is not executable: {simulator}')
    base_config = (ROOT / 'system_hbm_64ch.ini').read_text()
    results = []
    for i, case in enumerate(cases, 1):
        channels, depth, height, width, outputs = case
        directory = output / f'{i:02d}_c{channels}_d{depth}_h{height}_w{width}_o{outputs}'
        directory.mkdir()
        config = directory / 'system.ini'
        write_case_config(base_config, channels, config)
        case_env = environment.copy()
        case_env.update(PIM_CONV_D=str(depth), PIM_CONV_H=str(height), PIM_CONV_W=str(width),
                        PIM_CONV_COUT=str(outputs), PIM_CONV_K='3', PIM_SYSTEM_CONFIG=str(config))
        report = directory / 'gtest.xml'
        start = time.monotonic()
        status = run_logged([simulator, '--gtest_filter=PIMProjectBench.conv',
                             '--gtest_repeat=1', '--gtest_shuffle=0',
                             '--gtest_output=xml:' + str(report)], case_env, directory / 'simulation.log')
        cycles = None
        if status == 0:
            try:
                xml = ET.parse(report).getroot()
                if int(xml.get('tests', '0')) != 1 or any(int(xml.get(key, '0')) for key in
                        ('failures', 'errors', 'disabled', 'skipped')):
                    raise ValueError('Expected one completed, passing project benchmark')
                prop = xml.find(".//testcase/properties/property[@name='pim_cycles']")
                cycles = int(prop.attrib['value'])
                if cycles <= 0:
                    raise ValueError('Cycle count must be positive')
            except (OSError, ET.ParseError, ValueError, AttributeError, KeyError) as error:
                print(f'Invalid performance report: {error}', file=sys.stderr)
                status = 1
                cycles = None
        rows, active = placement(case)
        results.append(dict(channels=channels, depth=depth, height=height, width=width,
                            outputs=outputs, rows_per_pim=rows, active_channels=active,
                            pim_cycles=cycles, no_storage=1, use_nom=False,
                            functional_validation='passed' if tuple(case) in verified else 'not_checked',
                            exit_status=status, elapsed_seconds=time.monotonic() - start,
                            directory=str(directory)))
        (output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
        print(f'Finished {i}/{len(cases)}: cycles={cycles}; exit_status={status}; logs={directory}', flush=True)
        if status and args.stop_on_error:
            break
    failed = sum(result['exit_status'] != 0 for result in results)
    print(f'Completed {len(results)}/{len(cases)} cases; {failed} failed. Summary: {output / "summary.json"}')
    return int(failed != 0)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
