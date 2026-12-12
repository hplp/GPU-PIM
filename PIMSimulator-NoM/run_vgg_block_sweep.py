#!/usr/bin/env python3
"""Sequential functional/performance sweeps of non-NoM Conv-ReLU blocks + pooling."""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time
import xml.etree.ElementTree as ET

from conv_sweep_common import ROOT, run_logged, write_case_config
from vgg_sweep_common import SOURCE, identity, load_cases, plan


def report(path, test_name, timing):
    root = ET.parse(path).getroot()
    tests = root.findall('.//testcase')
    if int(root.get('tests', '0')) != 1 or len(tests) != 1 or any(
            int(root.get(key, '0')) for key in ('failures', 'errors', 'disabled', 'skipped')):
        raise ValueError('Expected exactly one passing, completed test')
    expected_suite = 'PIMProjectBench' if timing else 'PIMKernelFixture'
    if (tests[0].get('name') != test_name or tests[0].get('classname') != expected_suite
            or tests[0].find('skipped') is not None):
        raise ValueError('Wrong or skipped test in report')
    if timing:
        value = tests[0].find("properties/property[@name='pim_cycles']")
        cycles = int(value.attrib['value'])
        if cycles <= 0:
            raise ValueError('Cycle count must be positive')
        props = {p.attrib['name']: p.attrib['value'] for p in tests[0].findall('properties/property')}
        if props.get('timing_schema_version') != '2':
            raise ValueError('Rebuild simulator: phased timing schema 2 is required')
        metrics = {key: int(value) for key, value in props.items()
                   if key.endswith(('_cycles', '_read_count', '_write_count'))
                   or key in ('transaction_bytes', 'timing_schema_version', 'storage_height', 'padding_rows')}
        if any(value < 0 for value in metrics.values()):
            raise ValueError('Negative timing or traffic metric')
        phases = ('input_write_cycles', 'block_execution_cycles', 'output_read_cycles')
        if any(metrics[k] <= 0 for k in phases) or sum(metrics[k] for k in phases) != metrics['total_cycles']:
            raise ValueError('Invalid phase timing sum')
        if metrics['pim_cycles'] != metrics['block_execution_cycles']:
            raise ValueError('Block cycle alias disagrees')
        for kind in ('host_request', 'host_data'):
            for direction in ('read', 'write'):
                suffix = f'_{kind}_{direction}_count'
                if sum(metrics[p + suffix] for p in ('input', 'block', 'output')) != metrics['total' + suffix]:
                    raise ValueError('Traffic counts do not sum to total')
        for phase in ('input', 'block', 'output', 'total'):
            for direction in ('read', 'write'):
                requests = metrics[f'{phase}_host_request_{direction}_count']
                data = metrics[f'{phase}_host_data_{direction}_count']
                tagged = sum(value for key, value in metrics.items()
                             if key.startswith(phase + '_tag_') and key.endswith(f'_{direction}_count'))
                if data > requests or tagged != requests:
                    raise ValueError('Traffic subset/tag breakdown disagrees with request totals')
        return metrics
    return None


def save(output, results):
    (output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
    if results:
        with (output / 'summary.csv').open('w', newline='') as stream:
            fields = list(dict.fromkeys(key for result in results for key in result))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for result in results:
                writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k,v in result.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['functional', 'performance'], default='performance')
    parser.add_argument('--suite', choices=['models', 'synthetic', 'all'], default='all')
    parser.add_argument('--cases', type=Path, help='Custom JSON case list; overrides --suite')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--case-id', nargs='+', help='Run only these case IDs from the selected suite/manifest')
    parser.add_argument('--no-build', action='store_true')
    parser.add_argument('--sim', type=Path, default=ROOT / 'sim')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--functional-summary', type=Path, help='Require matching successful functional cases')
    parser.add_argument('--seed', type=int, default=1113)
    parser.add_argument('--stop-on-error', action='store_true')
    args = parser.parse_args()
    cases, coverage = load_cases(args.cases, args.suite)
    if args.case_id:
        unknown = set(args.case_id) - {case['id'] for case in cases}
        if unknown:
            parser.error(f'Unknown case IDs: {sorted(unknown)}')
        cases = [case for case in cases if case['id'] in args.case_id]
    verified = set()
    if args.functional_summary:
        verified = {identity(r) for r in json.loads(args.functional_summary.read_text())
                    if r.get('mode') == 'functional' and r.get('stage') == 'simulation'
                    and r.get('exit_status') == 0}
    for case in cases:
        print(case['id'], case.get('category', 'custom'), case.get('models', []),
              case.get('adapted_from', []), case['channel_sequence'],
              f"{case['height']}x{case['width']}", plan(case), flush=True)
        if args.functional_summary and identity(case) not in verified:
            parser.error(f"No passing functional validation for {case['id']}")
    if args.list:
        for entry in coverage:
            if not entry['supported']:
                print('Excluded:', entry['model'], entry['block'], entry['reason'])
                if entry.get('adapted_case_id'):
                    print('  Adapted replacement:', entry['adapted_case_id'])
        return 0
    if args.mode == 'functional' and subprocess.run(
            [sys.executable, '-c', 'import numpy'], capture_output=True).returncode:
        parser.error('Functional generation requires NumPy in this Python environment')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    output = (args.output_dir or ROOT / 'logs' / f'{args.mode}_vgg_{stamp}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cases.json').write_text(json.dumps(cases, indent=2) + '\n')
    (output / 'model_coverage.json').write_text(json.dumps(dict(source=SOURCE, blocks=coverage), indent=2) + '\n')
    timing = args.mode == 'performance'
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(('PIM_VGG_', 'PIM_CONV_', 'GTEST_')) or key == 'PIM_SYSTEM_CONFIG':
            env.pop(key)
    if not args.no_build:
        status = run_logged(['scons', f'NO_STORAGE={int(timing)}', 'NO_LIBRARY=1'], env, output / 'build.log')
        if status:
            return status
    simulator = args.sim.resolve()
    if not simulator.is_file() or not os.access(simulator, os.X_OK):
        raise ValueError(f'Simulator is not executable: {simulator}')
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                              capture_output=True, text=True)
    (output / 'run_metadata.json').write_text(json.dumps(dict(
        command=sys.argv, mode=args.mode, no_storage=int(timing), use_nom=False,
        timing_schema_version=2 if timing else None,
        simulator=str(simulator), simulator_sha256=hashlib.sha256(simulator.read_bytes()).hexdigest(),
        git_revision=revision.stdout.strip(),
        timing_boundary='Input write, resident block including setup, final pooled output read; drained phase boundaries',
        normalization='cycles / (64 / configured_channels), ideal independent batch replicas; not latency',
        functional_summary=str(args.functional_summary.resolve()) if args.functional_summary else None), indent=2) + '\n')
    base = (ROOT / 'system_hbm_64ch.ini').read_text()
    results = []
    for case in cases:
        directory = output / case['id']
        directory.mkdir()
        config = directory / 'system.ini'
        write_case_config(base, case['channels'], config)
        case_env = dict(env, PIM_SYSTEM_CONFIG=str(config))
        geometry = plan(case)
        start = time.monotonic()
        stage, status, cycles = 'simulation', 0, None
        metrics = {}
        if timing:
            case_env.update(PIM_VGG_CHANNELS=','.join(map(str,case['channel_sequence'])),
                            PIM_VGG_H=str(case['height']), PIM_VGG_W=str(case['width']), PIM_VGG_INPUT_ROW='0')
        else:
            stage = 'reference_generation'
            status = run_logged([sys.executable, str(ROOT / 'data/vgg/gen_vgg_block.py'),
                                 '--channels', *map(str,case['channel_sequence']),
                                 '--height', str(case['height']), '--width', str(case['width']),
                                 '--seed', str(args.seed), '--directory', str(directory)],
                                case_env, directory / 'generation.log')
            case_env['PIM_VGG_DATA_DIR'] = str(directory)
        if not status:
            stage = 'simulation'
            xml = directory / 'gtest.xml'
            suite = 'PIMProjectBench' if timing else 'PIMKernelFixture'
            status = run_logged([str(simulator), f'--gtest_filter={suite}.vgg_block',
                                 '--gtest_repeat=1', '--gtest_shuffle=0', '--gtest_output=xml:' + str(xml)],
                                case_env, directory / 'simulation.log')
            if not status:
                try:
                    parsed = report(xml, 'vgg_block', timing)
                    if timing:
                        metrics = parsed
                        for key in ('storage_height', 'padding_rows'):
                            if key not in metrics or metrics[key] != geometry[key]:
                                raise ValueError(f'Rebuild simulator: {key} disagrees with padded placement')
                        cycles = metrics['block_execution_cycles']
                except (ValueError, OSError, ET.ParseError, AttributeError, KeyError) as error:
                    print(f'Invalid report: {error}', file=sys.stderr)
                    status = 1
        result = dict(case, **geometry, mode=args.mode, seed=args.seed, stage=stage,
                      no_storage=int(timing), use_nom=False, input_row=0, pim_cycles=cycles,
                      amortized_cycles_per_sample_64ch=cycles / geometry['replicas_on_64_channels'] if cycles else None,
                      functional_validation='passed' if not timing and not status or identity(case) in verified else 'not_checked',
                      exit_status=status, elapsed_seconds=time.monotonic()-start, directory=str(directory))
        result.update(metrics)
        result['amortized_total_cycles_per_sample_64ch'] = (
            metrics['total_cycles'] / geometry['replicas_on_64_channels'] if metrics else None)
        results.append(result)
        save(output, results)
        print(f"Finished {case['id']}: status={status}, cycles={cycles}; {directory}", flush=True)
        if status and args.stop_on_error:
            break
    print(f'Summary: {output / "summary.csv"}', flush=True)
    return int(any(r['exit_status'] for r in results))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
