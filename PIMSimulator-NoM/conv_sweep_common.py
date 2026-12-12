"""Shared workload validation and logging for project convolution sweeps."""
import subprocess
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# configured channels, input depth, height, width, output depth
DEFAULT_CASES = [
    (64, 64, 448, 448, 64),
    (64, 64, 224, 224, 64),
    (64, 128, 224, 224, 128),
    (8, 64, 112, 112, 128),
    (8, 128, 112, 112, 128),
    (8, 256, 112, 112, 256),
    (2, 128, 56, 56, 256),
    (2, 256, 56, 56, 256),
    (2, 512, 56, 56, 512),
]


def placement(case):
    channels, depth, height, width, outputs = case
    if (min(case) <= 0 or channels & (channels - 1) or depth % 64 or
            outputs % 64 or height % 2 or width % 28):
        raise ValueError(f'Unsupported convolution case: {case}')
    storage_height = 32 if height == 28 and width == 28 else height
    for rows in range(2, storage_height + 1, 2):
        if storage_height % rows:
            continue
        pims = (width // 14) * (storage_height // rows)
        active, remainder = divmod(pims, 8)
        if not remainder and 0 < active <= channels and active % (width // 28) == 0:
            # Match the kernel's default base-zero allocation plus partials.
            if rows * (depth // 64 + 4 * (outputs // 64)) > 8192:
                raise ValueError(f'Convolution scratch exceeds available rows: {case}')
            return rows, active
    raise ValueError(f'No even-row placement for case: {case}')


def run_logged(command, environment, logfile):
    with logfile.open('w') as stream:
        stream.write('Command: ' + repr(command) + '\n')
        stream.flush()
        with subprocess.Popen(command, cwd=ROOT, env=environment,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    stream.write(line)
                return process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                raise


def load_cases(path):
    if path is None:
        return DEFAULT_CASES
    cases = []
    for line in path.read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if line:
            case = tuple(map(int, line.split()))
            if len(case) != 5:
                raise ValueError('Each case must contain exactly five integers')
            cases.append(case)
    if not cases:
        raise ValueError('Case file is empty')
    return cases


def write_case_config(base, channels, path):
    text, count = re.subn(r'^NUM_CHANS\s*=.*$', f'NUM_CHANS={channels}', base,
                          count=1, flags=re.MULTILINE)
    if count != 1:
        raise ValueError('Cannot locate NUM_CHANS in configuration')
    path.write_text(text)
