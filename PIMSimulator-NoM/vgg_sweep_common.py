"""Workload catalog and placement planning for standalone resident VGG blocks."""
import json
from conv_sweep_common import placement

SOURCE = 'https://github.com/pytorch/vision/blob/main/torchvision/models/vgg.py'


def plan(case):
    channels, height, width = (case[k] for k in ('channels', 'height', 'width'))
    sequence = case['channel_sequence']
    if len(sequence) < 2:
        raise ValueError('A block requires input channels and at least one convolution')
    rows, active = placement((channels, sequence[0], height, width, sequence[1]))
    end = rows * (sequence[0] // 64)
    extent = end
    for inputs, outputs in zip(sequence, sequence[1:]):
        placement((channels, inputs, height, width, outputs))
        size = rows * (outputs // 64)
        end += size
        extent = max(extent, end + 3 * size)
    pool_end = end + rows * (sequence[-1] // 64) // 2
    extent = max(extent, pool_end)
    if extent > 8192:
        raise ValueError('Block workspace overlaps reserved row bit 13')
    if channels > 64 or 64 % channels:
        raise ValueError('Configured channels must be a power-of-two divisor of 64')
    storage_height = 32 if height == 28 and width == 28 else height
    return dict(storage_height=storage_height, padding_rows=storage_height-height,
                executed_convolution_macs=storage_height * width * 9 * sum(a*b for a,b in zip(sequence, sequence[1:])),
                rows_per_pim=rows, active_channels=active, workspace_end_row=extent,
                replicas_on_64_channels=64 // channels,
                channel_utilization=active / channels,
                convolution_macs=height * width * 9 * sum(a*b for a,b in zip(sequence, sequence[1:])),
                output_shape=[sequence[-1], height // 2, width // 2])


def catalog():
    cases, coverage = {}, []
    for model, counts in [('VGG13', [2,2,2,2,2]), ('VGG16', [2,2,3,3,3]), ('VGG19', [2,2,4,4,4])]:
        inputs = 3
        for block, (outputs, count, height, channels) in enumerate(zip(
                [64,128,256,512,512], counts, [224,112,56,28,14], [64,8,2,1,1]), 1):
            sequence = [inputs] + [outputs]*count
            case = dict(id=f'model_b{block}_n{count}', category='model_shape', channels=channels,
                        height=height, width=height, channel_sequence=sequence)
            entry = dict(model=model, block=block, channel_sequence=sequence, height=height, width=height)
            try:
                plan(case)
                key = (height, tuple(sequence))
                if key not in cases:
                    cases[key] = dict(case, models=[])
                cases[key]['models'].append(f'{model}/block{block}')
                entry.update(supported=True, case_id=cases[key]['id'])
            except ValueError as error:
                entry.update(supported=False, reason=str(error))
            coverage.append(entry)
            inputs = outputs
    fake = [dict(id=f'fake_block1_h224_d64_n{count}', category='fake_block1', channels=64,
                 height=224, width=224, channel_sequence=[64]*(count+1), models=[],
                 adapted_from=['VGG13/block1', 'VGG16/block1', 'VGG19/block1'],
                 adaptation=f'Input channels changed from 3 to 64; {count} convolutions')
            for count in [2,3,4]]
    fake += [dict(id=f'fake_block2_h112_n{count}', category='fake_block2', channels=8,
                  height=112, width=112, channel_sequence=[64]+[128]*count, models=[],
                  adapted_from=['VGG13/block2', 'VGG16/block2', 'VGG19/block2'],
                  adaptation=f'Convolution count changed from 2 to {count}; channel transition retained')
             for count in [3,4]]
    for entry in coverage:
        if entry['block'] == 1:
            entry['adapted_case_id'] = fake[0]['id']
    return fake + list(cases.values()), coverage


def load_cases(path=None, suite='all'):
    models, coverage = catalog()
    if path:
        cases = json.loads(path.read_text())
    else:
        synthetic = [dict(id=f'synthetic_h{height}_d{depth}_n{count}', category='synthetic',
                          channels=channels, height=height, width=height,
                          channel_sequence=[depth]*(count+1), models=[])
                     for height, depth, channels in [(448,64,64), (224,64,64), (112,128,8), (56,256,2)]
                     for count in [2,3,4]]
        # Reuse fake block 1 labels for matching constant-depth synthetic cases.
        adapted = {identity(case): case for case in models if case['category'].startswith('fake_')}
        synthetic = [adapted.get(identity(case), case) for case in synthetic]
        synthetic += [case for case in models if case['category'] == 'fake_block2']
        selected = models if suite == 'models' else synthetic if suite == 'synthetic' else models + synthetic
        cases = list({identity(case): case for case in selected}.values())
    if not cases:
        raise ValueError('Empty case list')
    ids = set()
    for case in cases:
        name = case['id']
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name) or name in ids:
            raise ValueError('Case IDs must be unique alphanumeric names (underscore/hyphen allowed)')
        ids.add(name)
        plan(case)
    return cases, coverage


def identity(case):
    return tuple(case[k] for k in ('channels', 'height', 'width')) + (tuple(case['channel_sequence']),)
