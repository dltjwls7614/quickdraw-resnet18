"""Train and evaluate a randomly initialized torchvision ResNet-18 baseline."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import PIL
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision.models import resnet18
from tqdm import tqdm

from data import CLASSES, SketchStore, prefix_count, render_prefix, write_json, RENDER_VERSION


def configure(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def environment(device):
    return {'python': platform.python_version(), 'pytorch': torch.__version__,
            'torchvision': torchvision.__version__, 'numpy': np.__version__,
            'pillow': PIL.__version__, 'cuda_runtime': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(),
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
            'cpu_threads': torch.get_num_threads(), 'tf32': False}


def build_model():
    # Standard 7x7/stride-2 stem and maxpool, [2,2,2,2] residual blocks.
    # Input is 3 identical grayscale channels, not ImageNet pretraining.
    return resnet18(weights=None, num_classes=len(CLASSES))


def tensor_image(sequence, count, size, device):
    image = torch.from_numpy(render_prefix(sequence, count, size)).float()
    image = image.div_(127.5).sub_(1.0)
    return image[None, None].repeat(1, 3, 1, 1).to(device)


class RandomPrefixDataset(Dataset):
    def __init__(self, store, size, seed):
        self.store, self.size, self.seed = store, size, seed
        self.epoch = 0

    def __len__(self):
        return len(self.store)

    def __getitem__(self, index):
        sequence, label = self.store[index]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        count = int(rng.integers(1, len(sequence) + 1))
        arr = render_prefix(sequence, count, self.size)
        image = torch.from_numpy(arr).float().div_(127.5).sub_(1.0)
        # N / E[N] gives an unbiased stochastic estimate of point-weighted CE,
        # for a fixed per-example predictor. Only one prefix per sketch is drawn.
        weight = len(sequence) / self.store.mean_length
        return image[None].repeat(3, 1, 1), label, weight


def worker_init(_):
    torch.set_num_threads(1)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def predict(model, image):
    probabilities = model(image).softmax(dim=-1)
    confidence, predicted = probabilities.max(dim=-1)
    # Both CPU reads are included by the outer wall-clock timer.
    return float(confidence.item()), int(predicted.item())


@torch.inference_mode()
def forward_macs(model, size, device):
    """Conv2d + Linear multiply-accumulates only, exactly the team's scope.

    1 MAC is reported as 1 FLOP for compatibility. Bias, BN, activations,
    pooling, residual additions, softmax and rasterization are excluded.
    """
    counts, hooks = [], []

    def count(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            kh, kw = module.kernel_size
            counts.append(output.numel() * (module.in_channels // module.groups) * kh * kw)
        elif isinstance(module, nn.Linear):
            counts.append(output.numel() * module.in_features)

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            hooks.append(module.register_forward_hook(count))
    try:
        model(torch.zeros(1, 3, size, size, device=device))
    finally:
        for hook in hooks:
            hook.remove()
    return int(sum(counts))


@torch.inference_mode()
def accuracy_curve(model, store, size, device, description='Validation'):
    model.eval()
    correct = np.zeros(10, dtype=np.int64)
    for index in tqdm(range(len(store)), desc=description):
        sequence, label = store[index]
        previous, prediction = -1, -1
        for step in range(1, 11):
            count = prefix_count(len(sequence), step)
            if count != previous:
                image = tensor_image(sequence, count, size, device)
                _, prediction = predict(model, image)
                previous = count
            correct[step - 1] += prediction == label
    return (correct / len(store)).tolist()


def save_checkpoint(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def train(args, device):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'last.pt').exists() and not args.resume:
        raise ValueError('Output already contains a run. Use --resume or choose another --out.')
    store = SketchStore(args.data, 'train', args.limit_train_per_class)
    valid = SketchStore(args.data, 'valid', args.limit_valid_per_class)
    dataset = RandomPrefixDataset(store, args.size, args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=device.type == 'cuda',
                        worker_init_fn=worker_init, generator=generator, drop_last=False,
                        persistent_workers=False)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    total_steps = args.epochs * len(loader)
    warmup = min(1000, max(1, total_steps // 10))

    def multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / max(1, total_steps - warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    start_epoch, best_score = 0, -1.
    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    config = {k: v for k, v in vars(args).items() if k != 'resume'}
    config.update({'classes': CLASSES, 'render_version': RENDER_VERSION,
                   'train_samples': len(store), 'valid_samples': len(valid),
                   'loss': 'random k uniform in 1..N; CE weight N / train_mean_N',
                   'train_bf16': use_bf16, 'validation_batch_size': 1,
                   'parameters': sum(p.numel() for p in model.parameters()),
                   'environment': environment(device), 'warmup_steps': warmup,
                   'manifest_sha256': hashlib.sha256(
                       (Path(args.data) / 'manifest.json').read_bytes()).hexdigest()})
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        for key in ['epochs', 'size', 'batch_size', 'lr', 'seed', 'workers', 'threads',
                    'val_every', 'limit_train_per_class', 'limit_valid_per_class',
                    'manifest_sha256']:
            if ckpt['config'][key] != config[key]:
                raise ValueError(f'Resume config mismatch: {key}')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch, best_score = ckpt['epoch'], ckpt['best_score']
        generator.set_state(ckpt['generator_rng'])
        torch.set_rng_state(ckpt['torch_rng'])
        if device.type == 'cuda' and ckpt['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
    write_json(out / 'config.json', config)
    print(json.dumps(config, indent=2, ensure_ascii=False), flush=True)
    for epoch in range(start_epoch, args.epochs):
        dataset.epoch = epoch
        model.train()
        synchronize(device)
        train_start = time.perf_counter()
        loss_sum, n_seen = torch.zeros((), device=device), 0
        for image, label, weight in tqdm(loader, desc=f'Train {epoch + 1}/{args.epochs}'):
            image, label = image.to(device, non_blocking=True), label.to(device, non_blocking=True)
            weight = weight.to(device, dtype=torch.float32, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            context = torch.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()
            with context:
                logits = model(image)
                loss = (nn.functional.cross_entropy(logits, label, reduction='none') * weight).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach() * len(label)
            n_seen += len(label)
        synchronize(device)
        train_seconds = time.perf_counter() - train_start
        validation_start = time.perf_counter()
        curve = None
        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            curve = accuracy_curve(model, valid, args.size, device)
        validation_seconds = time.perf_counter() - validation_start
        score = float(np.mean(curve)) if curve is not None else None
        improved = score is not None and score > best_score
        if improved:
            best_score = score
        row = {'epoch': epoch + 1, 'train_loss': float(loss_sum.item()) / n_seen,
               'train_seconds_including_loading': train_seconds,
               'validation_seconds': validation_seconds, 'validation_curve': curve,
               'validation_mean': score, 'best_validation_mean': best_score}
        with open(out / 'history.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)
        checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                      'scheduler': scheduler.state_dict(), 'config': config,
                      'epoch': epoch + 1, 'best_score': best_score,
                      'generator_rng': generator.get_state(), 'torch_rng': torch.get_rng_state(),
                      'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}
        save_checkpoint(out / 'last.pt', checkpoint)
        if improved:
            save_checkpoint(out / 'best.pt', checkpoint)


@torch.inference_mode()
def policy_pass(model, sequence, size, device, threshold):
    """True early exit: no later prefix is rendered or inferred after stopping."""
    elapsed, calls, prepare_seconds = 0., 0, 0.
    previous, confidence, predicted = -1, 0., -1
    for step in range(1, 11):
        count = prefix_count(len(sequence), step)
        if count != previous:
            prepare_start = time.perf_counter()
            image = tensor_image(sequence, count, size, device)
            synchronize(device)
            prepare_seconds += time.perf_counter() - prepare_start
            # Matches the team's perf_counter + synchronized GPU result timing.
            start = time.perf_counter()
            confidence, predicted = predict(model, image)
            elapsed += time.perf_counter() - start
            calls += 1
            previous = count
        if confidence >= threshold or step == 10:
            return {'predicted': predicted, 'confidence': confidence,
                    'stop_step': step, 'nominal_fraction': step / 10,
                    'actual_point_fraction': count / len(sequence),
                    'forward_calls': calls, 'latency_ms': elapsed * 1000,
                    'preparation_ms': prepare_seconds * 1000,
                    'threshold_reached': confidence >= threshold}
    raise AssertionError('Unreachable')


@torch.inference_mode()
def full_sketch_reference(model, store, size, device, macs):
    """One complete-image forward per sketch, independent of the stop policy.

    Called after the other warmed-up passes. Earlier observation calls are not
    part of this pass or its timing. Uses the same FP32/batch-1 timing boundary.
    """
    model.eval()
    correct, elapsed = 0, 0.
    for index in tqdm(range(len(store)), desc='100% input, one forward per sketch'):
        sequence, label = store[index]
        image = tensor_image(sequence, len(sequence), size, device)
        synchronize(device)
        start = time.perf_counter()
        _, predicted = predict(model, image)
        elapsed += time.perf_counter() - start
        correct += predicted == label
    return {'accuracy_percent': 100 * correct / len(store),
            'flops_MAC1_per_sketch': macs, 'flops_MAC2_per_sketch': 2 * macs,
            'latency_ms_mean': 1000 * elapsed / len(store),
            'forward_calls_per_sketch': 1, 'batch_size': 1,
            'scope': 'separate pass; full input once; excludes input preparation'}


@torch.inference_mode()
def evaluate(args, device):
    if device.type != 'cuda' and not args.allow_cpu:
        raise ValueError('Official latency requires GPU. Use --allow-cpu only for a smoke test.')
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if ckpt['config']['classes'] != CLASSES or ckpt['config']['render_version'] != RENDER_VERSION:
        raise ValueError('Incompatible checkpoint metadata')
    manifest_hash = hashlib.sha256((Path(args.data) / 'manifest.json').read_bytes()).hexdigest()
    if ckpt['config']['manifest_sha256'] != manifest_hash:
        raise ValueError('Data manifest differs from training')
    size = ckpt['config']['size']
    model = build_model().to(device).eval()
    model.load_state_dict(ckpt['model'])
    store = SketchStore(args.data, 'test', args.limit_test_per_class)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    smoke = bool(args.limit_test_per_class or ckpt['config']['limit_train_per_class'] or
                 ckpt['config']['limit_valid_per_class'] or device.type != 'cuda')
    macs = forward_macs(model, size, device)
    # Interleave classes to avoid warming up on only one class.
    warm_n = min(100, len(store))
    warm_indices = np.linspace(0, len(store) - 1, warm_n, dtype=int)
    for index in tqdm(warm_indices, desc='Warm-up (excluded)'):
        sequence, _ = store[int(index)]
        policy_pass(model, sequence, size, device, args.threshold)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    sums = {'correct': 0, 'nominal': 0., 'actual': 0., 'calls': 0,
            'latency': 0., 'prepare': 0., 'forced_last': 0}
    stop_histogram = [0] * 10
    start_total = time.perf_counter()
    with open(out / 'per_sketch.csv', 'w', newline='', encoding='utf-8') as f:
        fields = ['index', 'label', 'class', 'points', 'predicted', 'confidence',
                  'stop_step', 'nominal_fraction', 'actual_point_fraction',
                  'forward_calls', 'latency_ms', 'preparation_ms',
                  'threshold_reached', 'correct', 'cumulative_macs']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for index in tqdm(range(len(store)), desc='True early-stop test, batch=1, FP32'):
            sequence, label = store[index]
            row = policy_pass(model, sequence, size, device, args.threshold)
            correct = row['predicted'] == label
            sums['correct'] += correct
            sums['nominal'] += row['nominal_fraction']
            sums['actual'] += row['actual_point_fraction']
            sums['calls'] += row['forward_calls']
            sums['latency'] += row['latency_ms']
            sums['prepare'] += row['preparation_ms']
            sums['forced_last'] += not row['threshold_reached']
            stop_histogram[row['stop_step'] - 1] += 1
            writer.writerow(dict(row, index=index, label=label, **{'class': CLASSES[label]},
                                 points=len(sequence), correct=correct,
                                 cumulative_macs=row['forward_calls'] * macs))
    early_stop_pass_seconds = time.perf_counter() - start_total
    # This separate all-sketch pass supplies the requested 10%-100% accuracy
    # table; its compute is not included in early-stop FLOPs or latency.
    synchronize(device)
    curve_start = time.perf_counter()
    curve = accuracy_curve(model, store, size, device, 'All-observation test, separate pass')
    synchronize(device)
    accuracy_curve_seconds = time.perf_counter() - curve_start
    if args.skip_full_sketch_reference:
        full_reference = None
    else:
        full_reference = full_sketch_reference(model, store, size, device, macs)
    n = len(store)
    metrics = {
        'status': 'SMOKE_TEST_NOT_REPORTABLE' if smoke else 'FULL_TEST',
        'test_samples': n, 'classes': CLASSES, 'batch_size': 1, 'precision': 'FP32',
        'mode': 'recompute full raster at each distinct prefix; true early stop',
        'comparison_mode': 'recompute',
        'threshold': args.threshold, 'checkpoint_epoch': ckpt['epoch'],
        'checkpoint': str(Path(args.checkpoint).resolve()), 'image_size': size,
        'model_selection': 'last epoch checkpoint; no best-epoch selection',
        'training_config': {key: ckpt['config'].get(key) for key in
                            ['epochs', 'batch_size', 'workers', 'size', 'seed',
                             'val_every', 'lr', 'limit_train_per_class',
                             'limit_valid_per_class', 'train_bf16', 'loss']},
        'render_version': RENDER_VERSION, 'parameters': sum(p.numel() for p in model.parameters()),
        'stopping_accuracy_percent': 100 * sums['correct'] / n,
        'mean_earliness_percent': 100 * sums['nominal'] / n,
        'mean_actual_point_fraction_percent': 100 * sums['actual'] / n,
        'mean_forward_calls': sums['calls'] / n,
        'single_forward_macs': macs,
        'cumulative_flops_MAC1_mean': macs * sums['calls'] / n,
        'cumulative_flops_MAC2_mean': 2 * macs * sums['calls'] / n,
        'flops_scope': 'Conv2d + Linear only; MAC1 uses team unit; MAC2 is multiply+add=2',
        'cumulative_latency_ms_mean': sums['latency'] / n,
        'input_preparation_ms_mean_separate': sums['prepare'] / n,
        'latency_scope': 'perf_counter around model call, softmax, max and both CPU item reads; '
                         'synchronize before timer; excludes input preparation and transfer',
        'latency_repetitions_per_sketch': 1, 'warmup_sketches_excluded': warm_n,
        'forced_last_count': sums['forced_last'], 'stop_step_histogram': stop_histogram,
        'test_accuracy_curve_pass': 'included separately; excluded from early-stop FLOPs and latency',
        'test_accuracy_curve_wall_seconds': accuracy_curve_seconds,
        'full_sketch_single_forward_pass': 'skipped' if args.skip_full_sketch_reference else 'included',
        'auxiliary_test_passes': 'skipped',
        'auxiliary_test_passes_detail': 'The optional full-sketch single-forward pass is skipped; the required all-test accuracy curve is included separately.',
        'early_stop_pass_wall_seconds': early_stop_pass_seconds,
        'environment': environment(device),
        'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
    }
    metrics['accuracy_at_observation_percent'] = {
        str(10 * (i + 1)): 100 * a for i, a in enumerate(curve)}
    if not args.skip_full_sketch_reference:
        metrics['full_sketch_single_forward'] = full_reference
    write_json(out / 'metrics.json', metrics)
    config_path = Path(args.checkpoint).resolve().parent / 'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    history_path = Path(args.checkpoint).resolve().parent / 'history.jsonl'
    final_history = None
    if history_path.exists():
        history_rows = [line for line in history_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if history_rows:
            final_history = json.loads(history_rows[-1])
    observation_rows = '\n'.join(
        f"| {fraction}% | {accuracy:.2f}% |"
        for fraction, accuracy in metrics['accuracy_at_observation_percent'].items())
    validation_rows = ''
    if final_history and final_history.get('validation_curve'):
        validation_rows = '\n## Final-epoch validation accuracy\n\n| Observation | Accuracy |\n|---:|---:|\n' + '\n'.join(
            f"| {10 * (i + 1)}% | {100 * accuracy:.2f}% |"
            for i, accuracy in enumerate(final_history['validation_curve'])) + '\n'
    results_md = f'''# ResNet-18 QuickDraw results

Status: **{metrics['status']}**  
Checkpoint epoch: **{metrics['checkpoint_epoch']}**  
Model selection: **last epoch; no best-epoch selection**  
Parameters: **{metrics['parameters']:,}**

## Experiment conditions

- Standard torchvision ResNet-18, 20 classes, no pretraining.
- Input: {config['size']}×{config['size']}; official train split: {config['train_samples']:,}; epochs: {config['epochs']}.
- Train batch: {config['batch_size']}; workers: {config['workers']}; seed: {config['seed']}; train precision: {'BF16' if config.get('train_bf16') else 'FP32'}; TF32: False.
- Validation: final epoch only, full official valid split, batch 1, FP32, 10%-100% observation curve. The final checkpoint is used.
- Training objective: {config['loss']}.

## Final-test protocol

- Full test split: {metrics['test_samples']:,}; batch 1, FP32, TF32 False.
- Observe 10%, 20%, ..., 100% of points using `max(1, ceil(N × fraction))`. Stop at the first maximum softmax probability ≥ {metrics['threshold']:.2f}; otherwise decide at 100%. Reuse predictions when rounded prefix lengths repeat.
- FLOPs use 1 MAC = 1 FLOP; counted operations: Conv2d and Linear only.
- Latency synchronizes before timing and includes the model, softmax, maximum, and CPU result reads. It excludes rendering/preprocessing, input preparation and GPU transfer. {metrics['warmup_sketches_excluded']} warmup sketches are excluded.

## Required early-stop metrics

| Metric | Result |
|---|---:|
| Stopping Accuracy | {metrics['stopping_accuracy_percent']:.2f}% |
| Mean Earliness (nominal observation fraction) | {metrics['mean_earliness_percent']:.2f}% |
| Cumulative FLOPs (MAC=1, mean/sketch) | {metrics['cumulative_flops_MAC1_mean']:.0f} |
| Cumulative Latency (mean/sketch) | {metrics['cumulative_latency_ms_mean']:.4f} ms |

## Test accuracy by observation

This is a separate pass over all test sketches regardless of their early-stop decision. Its runtime ({accuracy_curve_seconds:.2f} s) and FLOPs are not added to the early-stop FLOPs or latency above.

| Observation | Accuracy |
|---:|---:|
{observation_rows}
{validation_rows}
## Artifacts

- Checkpoint: `{Path(args.checkpoint).resolve()}`
- Training config and history: `{config_path}`, `{history_path}`
- Metrics JSON: `{(out / 'metrics.json').resolve()}`
- Per-sketch CSV: `{(out / 'per_sketch.csv').resolve()}`
- Complete-sketch single-forward test pass: {metrics['full_sketch_single_forward_pass']}.
'''
    (out / 'results.md').write_text(results_md, encoding='utf-8')
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest='command', required=True)
    for name in ['train', 'evaluate']:
        sub = subs.add_parser(name)
        sub.add_argument('--data', default='data')
        sub.add_argument('--device', default='cuda')
        sub.add_argument('--seed', type=int, default=0)
        sub.add_argument('--threads', type=int, default=2)
        sub.add_argument('--out', default='runs/resnet18' if name == 'train' else 'results/resnet18')
        if name == 'train':
            sub.add_argument('--epochs', type=int, default=30)
            sub.add_argument('--batch-size', type=int, default=256)
            sub.add_argument('--workers', type=int, default=6)
            sub.add_argument('--size', type=int, default=128)
            sub.add_argument('--lr', type=float, default=0.001)
            sub.add_argument('--val-every', type=int, default=1)
            sub.add_argument('--limit-train-per-class', type=int, default=0)
            sub.add_argument('--limit-valid-per-class', type=int, default=0)
            sub.add_argument('--resume')
        else:
            sub.add_argument('--checkpoint', required=True)
            sub.add_argument('--threshold', type=float, default=0.90)
            sub.add_argument('--limit-test-per-class', type=int, default=0)
            sub.add_argument('--allow-cpu', action='store_true')
            sub.add_argument('--skip-full-sketch-reference', '--early-stop-only',
                             dest='skip_full_sketch_reference', action='store_true',
                             help='Skip the separate complete-sketch single-forward test pass.')
    args = parser.parse_args()
    for key in ['threads', 'epochs', 'batch_size', 'val_every']:
        if hasattr(args, key) and getattr(args, key) < 1:
            parser.error(f'--{key.replace("_", "-")} must be >= 1')
    for key in ['workers', 'limit_train_per_class', 'limit_valid_per_class', 'limit_test_per_class']:
        if hasattr(args, key) and getattr(args, key) < 0:
            parser.error(f'--{key.replace("_", "-")} must be >= 0')
    if hasattr(args, 'size') and args.size < 32:
        parser.error('--size must be >= 32')
    if hasattr(args, 'threshold') and not 0 < args.threshold <= 1:
        parser.error('--threshold must be in (0, 1]')
    configure(args.seed, args.threads)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check nvidia-smi and your PyTorch environment.')
    if args.command == 'train':
        train(args, device)
    else:
        evaluate(args, device)


if __name__ == '__main__':
    main()
