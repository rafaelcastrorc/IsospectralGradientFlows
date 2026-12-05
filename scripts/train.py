"""Train all learned methods with the unchanged shared fit protocol."""
import argparse
import json
import hashlib
import shutil
import torch
from _bootstrap import ROOT, extended
from gi_methods import _reference as ref
from gi_methods.datasets import load_training
from gi_methods.solvers import make_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('learned_flow', 'score_only', 'spectral_nn', 'anchor_nn'), required=True)
    parser.add_argument('--dataset', default=ROOT / 'data/professor')
    parser.add_argument('--output', default=ROOT / 'runs/integrated')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train, validation, manifest = load_training(extended(args.dataset))
    model, loss = make_model(args.model, args.seed)
    settings = dict(updates=20000, learning_rate=3e-4, lr_min_fraction=.05, batch_max=32,
        batch_elements=32768, temperature_start=.5, temperature_end=.1, gradient_clip=1.,
        validate_every=1000, checkpoint_every=250, log_every=50, evaluation_batch_size=16)
    if args.smoke:
        n = min(train)
        train = {n: train[n][:4]}
        validation = [c for c in validation if c['n'] == n][:2]
        settings.update(updates=2, validate_every=1, checkpoint_every=1, log_every=1, evaluation_batch_size=1)
    output = extended(args.output) / ('smoke' if args.smoke else 'formal') / args.model / f'seed{args.seed}'
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(model=args.model, seed=args.seed, dataset_id=manifest['dataset_id'], smoke=args.smoke,
        train_bases=sum(map(len, train.values())), validation_pairs=len(validation), settings=settings,
        data_fingerprint=ref._data_fingerprint(train, validation), selection='plain Hungarian family-size macro exact GI',
        heldout_read=False, opc_training=False)
    path = output / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Changed protocol; choose a new output folder.')
    path.write_text(json.dumps(protocol, indent=2))
    result = ref.fit(model, loss, train, validation, device=args.device, output_dir=output / 'checkpoints',
        seed=args.seed, name=args.model, resume_from=extended(args.resume) if args.resume else None,
        provider_name='local', **settings)
    completed = {k: result[k] for k in ('name', 'seed', 'parameters', 'best_step', 'best_validation', 'updates', 'checkpoint')}
    (output / 'completed.json').write_text(json.dumps(completed, indent=2))
    selected = output / 'selected'
    selected.mkdir(exist_ok=True)
    checkpoint = selected / (args.model + '.pt')
    shutil.copyfile(result['checkpoint'], checkpoint)
    model_record = dict(file=checkpoint.name, sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        best_step=result['best_step'], best_validation=result['best_validation'])
    (selected / 'manifest.json').write_text(json.dumps(dict(models={args.model:model_record},
        training_dataset_id=manifest['dataset_id'], settings=settings, smoke=args.smoke, seed=args.seed), indent=2))
    print(json.dumps(completed, indent=2))


if __name__ == '__main__':
    main()
