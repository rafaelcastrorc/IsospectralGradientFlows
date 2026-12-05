"""Resolve published checkpoint manifests without loading models or datasets."""
import hashlib
import json
from pathlib import Path


COMMON_LEARNED_METHODS = frozenset(('learned_flow', 'score_only', 'spectral_nn', 'anchor_nn'))
OPTIMIZED_LEARNED_METHODS = frozenset(('optimized_flow_sr', 'optimized_flow_sre'))


def resolve_checkpoints(methods, common_folder, optimized_folder):
    """Return validated checkpoint paths and provenance for each requested method.

    Each value contains ``checkpoint`` (Path or None), ``record`` (the complete
    model record or None), ``manifest`` (Path or None), and ``metadata`` (manifest
    fields outside ``models``). Records and metadata are JSON serializable.
    Only manifests needed by the selected learned methods are read. Deep-anchor
    variants use the same weights as their corresponding base methods.
    """
    manifests, validated, resolved = {}, {}, {}
    for method in methods:
        base = method.removesuffix('_deep32')
        optimized = base.startswith('optimized_flow_')
        if optimized and base not in OPTIMIZED_LEARNED_METHODS:
            raise ValueError(f'Unknown optimized learned method: {base}')
        if not optimized and base not in COMMON_LEARNED_METHODS:
            resolved[method] = dict(checkpoint=None, record=None, manifest=None, metadata={})
            continue
        kind = 'optimized' if optimized else 'common'
        folder = optimized_folder if optimized else common_folder
        if folder is None:
            raise ValueError(f'No checkpoint folder supplied for learned method: {base}')
        if kind not in manifests:
            root = Path(folder).resolve()
            manifest_path = root / 'manifest.json'
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            if not isinstance(manifest, dict) or not isinstance(manifest.get('models'), dict):
                raise ValueError(f'Invalid checkpoint manifest: {manifest_path}')
            manifests[kind] = root, manifest_path, manifest
        root, manifest_path, manifest = manifests[kind]
        key = kind, base
        if key not in validated:
            record = manifest['models'].get(base)
            if not isinstance(record, dict):
                raise ValueError(f'Missing checkpoint for learned method {base}: {manifest_path}')
            if ('method' in record and record['method'] != base) or (optimized and 'method' not in record):
                raise ValueError(f'Checkpoint model identity mismatch for {base}: {manifest_path}')
            filename, digest = record.get('file'), record.get('sha256')
            if not isinstance(filename, str) or not filename:
                raise ValueError(f'Invalid checkpoint filename for {base}')
            relative = Path(filename)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Checkpoint path must stay inside its manifest folder: {filename}')
            checkpoint = (root / relative).resolve()
            if not checkpoint.is_relative_to(root):
                raise ValueError(f'Checkpoint path must stay inside its manifest folder: {filename}')
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in '0123456789abcdefABCDEF' for c in digest)):
                raise ValueError(f'Invalid checkpoint SHA256 for {base}')
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest.lower():
                raise ValueError(f'Checkpoint checksum mismatch: {base}')
            validated[key] = dict(checkpoint=checkpoint, record=record, manifest=manifest_path,
                metadata={k: v for k, v in manifest.items() if k != 'models'})
        resolved[method] = validated[key]
    return resolved
