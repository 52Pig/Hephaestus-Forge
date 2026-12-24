"""Versioned inference bundle creation and strict runtime verification."""
from __future__ import annotations
import hashlib, json, os, tempfile
from pathlib import Path
from typing import Any, Mapping
import torch


class BundleError(RuntimeError): pass

def _sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def export_bundle(directory: str|Path, policy: torch.nn.Module, manifest: Mapping[str,Any],
                  normalizer: Mapping[str,Any], risk_budget: Mapping[str,Any],
                  execution_config: Mapping[str,Any], metadata: Mapping[str,Any]) -> Path:
    root=Path(directory); root.mkdir(parents=True,exist_ok=False)
    actor_path=root/'actor.pt'
    torch.save({k:v.detach().cpu() for k,v in policy.state_dict().items()},actor_path)
    payload={'schema_version':'1.0.0','feature_manifest':dict(manifest),'normalizer':dict(normalizer),
             'risk_budget':dict(risk_budget),'execution_config':dict(execution_config),
             'metadata':dict(metadata),'actor_sha256':_sha256(actor_path)}
    temp=root/'manifest.json.tmp'; temp.write_text(json.dumps(payload,sort_keys=True,indent=2),encoding='utf-8')
    os.replace(temp,root/'manifest.json')
    return root

def verify_bundle(directory: str|Path, expected: Mapping[str,Any]|None=None) -> dict:
    root=Path(directory)
    try: payload=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    except Exception as exc: raise BundleError('bundle manifest is missing or unreadable') from exc
    actor=root/'actor.pt'
    if not actor.is_file() or _sha256(actor)!=payload.get('actor_sha256'):
        raise BundleError('actor checksum mismatch')
    if payload.get('schema_version')!='1.0.0': raise BundleError('unsupported bundle schema')
    for key,value in (expected or {}).items():
        if payload.get(key)!=value: raise BundleError(f'bundle mismatch: {key}')
    return payload

def load_actor(directory: str|Path, policy: torch.nn.Module,
               expected: Mapping[str,Any]|None=None, map_location: str='cpu') -> dict:
    payload=verify_bundle(directory,expected)
    state=torch.load(Path(directory)/'actor.pt',map_location=map_location,weights_only=True)
    policy.load_state_dict(state,strict=True)
    policy.eval()
    return payload


def _state_subset(policy: torch.nn.Module, prefix: str) -> dict[str, torch.Tensor]:
    """Return a CPU copy of one actor's parameters for deployment auditing."""
    state = policy.state_dict()
    selected = {key: value.detach().cpu() for key, value in state.items()
                if key == prefix or key.startswith(prefix + '.')}
    if not selected:
        raise BundleError(f'policy has no state under {prefix!r}')
    return selected


def export_hierarchical_bundle(directory: str | Path, policy: torch.nn.Module,
                               manifest: Mapping[str, Any],
                               normalizer: Mapping[str, Any],
                               risk_budget: Mapping[str, Any],
                               execution_config: Mapping[str, Any],
                               metadata: Mapping[str, Any]) -> Path:
    """Export the complete two-level policy as one atomic deployment bundle.

    The full state is required because the two actors share the market encoder.
    Separate high/low files are retained as auditable actor manifests; runtime
    loading always verifies all three checksums before loading the full policy.
    """
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    state = policy.state_dict()
    low_actor_prefixes = ('low_cell.', 'low_init.', 'low_gate.', 'low_alpha.', 'low_beta.',
                          'market_encoder.')
    files = {
        'policy.pt': {k: v.detach().cpu() for k, v in policy.state_dict().items()},
        'high_actor.pt': _state_subset(policy, 'high_actor'),
        'low_actor.pt': {k: v.detach().cpu() for k, v in state.items()
                         if k.startswith(low_actor_prefixes)},
    }
    if not files['low_actor.pt']:
        raise BundleError('policy has no low-level actor state')
    checksums = {}
    for name, state in files.items():
        path = root / name
        torch.save(state, path)
        checksums[name] = _sha256(path)
    payload = {
        'schema_version': '2.0.0',
        'bundle_type': 'hierarchical_policy',
        'feature_manifest': dict(manifest),
        'normalizer': dict(normalizer),
        'risk_budget': dict(risk_budget),
        'execution_config': dict(execution_config),
        'metadata': dict(metadata),
        'policy_versions': {
            'high': str(metadata.get('high_policy_version', metadata.get('policy_version', ''))),
            'low': str(metadata.get('low_policy_version', metadata.get('policy_version', ''))),
        },
        'checksums': checksums,
    }
    temporary = root / 'manifest.json.tmp'
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding='utf-8')
    os.replace(temporary, root / 'manifest.json')
    return root


def verify_hierarchical_bundle(directory: str | Path,
                               expected: Mapping[str, Any] | None = None) -> dict:
    root = Path(directory)
    try:
        payload = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    except Exception as exc:
        raise BundleError('hierarchical bundle manifest is missing or unreadable') from exc
    if payload.get('schema_version') != '2.0.0' or payload.get('bundle_type') != 'hierarchical_policy':
        raise BundleError('unsupported hierarchical bundle schema')
    checksums = payload.get('checksums')
    if not isinstance(checksums, dict) or set(checksums) != {'policy.pt', 'high_actor.pt', 'low_actor.pt'}:
        raise BundleError('hierarchical bundle checksums are incomplete')
    for name, expected_hash in checksums.items():
        path = root / name
        if not path.is_file() or _sha256(path) != expected_hash:
            raise BundleError(f'hierarchical bundle checksum mismatch: {name}')
    for key, value in (expected or {}).items():
        if payload.get(key) != value and payload.get('metadata', {}).get(key) != value:
            raise BundleError(f'bundle mismatch: {key}')
    versions = payload.get('policy_versions', {})
    if not versions.get('high') or not versions.get('low'):
        raise BundleError('both high and low policy versions are required')
    return payload


def load_hierarchical_bundle(directory: str | Path, policy: torch.nn.Module,
                             expected: Mapping[str, Any] | None = None,
                             map_location: str = 'cpu') -> dict:
    payload = verify_hierarchical_bundle(directory, expected)
    state = torch.load(Path(directory) / 'policy.pt', map_location=map_location, weights_only=True)
    policy.load_state_dict(state, strict=True)
    policy.eval()
    return payload
