"""Convert released OPC repeat-unit SMILES into finite, capped chain graphs."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import igraph as ig
import networkx as nx
import numpy as np
from rdkit import Chem, RDLogger

from . import _reference as ref
from .datasets import save_pairs
from .nauty import match, canonical


def topology_key(raw):
    n = len(raw)
    graph = ig.Graph(n=n, edges=list(zip(*np.where(np.triu(raw, 1) != 0))))
    order = graph.canonical_permutation(sh='fl')
    canonical_graph = graph.permute_vertices(order)
    data = np.asarray(canonical_graph.get_adjacency().data, dtype=np.uint8)
    return hashlib.sha256(n.to_bytes(8, 'little') + np.packbits(data).tobytes()).hexdigest()


def finite_chain(smiles, repeats):
    if not isinstance(repeats, int) or repeats < 1:
        raise ValueError('Invalid repeat count.')
    unit = Chem.MolFromSmiles(smiles)
    if unit is None:
        raise ValueError('invalid_smiles')
    ports = [atom.GetIdx() for atom in unit.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(ports) != 2 or any(unit.GetAtomWithIdx(i).GetDegree() != 1 for i in ports):
        raise ValueError('requires_two_terminal_ports')
    neighbors = [unit.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() for i in ports]
    if any(unit.GetBondBetweenAtoms(i, j).GetBondType() != Chem.BondType.SINGLE for i, j in zip(ports, neighbors)):
        raise ValueError('requires_single_bond_ports')
    if len(Chem.GetMolFrags(unit)) != 1:
        raise ValueError('disconnected_repeat_unit')
    width = unit.GetNumAtoms()
    combined = unit
    for _ in range(1, repeats):
        combined = Chem.CombineMols(combined, unit)
    chain = Chem.RWMol(combined)
    for k in range(repeats - 1):
        chain.AddBond(k * width + neighbors[1], (k + 1) * width + neighbors[0], Chem.BondType.SINGLE)
    for index in sorted((k * width + port for k in range(repeats) for port in ports), reverse=True):
        chain.RemoveAtom(index)
    molecule = chain.GetMol()
    Chem.SanitizeMol(molecule)
    molecule = Chem.RemoveHs(molecule)
    if any(a.GetAtomicNum() == 0 or a.GetNumRadicalElectrons() for a in molecule.GetAtoms()):
        raise ValueError('uncapped_or_radical_chain')
    raw = (Chem.GetAdjacencyMatrix(molecule) != 0).astype(np.float32)
    if not nx.is_connected(nx.from_numpy_array(raw)):
        raise ValueError('disconnected_chain')
    return raw, dict(chain_smiles=Chem.MolToSmiles(molecule),
        atom_types=[a.GetSymbol() for a in molecule.GetAtoms()],
        bond_types=Chem.GetAdjacencyMatrix(molecule, useBO=True).tolist(),
        repeat_smiles=Chem.MolToSmiles(unit), repeats=repeats, endcaps='implicit hydrogen')


def prepare(source, output, *, excluded_raw=(), target=500, repeats=(2, 4, 8), seed=20261203, max_n=256):
    RDLogger.DisableLog('rdApp.error')
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    known = {topology_key(raw) for raw in excluded_raw}
    exclusions, candidates, audit = Counter(), [], []
    files = sorted(source.glob('*.csv'))
    if not files:
        raise ValueError('Fetch the released OPC CSV files first.')
    input_rows = 0
    for path in files:
        with path.open(newline='', encoding='utf-8-sig') as handle:
            for row_no, row in enumerate(csv.DictReader(handle), 2):
                input_rows += 1
                smiles = row['SMILES']
                for repeat in repeats:
                    record = dict(source_file=path.name, source_row=row_no, repeats=repeat)
                    try:
                        raw, metadata = finite_chain(smiles, repeat)
                        if not 8 <= len(raw) <= max_n:
                            raise ValueError('outside_size_range')
                        key = topology_key(raw)
                        if key in known:
                            raise ValueError('duplicate_or_existing_topology')
                        known.add(key)
                        candidates.append(dict(raw=raw, n=len(raw), graph_id=key, metadata={**record, **metadata},
                            monomer_id=hashlib.sha256(metadata['repeat_smiles'].encode()).hexdigest()))
                        record['status'] = 'candidate'
                    except (ValueError, RuntimeError) as error:
                        reasons = {'invalid_smiles', 'requires_two_terminal_ports', 'requires_single_bond_ports',
                            'disconnected_repeat_unit', 'outside_size_range', 'duplicate_or_existing_topology',
                            'uncapped_or_radical_chain', 'disconnected_chain'}
                        reason = str(error) if str(error) in reasons else 'chemistry_sanitization_failure'
                        exclusions[reason] += 1
                        record.update(status='excluded', reason=reason)
                    audit.append(record)
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for record in candidates:
        groups[record['n']].append(record)
    usable = {n: group for n, group in sorted(groups.items()) if len(group) >= 4}
    for group in usable.values():
        rng.shuffle(group)
    selected = {n: [] for n in usable}
    while sum(map(len, selected.values())) < target:
        changed = False
        for n, group in usable.items():
            take = 4 if not selected[n] else 1
            if len(selected[n]) + take <= len(group) and sum(map(len, selected.values())) + take <= target:
                offset = len(selected[n])
                selected[n].extend(group[offset:offset + take])
                changed = True
        if not changed:
            raise ValueError(f'Cannot form {target} balanced pairs with >=4 bases per size.')
    cases, metadata = [], []
    for n, group in selected.items():
        if not group:
            continue
        group.sort(key=lambda x: (int(x['raw'].sum()), sorted(x['raw'].sum(1))))
        for index, left in enumerate(group):
            right = group[(index + 1) % len(group)]
            if match(left['raw'], right['raw'])[1]:
                raise RuntimeError('Negative pair is isomorphic.')
            unique = canonical(left['raw'])[2]
            for label, other in ((True, left), (False, right)):
                order = rng.permutation(n)
                b = other['raw'][np.ix_(order, order)]
                p = np.argsort(order)
                c = dict(case_id=f'opc-{len(cases):04d}', family='polymer_opc', name=f'chain-{left["graph_id"][:12]}',
                    n=n, label=label, A_raw=left['raw'], B_raw=b, T0=ref.haar_orthogonal(n, rng),
                    P=np.eye(n, dtype=np.float32)[p] if label else None, unique=unique if label else False,
                    graph_A=left['graph_id'], graph_B=other['graph_id'])
                cases.append(c)
            metadata.append({k: v for k, v in left.items() if k != 'raw'})
    rng.shuffle(cases)
    manifest = save_pairs(output / 'opc_pairs.pkl', cases, seed=seed, role='OOD only',
        source_files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        input_rows=input_rows, candidate_topologies=len(candidates), selected_bases=len(metadata),
        exclusions=dict(exclusions), repeats=list(repeats), min_n=8, max_n=max_n,
        graph_input='simple undirected unweighted heavy-atom topology; attributes retained as metadata only',
        construction='join two terminal single-bond wildcard ports; remove wildcards; hydrogen-cap; sanitize',
        negatives='same n; distinct canonical topology and exact Nauty check',
        training='No OPC graphs enter TRAIN or validation.',
        independence='One positive and one negative per base. Pairs share bases; not independent samples.',
        source_partitions='OPC public/private CSV names are source partitions, not GI train/test splits.')
    (output / 'opc_graphs.json').write_text(json.dumps(metadata), encoding='utf-8')
    (output / 'opc_conversion_audit.json').write_text(json.dumps(audit), encoding='utf-8')
    return manifest
