"""Stream selected finite-aqueous and equilibrium-mineral native RAW entities."""

import re


_HEADER=re.compile(rb'^ {4}([A-Z][A-Z_]+) +([0-9]+)(?=\s|$)')
_SUPPORTED={b'SOLUTION_RAW', b'EQUILIBRIUM_PHASES_RAW'}


def partition_equilibrium_raw(stream, partitions):
    """Return RAW decks for disjoint global-cell orders in an advection model.

    All chosen cells must have one solution. No selected reaction entity is
    silently dropped. This reader only accepts archived finite equilibrium
    systems, and must not be used to restore other native reaction types.
    """
    partitions=[tuple(rows) for rows in partitions]
    if not partitions or any(not rows for rows in partitions):
        raise ValueError('RAW partitions must be nonempty')
    lookup={}
    for group,rows in enumerate(partitions):
        for local,cell in enumerate(rows):
            if type(cell) is not int or cell<0 or cell in lookup:
                raise ValueError('RAW partitions must own distinct nonnegative global cells')
            lookup[cell]=(group,local)
    return _partition(((stream,int),),partitions,lookup)


def repartition_equilibrium_raw(sources, partitions):
    """Translate existing engine-local IDs through a disjoint global ownership."""
    sources=tuple((stream,tuple(cells)) for stream,cells in sources)
    partitions=[tuple(rows) for rows in partitions]
    before=[cell for _,cells in sources for cell in cells]
    after=[cell for cells in partitions for cell in cells]
    if (not before or any(not cells for _,cells in sources) or not partitions
            or any(not cells for cells in partitions)
            or any(type(cell) is not int or cell<0 for cell in before+after)
            or sorted(before)!=sorted(after) or len(set(before))!=len(before)):
        raise ValueError('new RAW groups must preserve unique existing ownership')
    lookup={cell:(group,local) for group,rows in enumerate(partitions) for local,cell in enumerate(rows)}
    def translated(stream,cells):
        def translate(local):
            if not 0<=local<len(cells):
                raise ValueError('native entity is outside the source group ownership')
            return cells[local]
        return stream,translate
    return _partition((translated(stream,cells) for stream,cells in sources),partitions,lookup)


def _partition(sources, partitions, lookup):
    decks=[{} for _ in partitions]
    for stream,translate in sources:
        current=None
        for line in stream:
            match=_HEADER.match(line)
            if match:
                global_cell=translate(int(match[2]))
                order=lookup.get(global_cell)
                current=None
                if order is not None:
                    group,local=order
                    name=match[1]
                    key=(name,local)
                    if name not in _SUPPORTED or key in decks[group]:
                        raise ValueError('unsupported or duplicate selected native entity')
                    current=[line[:match.start(2)]+str(local).encode()+line[match.end(2):]]
                    decks[group][key]=current
            elif line.startswith((b'END',b'USE',b'    END',b'    USE')):
                current=None
            elif current is not None:
                current.append(line)
    result=[]
    for rows,deck in zip(partitions,decks,strict=True):
        if any((b'SOLUTION_RAW',i) not in deck for i in range(len(rows))):
            raise ValueError('selected native solution is missing')
        ordered=sorted(deck,key=lambda item:(item[0]!=b'SOLUTION_RAW',item[1]))
        result.append(b''.join(line for key in ordered for line in deck[key]))
    return result


def equilibrium_raw_state(deck):
    """Keep RAW state fields while omitting the derived PPassemblage element cache."""
    records=[]
    phase=False
    derived=False
    for line in deck.splitlines(keepends=True):
        header=_HEADER.match(line)
        if header:
            phase=header[1]==b'EQUILIBRIUM_PHASES_RAW'
            derived=False
        token=line.lstrip().split(None,1)
        if phase and token and token[0].startswith((b'-',b'#')):
            derived=token[0]==b'-eltList'
        if not derived:
            records.append(line)
    return b''.join(records)


def write_uniform_equilibrium_raw(sources, partitions, destinations):
    """Stream checked contiguous native owners to new local RAW files.

    Keep solution and phase records separate until publication so that the
    coordinator never allocates a second global copy of the native deck.
    """
    from contextlib import ExitStack
    from pathlib import Path
    from shutil import copyfileobj

    partitions=tuple(tuple(cells) for cells in partitions)
    destinations=tuple(map(Path,destinations))
    if len(partitions)!=len(destinations) or not all(partitions):
        raise ValueError('uniform RAW destinations do not match ordered owners')
    ownership={cell:(i,local) for i,cells in enumerate(partitions) for local,cell in enumerate(cells)}
    counts=[{key:0 for key in _SUPPORTED} for _ in partitions]
    previous=[{key:-1 for key in _SUPPORTED} for _ in partitions]
    phases=tuple(path.with_name(path.name+'.phases') for path in destinations)
    with ExitStack() as opened:
        writers=[{b'SOLUTION_RAW':opened.enter_context(dest.open('xb')),
                  b'EQUILIBRIUM_PHASES_RAW':opened.enter_context(phase.open('xb'))}
                 for dest,phase in zip(destinations,phases,strict=True)]
        for stream,cells in sources:
            target=None
            for line in stream:
                match=_HEADER.match(line)
                if match:
                    cell=int(match[2])
                    entity=match[1]
                    if entity not in _SUPPORTED or not 0<=cell<len(cells):
                        raise ValueError('unsupported or out-of-owner native entity')
                    group,local=ownership[cells[cell]]
                    if local<=previous[group][entity]:
                        raise ValueError('duplicate or unordered native entity')
                    previous[group][entity]=local
                    counts[group][entity]+=1
                    target=writers[group][entity]
                    target.write(line[:match.start(2)]+str(local).encode()+line[match.end(2):])
                elif line.startswith((b'END',b'USE',b'    END',b'    USE')):
                    target=None
                elif target is not None:
                    target.write(line)
    for cells,summary,dest,phase in zip(partitions,counts,destinations,phases,strict=True):
        if summary[b'SOLUTION_RAW']!=len(cells):
            raise ValueError('selected native solution is missing')
        with phase.open('rb') as extra, dest.open('ab') as stream:
            copyfileobj(extra,stream)

def _ordered_owner_records(stream, cells, entity):
    stream.seek(0)
    previous=-1
    key=None
    lines=[]
    for line in stream:
        match=_HEADER.match(line)
        if match or line.startswith((b'END',b'USE',b'    END',b'    USE')):
            if key is not None:
                yield key,offsets,lines
            key=None
            if match:
                name=match[1]
                local=int(match[2])
                if name not in _SUPPORTED or not 0<=local<len(cells):
                    raise ValueError('unsupported or out-of-owner native entity')
                if name==entity:
                    if local<=previous:
                        raise ValueError('duplicate or unordered native entity')
                    previous=local
                    key=cells[local]
                    offsets=match.span(2)
                    lines=[line]
        elif key is not None:
            lines.append(line)
    if key is not None:
        yield key,offsets,lines


def write_equilibrium_raw_from_interleaved_owners(sources, partitions, destinations):
    """Stream a finite-equilibrium archive between ordered, potentially mixed owners.

    Each seekable source and destination owns an ascending set of wet cells.
    Solutions and phases are streamed separately to merge old owners by global
    cell while buffering only one record per source. Use temporary destinations
    and publish them only on successful return.
    """
    from contextlib import ExitStack
    from heapq import merge
    from pathlib import Path

    sources=tuple((stream,tuple(cells)) for stream,cells in sources)
    partitions=tuple(tuple(cells) for cells in partitions)
    destinations=tuple(map(Path,destinations))
    if not sources or len(partitions)!=len(destinations) or len(set(destinations))!=len(destinations):
        raise ValueError('RAW destinations do not match ordered owners')
    for cells in [cells for _,cells in sources]+list(partitions):
        if (not cells or any(type(cell) is not int or cell<0 for cell in cells)
                or any(a>=b for a,b in zip(cells,cells[1:]))):
            raise ValueError('source and target RAW owners must contain ascending distinct wet cells')
    before=[cell for _,cells in sources for cell in cells]
    ownership={cell:(i,local) for i,cells in enumerate(partitions) for local,cell in enumerate(cells)}
    if (not ownership or len(ownership)!=sum(map(len,partitions))
            or len(before)!=len(ownership) or set(before)!=ownership.keys()):
        raise ValueError('new RAW groups must preserve unique existing ownership')
    with ExitStack() as opened:
        writers=[opened.enter_context(dest.open('xb')) for dest in destinations]
        for entity in (b'SOLUTION_RAW',b'EQUILIBRIUM_PHASES_RAW'):
            blocks=[_ordered_owner_records(stream,cells,entity) for stream,cells in sources]
            count=0
            for cell,(left,right),lines in merge(*blocks,key=lambda item:item[0]):
                group,local=ownership[cell]
                writers[group].write(lines[0][:left]+str(local).encode()+lines[0][right:])
                writers[group].writelines(lines[1:])
                count+=1
            if entity==b'SOLUTION_RAW' and count!=len(ownership):
                raise ValueError('selected native solution is missing')
