"""Reproduce the two synthetic method checks without a research installation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

ROOT=Path(__file__).resolve().parents[2]
FIGURES=ROOT/'examples/quickstart/checks'
SOURCES=('class_hydraulics','class_material','class_precipitation','implicit_transport',
         'interface_domains','directed_faces','history','petsc_coupling')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inventory():
    release=ROOT/'METHODS.json'
    if release.exists():
        record=json.loads(release.read_bytes())
        for name,signature in record['files'].items():
            if digest(ROOT/name)!=signature:
                raise ValueError('Changed source or example '+name)
        return record['frozen']
    return {}


def run():
    hashes=inventory()
    sys.path.insert(0,str(FIGURES))
    import numpy
    import scipy
    import check_face_conductance as face
    import check_two_water_step as pair
    answers=dict(face=face.verify(),exchange=pair.verify())
    files={}
    for module in SOURCES:
        path=Path(sys.modules['geochemistry.v250.'+module].__file__).resolve()
        name='frreact_core/geochemistry/v250/'+module+'.py'
        if path!=ROOT/name or (hashes and digest(path)!=hashes[name]):
            raise ValueError('Unexpected module origin or version '+module)
        files[name]=digest(path)
    for module in (face,pair):
        path=Path(module.__file__).resolve()
        files[str(path.relative_to(ROOT))]=digest(path)
    return dict(schema='frreact.synthetic-methods/1',scope='Synthetic hydraulic feedback and closed water exchange',
                python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,
                sources=files,**answers)


def tex_rows(data):
    lines=[]
    for name in ('series','parallel'):
        row=data['face'][name]
        values=[row[t]['measured_face_m3_s_Pa']*1.e18 for t in ('before','after')]
        values.extend(row[t]['K_m2']*1.e15 for t in ('before','after'))
        lines.append(' & '.join([name.capitalize()]+[format(v,'.5f') for v in values])+r' \\')
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,help='New JSON file. Default prints to standard output.')
    args=parser.parse_args()
    result=run()
    data=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x',encoding='utf-8') as stream:
            stream.write(data)
    else:
        print(data,end='')


if __name__=='__main__':
    main()
