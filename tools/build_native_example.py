"""Build the patched PhreeqcRM example runtime from two local source distributions."""
import argparse
import difflib
import hashlib
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

UPSTREAM = "4d165c23c8e1c7223d7d74b82fd1a812431da4ab28ffbd6d4481cd868f9c8623"
PATCH = "0f602cc4eea6e89fa5505997ef73bc4683d11a3ad23b937560ec8fcc5550b326"
YAML = "fbe74bbdcee21d656715688706da3c8becfd946d92cd44705cc6098bb23b3a16"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def precision(src):
    names=('Solution','NameDouble','PPassemblage','PPassemblageComp','cxxKinetics','KineticsComp')
    lines=[]
    changes={}
    for name in names:
        rel='src/IPhreeqcPhast/IPhreeqc/phreeqcpp/'+name+'.cxx'
        path=src/rel
        raw=path.read_bytes()
        start=raw.index(b'::dump_raw(')
        pos=raw.index(b'DBL_DIG - 1',start)
        new=b'#include <limits>\n'+raw[:pos]+b'std::numeric_limits<double>::max_digits10'+raw[pos+11:]
        changes[path]=new
        lines.extend(difflib.diff_bytes(difflib.unified_diff,raw.splitlines(True),new.splitlines(True),
                     ('a/'+rel).encode(),('b/'+rel).encode()))
    result=b''.join(lines)
    if hashlib.sha256(result).hexdigest()!=PATCH:
        raise ValueError('Generated local precision changes differ from the qualified diff')
    for path,data in changes.items():
        path.write_bytes(data)
    return {str(p.relative_to(src)):digest(p) for p in changes}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sources",type=Path,help="Folder with phreeqcrm-0.0.20.tar.gz and 0.8.0.tar.gz")
    cli.add_argument("output",type=Path,help="New local directory")
    cli.add_argument("--jobs",type=int,default=1)
    cli.add_argument("--python-include",type=Path,help="Python.h directory if outside the system prefix")
    args = cli.parse_args()
    output = args.output.absolute()
    if output.exists() or output.is_symlink() or args.jobs < 1:
        cli.error("Choose a new directory and a positive job count")
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        for name,expected in (("phreeqcrm-0.0.20",UPSTREAM),("0.8.0",YAML)):
            path = args.sources/(name+".tar.gz")
            if digest(path) != expected:
                raise ValueError(f"Source digest mismatch for {name}")
            with tarfile.open(path) as source:
                source.extractall(work,filter="data")
        src = work/"phreeqcrm-0.0.20"
        modified = precision(src)
        build = work/"build"
        flags = ["-DCMAKE_BUILD_TYPE=Release","-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
                 "-DPHREEQCRM_BUILD_PYTHON=ON","-DPHREEQCRM_WITH_YAML_CPP=ON","-DPHREEQCRM_USE_ZLIB=ON",
                 "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",f"-DFETCHCONTENT_SOURCE_DIR_YAML-CPP={work/'yaml-cpp-0.8.0'}",
                 f"-DPython_EXECUTABLE={sys.executable}"]
        if args.python_include:
            flags.append(f"-DPython_INCLUDE_DIR={args.python_include.resolve()}")
        subprocess.run(["cmake","-S",str(src),"-B",str(build),*flags],check=True)
        subprocess.run(["cmake","--build",str(build),"--target","swig-python","--parallel",str(args.jobs)],check=True)
        runtime = work/"runtime"
        package = runtime/"phreeqcrm"
        package.mkdir(parents=True)
        (runtime/'precision-changes.json').write_text(json.dumps(dict(modified=modified,
            change="Use max_digits10 in six raw serializers. Local build only.",diff_sha256=PATCH),indent=2))
        shutil.copyfile(src/'LICENSE',runtime/'UPSTREAM-LICENSE')
        shutil.copyfile(src/'doc/NOTICE.TXT',runtime/'UPSTREAM-NOTICE')
        swig = build/"swig/python"
        extension, = swig.glob("_phreeqcrm*.so")
        for path in (src/"src/phreeqcrm/__init__.py",swig/"phreeqcrm.py",swig/"yamlphreeqcrm.py",extension):
            shutil.copyfile(path,package/path.name)
        manifest = dict(schema="ctpro-rc3-phreeqcrm-runtime/1",upstream="phreeqcrm-0.0.20",
                        upstream_sha256=UPSTREAM,patch_sha256=PATCH,yaml_cpp_sha256=YAML,
                        extension=extension.name,files={p.name:digest(p) for p in sorted(package.iterdir())})
        (runtime/"runtime_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        shutil.copyfile(src/"database/phreeqc.dat",runtime/"phreeqc.dat")
        # Record the resolved build tools and loaded modules without exporting local paths.
        probe = """import json, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
from phreeqcrm import PhreeqcRM, phreeqcrm, _phreeqcrm
print(json.dumps([str(Path(m.__file__).resolve().relative_to(root))
                  for m in (phreeqcrm, _phreeqcrm)]))"""
        loaded = json.loads(subprocess.check_output([sys.executable,"-I","-B","-c",probe,str(runtime)]))
        if loaded != ["phreeqcrm/phreeqcrm.py","phreeqcrm/"+extension.name]:
            raise ValueError("Loaded a different local build")
        cache = dict(line.split("=",1) for line in (build/"CMakeCache.txt").read_text().splitlines()
                     if line.startswith(("SWIG_EXECUTABLE:", "CMAKE_CXX_COMPILER:")))
        tools = {name.split(":")[0]:subprocess.check_output([path,"-version" if name.startswith("SWIG") else "--version"],
                 text=True).strip().splitlines()[0] for name,path in cache.items()}
        tools["cmake"] = subprocess.check_output(["cmake","--version"],text=True).splitlines()[0]
        trace = dict(tools=tools, python=sys.version.split()[0], loaded=loaded,
                     options=[f for f in flags if not f.startswith(("-DFETCHCONTENT_SOURCE_DIR_", "-DPython_"))],
                     jobs=args.jobs, runtime=manifest)
        (runtime/"build-info.json").write_text(json.dumps(trace,indent=2)+"\n")
        runtime.rename(output)
        print(output/"runtime_manifest.json")


if __name__ == "__main__":
    main()
