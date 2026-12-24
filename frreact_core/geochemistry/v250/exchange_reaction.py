"""Rank-local adapters for finite calcite, full aqueous exchange and native restart."""
from base64 import b64decode, b64encode
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .exchange_model import amounts, total, check_balance, validate_input, library_binding
from .gem_amounts import phase_species, audit_dbr
from .gem_system import GEMS, engine, require, fingerprint
from .partitioned_reaction import ReactionWorker
from .exchange_space import Space


class GemExchange:
    def __init__(self, worker, model, spec, revision):
        self.worker = worker
        self.report = worker.load_system({k:spec[k] for k in ("chemistry_engine","gem_system","resolved_phases")})
        self.binding = spec["gem_system"]
        self.codec = worker.gem_codec(revision,scope="chemistry")
        self.node = worker.engine
        self.template = self.node.dump()
        self.solid = worker.gem_mapping["mapped"][0]["dc_index"]
        # Template DBRs may contain fixed stocks. The model owns all bounds.
        species = phase_species(self.binding)
        aqueous = {d["phase_index"] for d in species if d["phase_class"] == "a"}
        require(len(aqueous)==1, "Expected one aqueous phase")
        self.allowed = {d["index"] for d in species if d["phase_index"] in aqueous} | {self.solid}
        self.template.update(TK=model["temperature_C"]+273.15, P=model["pressure_Pa"],
                             dll=[0.]*len(species),
                             dul=[1e6 if i in self.allowed else 0. for i in range(len(species))])
        self.report["allowed_dc_indices"] = sorted(self.allowed)

    def restore(self, row, bounds):
        snapshot = self.codec.unpack(row, film=False)["mobile"]
        self.node.restore(snapshot, row["cell"], "mobile")
        native = self.node.dump()
        require(native == snapshot["payload"]["dbr"] and native["NodeHandle"] == row["cell"]
                and all(native[k] == self.template[k] for k in ("TK","P","dll"))
                and np.allclose(native["dul"],bounds,rtol=1e-14,atol=0)
                and native["xDC"][self.solid] == row["result"]["stock_mol"],
                "DBR readback or cell inventory mismatch")
        return native

    def advance(self, cell, feed, previous, prior, clock, dt, space):
        bounds = self.template["dul"].copy()
        if space is not None:
            require(space.upper <= bounds[self.solid], "Support exceeds native range")
            bounds[self.solid] = float(space.upper)
        trial = self.restore(previous,bounds) if previous else dict(self.template,dul=bounds)
        bulk = total(amounts(feed), prior)
        trial.update(NodeHandle=cell, Tm=clock, dt=0.,
                     bIC=[bulk[k] for k in self.report["components"]])
        output, info = self.node.solve(trial, same_domain_guess=previous is not None)
        require(all(output[k] == self.template[k] for k in ("TK","P","dll"))
                and np.allclose(output["dul"],bounds,rtol=1e-14,atol=0)
                and all(x >= 0 and (i in self.allowed or x == 0.)
                        for i,x in enumerate(output["xDC"])), "Invalid phase or physical constraints")
        audit = audit_dbr(self.binding, output)
        require(all(abs(v) <= 1e-12 + 1e-11*abs(bulk[k])
                    for k,v in audit["bIC_minus_species_mol"].items()), "DBR species do not close")
        aqueous, = audit["aqueous"]
        row = self.codec.pack(dict(cell=cell), {"mobile":self.node.snapshot(cell,"mobile")}, film=False)
        return row, dict(stock_mol=output["xDC"][self.solid], aqueous_mol=aqueous["aqueous_mol"],
                         pH=output["pH"], solvent_kg=aqueous["solvent_kg"],
                         solution_m3=aqueous["solution_m3"], native=info | dict(iterations=output["IterDone"]))

    def close(self):
        self.worker.close()


class RmExchange:
    """One logical reactor per independent batch. Keep the live RM between accepted steps."""
    def __init__(self, worker, model, spec, revision):
        self.worker = worker
        self.revision = revision
        self.cell = None
        self.live = None
        db = spec["database_id"]
        feed = amounts(model["stages"][0]["feed_mol"][0])
        # Initialization only declares the basis. SetConcentrations replaces all water.
        recipe = dict(recipe_id="basis", database_id=db, temperature_C=model["temperature_C"],
                      absolute_pressure_Pa=model["pressure_Pa"], pH=7., pe=4., solution_units="mol/L",
                      analytical_component_totals={k:feed[k] for k in ("C","Ca","Cl","Mg")},
                      charge_balance_component="pH")
        self.config = dict(database_id=db, chemistry_engine=spec["chemistry_engine"], phases=["Calcite"],
                           recipes=[recipe], initial="basis", equilibrium=["Calcite"], kinetics={}, gas_screen=None)
        from ..continuous_ht import PARENTS, slice_bytes
        self.slice = (slice_bytes(db, model["temperature_C"], model["pressure_Pa"]/1e6)
                      if db in PARENTS else None)
        if self.slice is not None:
            # Keep the basis declaration dilute at high T. Actual component
            # totals including solvent and oxygen are applied in advance().
            recipe.update(pH=5., pe=0., analytical_component_totals={
                "C":1.e-5, "Ca":1.e-5, "Cl":2.01e-3, "Mg":1.e-3})
        self.report = self.open(0.)
        require(set(self.report["components"]) == {"C","Ca","Cl","Mg","H","O","H2O","Charge"},
                "Unexpected RM solvent basis")
        self.report["model_sha256"] = fingerprint(self.config)

    def open(self, stock):
        # One representative litre of pore water. Scaling.factor is exactly one.
        if self.slice is not None:
            from hashlib import sha256
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"exchange.dat"
                path.write_bytes(self.slice)
                config = dict(self.config, database_override=(path, sha256(self.slice).hexdigest()))
                return self.worker.initialize(config, np.array([[stock]],float), np.array([.002]), np.array([.001]))
        return self.worker.initialize(self.config, np.array([[stock]],float), np.array([.002]), np.array([.001]))

    def restore(self, row):
        raw = row["rm"]
        require(raw["schema"] == "frreact.exchange-rm/1" and raw["cell"] == row["cell"]
                and raw["revision"] == self.revision and raw["domain"] == "mobile",
                "RM checkpoint binding mismatch")
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path/"checkpoint.json").write_text(json.dumps(raw["meta"]))
            (path/"engine.raw").write_bytes(b64decode(raw["raw"],validate=True))
            self.worker.restore(path, None)
        self.cell, self.live = row["cell"], fingerprint(row)

    def advance(self, cell, feed, previous, prior, clock, dt, space):
        if previous:
            if self.live != fingerprint(previous) or self.cell != cell:
                self.restore(previous)
            require(abs(self.worker.engine.time - (clock-dt)) <= 1e-12*clock, "RM clock mismatch")
        w = self.worker
        m = amounts(feed)
        m["Charge"] = m.pop("Zz")
        m["H2O"] = feed["H2O"]
        m["H"] -= 2*m["H2O"]
        m["O"] -= m["H2O"]
        out = w.run(np.array([[m[k] for k in w.engine.components]]), clock, dt,
                    limits=space.limits() if space is not None else None)
        water = dict(zip(w.engine.components, map(float,out["c"][0]), strict=True))
        water["Zz"] = water.pop("Charge")
        solvent = water.pop("H2O")
        water["H"] += 2*solvent
        water["O"] += solvent
        h,o,kg,litres = map(float,out["native_solution_scalars"][0])
        require(max(abs(water["H"]-h),abs(water["O"]-o)) < 1e-9, "RM water counted twice")
        with TemporaryDirectory() as folder:
            path = Path(folder)/"native"
            meta = w.checkpoint(path)
            payload = b64encode((path/"engine.raw").read_bytes()).decode("ascii")
        row = dict(cell=cell,rm=dict(schema="frreact.exchange-rm/1",cell=cell,domain="mobile",
                                    revision=self.revision,meta=meta,raw=payload))
        require(bool(out["SI_valid"][0,0]), "Undefined Calcite saturation index")
        return row, dict(stock_mol=float(out["stock_mol"][0,0]), aqueous_mol=water,
                         pH=float(out["pH"][0]), solvent_kg=kg, solution_m3=litres/1000.,
                         native=dict(SI=float(out["SI_native"][0,0]),SI_valid=bool(out["SI_valid"][0,0])))

    def close(self):
        self.worker.close()


class ExchangeRank:
    """Candidate states are private until the coordinator publishes the full generation."""
    def __init__(self, rank, size, record, owned):
        self.model, spec = validate_input(record)
        self.owned = owned
        self.adapters = {}
        self.workers = []
        self.kind = engine(spec)
        try:
            for cell in owned:
                worker = ReactionWorker(rank, size)
                self.workers.append(worker)
                adapter = worker.exchange_adapter(self.model, spec, record["sha256"])
                if self.kind == GEMS:
                    self.adapters = dict.fromkeys(owned, adapter)
                    break
                self.adapters[cell] = adapter
            self.report = adapter.report
            require(all(a.report == self.report for a in self.adapters.values()), "Inconsistent local runtime")
            if self.kind != GEMS:
                require(self.report["database_sha256"] == record["input"]["database_sha256"],
                        "Loaded PHREEQC database differs from frozen input")
                binding = library_binding(spec)
                require(binding["engine_sha256"] == self.report["engine_sha256"], "RM extension mismatch")
                self.report.update(binding)
                for cell,a in self.adapters.items():
                    stock = self.model["initial_calcite_mol"][cell]
                    if stock:
                        a.close()
                        a.open(stock)
            require(all(self.report[k] == v for k,v in record["input"]["libraries"].items()),
                    "Native runtime differs from frozen input")
        except BaseException:
            self.close()
            raise

    def trial(self, index, parents):
        require([p["cell"] for p in parents] == (self.owned if index else []), "Wrong parent coverage")
        stage = self.model["stages"][index]
        clock = sum(s["duration_s"] for s in self.model["stages"][:index+1])
        rows = []
        for offset, cell in enumerate(self.owned):
            previous = parents[offset] if index else None
            prior = previous["result"]["stock_mol"] if previous else self.model["initial_calcite_mol"][cell]
            feed = stage["feed_mol"][cell]
            a = self.adapters[cell]
            if self.kind != GEMS and previous:
                require(a.live is None or a.live == fingerprint(previous), "Stale live RM parent")
            space = Space(self.model,cell,prior) if "space" in self.model else None
            row, out = a.advance(cell,feed,previous,prior,clock,stage["duration_s"],space)
            if space is not None:
                out["space"] = space.verify(out["stock_mol"])
            require(0 < out["solvent_kg"] < np.inf and 0 < out["solution_m3"] < np.inf,
                    "Invalid solvent or solution")
            residual = check_balance(feed,prior,out["stock_mol"],out["aqueous_mol"],out["pH"])
            expelled = previous["result"]["aqueous_mol"] if previous else {}
            row["result"] = dict(out, prior_mol=prior, residual_mol=residual, cell=cell,
                                 exported_aqueous_mol=expelled, incoming_aqueous_mol=amounts(feed))
            rows.append(row)
            if self.kind != GEMS:
                a.live, a.cell = fingerprint(row), cell
        return rows

    def close(self):
        for worker in self.workers:
            worker.close()
