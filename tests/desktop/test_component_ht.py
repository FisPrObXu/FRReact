"""Installed PyGCC component coverage and source validity checks."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from geochemistry import component_ht as c


def exact(source, name, temp=300., pressure=18.60):
    row, = [r for r in c.query(source, temp, pressure, name) if r["phase"] == name]
    return row


class Components(unittest.TestCase):
    def test_invalid(self):
        for name,t,p in ((c.SPEQ, 343., 18.6), (c.SPEQ,225.,16.), (c.SPEQ,np.nan,18.6),
                         (c.CT,227.,18.6), ("../unknown",300.,18.6)):
            with self.assertRaises(ValueError):
                c.query(name,t,p)
        with TemporaryDirectory() as folder, patch.object(c, "HOME", Path(folder)):
            (c.HOME/"index.json").write_bytes(b"{}")
            (c.HOME/"index.sha256").write_text("tampered")
            with self.assertRaisesRegex(ValueError,"Changed HT component index"):
                c.catalogue()

    @unittest.skipUnless((c.HOME/"index.json").is_file(), "Run the component builder first")
    def test_standards(self):
        meta = c.catalogue()[c.SPEQ]
        clay = meta["categories"].get("clay",0)
        self.assertEqual((meta["rows"]-clay,meta["missing"],meta["full"]-clay), (1610,60,1546))
        for key in ("MgHSiO3+","CaHSiO3+"):
            self.assertIsNotNone(exact(c.SPEQ,key)["G_J_mol"])
        rows,log_k,energy = c._data(c.SPEQ)
        by_name = {row["phase"]: energy[i] for i,row in enumerate(rows)}
        by_name["e-"] = np.zeros(energy.shape[1:])
        scale = 1.9872041*4.184*np.log(10.)*(np.asarray(c.ht.TEMPS[1:])+273.15)
        for row,k in zip(rows,log_k,strict=True):
            if row["reason"]:
                self.assertTrue(np.isnan(k).all())
            else:
                dg = sum(coeff*by_name[key] for key,coeff in row["terms"])
                np.testing.assert_allclose(-dg/scale, k, atol=1.e-10)
        self.assertAlmostEqual(exact(c.SPEQ,"Quartz")["logK"],-1.9367739891,places=7)
        self.assertAlmostEqual(exact(c.SPEQ,"OH-")["logK"],11.182169393,places=7)
        self.assertIsNone(exact(c.SPEQ,"BeOH+")["logK"])
        self.assertIsNone(exact(c.SPEQ,"Boehmite",227.5)["G_J_mol"])
        self.assertIsNotNone(exact(c.SPEQ,"Boehmite",225.)["G_J_mol"])
        self.assertIn("bilinear",exact(c.SPEQ,"Quartz",227.5,18.64)["status"])
        json.dumps(c.query(c.SPEQ,340.,18.68),allow_nan=False)

    @unittest.skipUnless((c.HOME/"index.json").is_file(), "Run the component builder first")
    def test_cli_csv(self):
        from frreact_desktop.tools import continuous_ht as cli
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as text:
            path = Path(folder)/"results.csv"
            cli.main(["--source", c.SPEQ, "--components","Quartz","--temperature","300",
                      "--pressure-mpa","18.60","--csv",str(path)])
            self.assertIn("Quartz",path.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(text.getvalue())["coverage"],c.catalogue()[c.SPEQ])

    @unittest.skipUnless((c.HOME/"llnl_HT_all.npz").is_file(), "Local registered data required")
    def test_registered(self):
        meta = c.catalogue()
        counts = (142,682,855,37)
        gaps = (55,689,185,19)
        for source,count,missing in zip(c.ht.PARENTS,counts,gaps,strict=True):
            active = meta[source+"_active"]
            self.assertEqual((active["rows"],active["full"],active["valid"]), (count,count,count*120))
            self.assertEqual(meta[source+"_all"]["missing"],missing)
            rows = c.query(source+"_all",300.,18.6)
            self.assertEqual(sum(r["logK"] is None for r in rows),missing)
        hf = exact("llnl_HT_all","HF(g)")
        self.assertNotEqual(hf["logK"],exact("llnl_HT_all","HF(g)",235.)["logK"])
        self.assertIsNone(exact("llnl_HT_all","Hf(g)")["logK"])
        self.assertIn("independent estimate",exact("pitzer_HT_all","Gaylussite")["status"])

    @unittest.skipUnless((c.ht.HOME/"index.json").is_file(), "CT database required")
    def test_ct(self):
        with TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            rows = c.query(c.CT,340.,18.60)
        self.assertEqual(len(rows),129)
        self.assertEqual(sum("Solid" in r["status"] for r in rows),24)
        self.assertTrue(all(np.isfinite(r["G_J_mol"]) for r in rows))
        self.assertEqual(sum("basis identity" in r["status"] for r in rows),20)
        self.assertIn("PyGCC",next(r for r in rows if r["phase"]=="Illite-Al")["method"])
        self.assertIn("extrapolation",next(r for r in rows if r["phase"]=="Ti(OH)3+")["status"])
