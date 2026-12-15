"""A reviewed specimen is visible before A0 without a task, clock or queue position."""
from hashlib import sha256
import json
import unittest

from frreact_core.completion_status import preparation_rows


class PreparationRowsTest(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id=f'待登记样品 {i}',state='WAIT_INPUT') for i in range(1,6)]
        self.proof=json.dumps({'sample':'SyntheticRegion'}).encode()
        self.candidate=dict(sample='SyntheticRegion',reason='待 A0',verification_sha256=sha256(self.proof).hexdigest(),
                            state='RUNNING',kind='geohistory',accepted_clock_s=42)

    def listed(self,items,known=()):
        records={}
        def read(path):
            if path.name=='preparations.json':
                return items
            records[path]=self.proof
            return json.loads(self.proof)
        return preparation_rows(self.rows,[dict(sample=s) for s in known],read,records)

    def test_display_only(self):
        rows=self.listed([self.candidate]*2,['55R','57R'])
        self.assertEqual(len(rows),3)
        self.assertEqual(rows[0],dict(id='SyntheticRegion',state='WAIT_INPUT',reason='待 A0',
                                     preparation_sha256=self.candidate['verification_sha256']))
        self.assertEqual(rows[1:],self.rows[3:])

    def test_registration_replaces_candidate(self):
        self.assertEqual(self.listed([self.candidate],['SyntheticRegion']),self.rows[1:])

    def test_stale_or_invalid_metadata_never_changes_queue(self):
        for info in [None,{},[{}],[self.candidate|dict(sample='../x')],[self.candidate|dict(sample='55R')],
                     [self.candidate|dict(verification_sha256='0'*64)]]:
            self.assertEqual(self.listed(info),self.rows)
        self.proof=b'broken'
        self.assertEqual(self.listed([self.candidate]),self.rows)

    def test_existing_named_slots_untouched(self):
        self.rows[0]['id']='Already named'
        self.assertEqual(self.listed([self.candidate])[0],self.rows[0])
