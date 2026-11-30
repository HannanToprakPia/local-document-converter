"""Lightweight tests; no model download or inference required."""
import unittest
from pathlib import Path
import tempfile
import convert_documents as c

class ConverterTests(unittest.TestCase):
    def test_graph(self):
        raw='diagram activity\nnode n1 initial\nnode n2 action "Create customer"\nnode n3 note "Callback"\nedge n1 n2 "Success"\nedge n2 n3 anchor\nedge n2 n4'
        r={'diagram_candidate':{'raw':raw}}
        md='\n'.join(c.diagram_markdown(r))
        self.assertIn('[UNVERIFIED]', md)
        self.assertIn('[UNVERIFIED ANNOTATION]', md)
        self.assertEqual(r['diagram_export_counts']['unresolved'],1)
        self.assertEqual(r['diagram_export_counts']['connections'],1)
    def test_routing(self):
        self.assertEqual(c.route_image([{'label':'logo','confidence':.99}]),'DECORATIVE')
        self.assertEqual(c.route_image([{'label':'flow_chart','confidence':.8}]),'DIAGRAM')
        self.assertEqual(c.route_image([{'label':'screenshot_from_computer','confidence':.8}]),'TEXTUAL')
    def test_spatial_ocr(self):
        rows=[{'text':'Status','box':[[0,0],[5,0],[5,5],[0,5]]},{'text':'Active','box':[[10,0],[15,0],[15,5],[10,5]]}]
        self.assertEqual(c.spatial_rows(rows),['Status | Active'])
    def test_output_path(self):
        old=(c.INPUT_DIR,c.OUTPUT_DIR)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                c.INPUT_DIR=Path(tmp)/'in'; c.OUTPUT_DIR=Path(tmp)/'out'
                self.assertEqual(c.output_path(c.INPUT_DIR/'architecture'/'system.pdf'),c.OUTPUT_DIR/'architecture'/'system.md')
        finally:
            c.INPUT_DIR,c.OUTPUT_DIR=old

if __name__=='__main__': unittest.main()
