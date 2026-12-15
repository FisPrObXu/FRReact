"""Exercise the extracted Qt reader and its navigation, without creating a project."""
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'.pydeps'),str(root/'frreact_core')]
from PySide6.QtWidgets import QApplication
from frreact_desktop.ui.manual import ManualDialog

app=QApplication([])
reader=ManualDialog()
reader.show()
app.processEvents()
if len(reader.topics)<2 or reader.index!=0:
    raise ValueError('No first topic')
first=reader.browser.toPlainText()
reader.next_button.click()
app.processEvents()
if reader.index!=1 or '统一流程' not in reader.browser.toPlainText():
    raise ValueError('Manual navigation failed')
reader.prev_button.click()
app.processEvents()
if reader.index!=0 or reader.browser.toPlainText()!=first:
    raise ValueError('Manual did not return to the first topic')
reader.close()
modules={}
for name,module in list(sys.modules.items()):
    path=getattr(module,'__file__',None)
    if path and name.startswith(('frreact_', 'geochemistry.', 'project_results.','Handle.')):
        modules[name]=str(Path(path).resolve().relative_to(root))
print(json.dumps(dict(topics=len(reader.topics),navigation='next/back',local_modules=modules)))
