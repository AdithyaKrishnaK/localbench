"""ARCHIVE helper: extract pure legacy reference functions without importing build."""
import ast,os
from pathlib import Path
if os.environ.get('SANDBOX_RUNTIME')!='1':raise RuntimeError('SRT required')
names='shortest schedule flips swaps paths rotation cover ttl merge groups prefix unique gaps'.split()
tree=ast.parse(Path('hard/build.py').read_text())
functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
Path('tests/oracles.py').write_text('"""Frozen pure reference oracles from original hard/build.py (SHA in manifest)."""\n'+ '\n\n'.join(ast.unparse(node) for node in functions)+'\n')
