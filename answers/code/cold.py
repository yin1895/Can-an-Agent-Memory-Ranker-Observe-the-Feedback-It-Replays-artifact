from pathlib import Path
src=Path('loco.py').read_text()
assert "for arm,sel in d['ids'].items():" in src
src=src.replace("loc-{shard}","cold-{shard}").replace("if pos%total!=shard","if pos%total!=shard").replace("for arm,sel in d['ids'].items():","for arm,sel in reversed(list(d['ids'].items())):").replace("ans=llm(x,temperature","llm.reset()\n                ans=llm(x,temperature")
exec(compile(src,'cold_run','exec'))
