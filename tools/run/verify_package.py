import json, platform, sys
mods=['numpy','pandas','scipy','openpyxl','matplotlib','torch','sklearn']
out={'python':sys.version,'executable':sys.executable,'platform':platform.platform()}
for m in mods:
 try:
  x=__import__(m); out[m]=getattr(x,'__version__','unknown')
 except Exception as e: out[m]=f'ERROR: {e}'
print(json.dumps(out,indent=2))
