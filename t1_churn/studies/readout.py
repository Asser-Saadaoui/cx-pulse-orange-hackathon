import json,re,sys
n=json.load(open(sys.argv[1]))
for i,c in enumerate(n['cells']):
    for o in c.get('outputs',[]):
        t=''.join(o.get('text',[])) or ''.join(o.get('data',{}).get('text/plain',[])) or (o.get('ename','')+': '+o.get('evalue','') if 'ename' in o else '')
        t=re.sub(r'(MSI|PDV)_\w+|Z\d\d_\d{4}\w*','<token>',t)
        if t.strip() and 'Warning' not in t and '<Figure' not in t: print(f'[{i}]',t[:2500])
