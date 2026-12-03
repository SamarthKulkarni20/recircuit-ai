import csv, html, re, time, zipfile
from pathlib import Path
import requests
from PIL import Image
from io import BytesIO

BOARDS = [
('computer','A1 CPU PCB.jpg'),
('computer','ABC1600 CPU-card.jpg'),
('computer','Adaptec ACB-4000A SASI card.jpg'),
('computer','ClearFog-base.jpg'),
('power_supply','Dell E2210f - power supply unit-2137.jpg'),
('power_supply','Dell Professional P2212H - power supply board-9911.jpg'),
('power_supply','P4000 PSU PCB.jpg'),
('power_supply','Board 1 which should be converted to a LAB power supply.jpg'),
('controller','Adafruit FLORA Board.jpg'),
('controller','RP2350 GPIO Expansion Card.jpg'),
('controller',"Circuit imprimé autour d'un STM32.jpg"),
('controller','Controller board (14837601847).jpg'),
('communication','3G Wi-Fi Router - board-49856.jpg'),
('communication','BT Hume Hub 3.0 Type A circuit board.jpg'),
('communication','1&1 NetXXL powered by FRITZ! - mainboard-1822.jpg'),
('communication','CCCModemplatine.jpg'),
('consumer','Akai RC-C55 - board-1115.jpg'),
('consumer','Motorola V171 - board-1515.jpg'),
('consumer','CD Boombox PC500BE - display board-2618.jpg'),
('consumer','Canon LD 8M2 Keyboard PCB.jpg'),
]
root=Path.cwd()/'evaluation'; images=root/'images'; images.mkdir(parents=True,exist_ok=True)
s=requests.Session(); s.headers['User-Agent']='PCB-Education-Evaluation/1.0 (local educational image collection; Python requests)'
def get(url, **kwargs):
    for attempt in range(3):
        try:
            r=s.get(url,timeout=90,**kwargs); r.raise_for_status(); return r
        except requests.RequestException:
            if attempt==2: raise
            time.sleep(5*(attempt+1))
def clean(v): return html.unescape(re.sub('<[^>]+>','',v)).strip()
rows=[]; failures=[]
for i,(kind,title) in enumerate(BOARDS,1):
    try:
        response=get('https://commons.wikimedia.org/w/api.php',params={'action':'query','format':'json','titles':'File:'+title,'prop':'imageinfo','iiprop':'url|extmetadata|size'}).json()
        p=next(iter(response['query']['pages'].values())); info=p['imageinfo'][0]; meta=info.get('extmetadata',{})
        def field(k): return clean(meta.get(k,{}).get('value',''))
        license=field('LicenseShortName')
        if not license: raise ValueError('License metadata missing; inspect source manually')
        filename=f'pcb_{i:02d}_{kind}.jpg'; path=images/filename
        if not path.exists():
            raw=get(info['url']).content
            im=Image.open(BytesIO(raw)); im.load(); im=im.convert('RGB'); im.save(path,quality=96,subsampling=0)
        with Image.open(path) as im: w,h=im.size
        rows.append(dict(image_id=f'{i:02d}',filename=filename,board_type=kind,source=info['descriptionurl'],license=license,author=field('Artist'),license_url=field('LicenseUrl'),original_url=info['url'],width=w,height=h,component_density='',notes='Converted to JPEG; inspect image suitability and dataset overlap'))
        print(f'[{i}/20] {filename}: {w}x{h} | {license}')
    except Exception as e:
        failures.append((title,str(e))); print(f'FAILED {title}: {e}')
    time.sleep(1)
fields=['image_id','filename','board_type','source','license','author','license_url','original_url','width','height','component_density','notes']
manifest=root/'image_manifest.csv'
with manifest.open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
with zipfile.ZipFile(root/'pcb_evaluation_images.zip','w',zipfile.ZIP_DEFLATED) as z:
    z.write(manifest,'image_manifest.csv')
    for row in rows: z.write(images/row['filename'],'images/'+row['filename'])
(root/'download_failures.txt').write_text('\n'.join(f'{t}: {e}' for t,e in failures),encoding='utf-8')
print(f'Completed: {len(rows)}/20. ZIP: {root / "pcb_evaluation_images.zip"}')
if failures: print('Inspect evaluation/download_failures.txt and rerun if necessary.')
