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
root = Path.cwd() / 'evaluation'
images = root / 'images'
images.mkdir(parents=True, exist_ok=True)
s = requests.Session()
s.headers['User-Agent'] = 'PCB-Education-Evaluation/2.0 (student research; contact: ' + input('Contact email for Wikimedia requests: ').strip() + ')'
class RateLimited(Exception): pass

def get(url, **kwargs):
    r = s.get(url, timeout=90, **kwargs)
    if r.status_code == 429:
        raise RateLimited('Rate limited. Retry-After: ' + r.headers.get('Retry-After', 'not specified'))
    r.raise_for_status()
    return r

def clean(v): return html.unescape(re.sub('<[^>]+>', '', v)).strip()
fields = ['image_id','filename','board_type','source','license','author','license_url','original_url','width','height','component_density','notes']
manifest = root / 'image_manifest.csv'
rows = {}
if manifest.exists():
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row.get('license') and (images / row['filename']).is_file(): rows[row['filename']] = row
failures = []
def save():
    with manifest.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(sorted(rows.values(), key=lambda r:r['filename']))
    (root/'download_failures.txt').write_text('\n'.join(failures), encoding='utf-8')
try:
    # Recover metadata for existing images first.
    order = sorted(enumerate(BOARDS, 1), key=lambda x: not (images / f'pcb_{x[0]:02d}_{x[1][0]}.jpg').exists())
    for i, (kind, title) in order:
        filename = f'pcb_{i:02d}_{kind}.jpg'
        path = images / filename
        if filename in rows: continue
        try:
            response = get('https://commons.wikimedia.org/w/api.php', params={'action':'query','format':'json','titles':'File:'+title,'prop':'imageinfo','iiprop':'url|extmetadata|size','iiurlwidth':1920}).json()
            info = next(iter(response['query']['pages'].values()))['imageinfo'][0]
            meta = info.get('extmetadata', {})
            def field(k): return clean(meta.get(k, {}).get('value', ''))
            license = field('LicenseShortName')
            if not license: raise ValueError('Missing license metadata')
            if not path.exists():
                time.sleep(5)
                url = info.get('thumburl')
                if not url: raise ValueError('No thumbnail available; inspect source manually')
                raw = get(url.split('?')[0]).content
                with Image.open(BytesIO(raw)) as im:
                    im.convert('RGB').save(path, quality=95)
            with Image.open(path) as im: w,h = im.size
            rows[filename] = dict(image_id=f'{i:02d}',filename=filename,board_type=kind,source=info['descriptionurl'],license=license,author=field('Artist'),license_url=field('LicenseUrl'),original_url=info['url'],width=w,height=h,component_density='',notes='JPEG conversion; thumbnail or previously downloaded original; verify overlap')
            print(f'[{len(rows)}/20] {filename}: {w}x{h}')
            save()
        except RateLimited as e:
            failures.append(f'{title}: {e}'); print(e); print('Stopping. Resume later after the rate limit expires.'); break
        except Exception as e:
            failures.append(f'{title}: {e}'); print(f'FAILED {title}: {e}'); save()
        time.sleep(10)
except KeyboardInterrupt:
    print('Interrupted; saving progress.')
finally:
    save()
    with zipfile.ZipFile(root/'pcb_evaluation_images.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write(manifest,'image_manifest.csv')
        for row in rows.values(): z.write(images/row['filename'],'images/'+row['filename'])
    print(f'Completed: {len(rows)}/20. Progress saved.')
