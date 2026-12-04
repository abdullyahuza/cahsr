"""Builds paddy_eval_224.zip for rice_reliability.ipynb from the local PaddyDoctor copy.

Removes exact duplicates and images whose copies carry conflicting labels, keeps the audit's scene group,
and resizes to 224 x 224 the same way the notebook's evaluation transform would.
Usage: python prepare_paddy.py ~/rldd/paddydoctor10 paddy_eval_224.zip
"""
import csv, io, os, sys, zipfile
from PIL import Image

root, out = os.path.expanduser(sys.argv[1]), sys.argv[2]
rows = list(csv.DictReader(open(f'{root}/metadata.csv')))
keep = [r for r in rows if r['exact_dup'] != 'True' and r['label_conflict'] != 'True']
with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['file', 'label', 'scene_group', 'variety'])
    for r in keep:
        im = Image.open(f"{root}/images/{r['label']}/{r['file']}").convert('RGB').resize((224, 224), Image.BILINEAR)
        b = io.BytesIO()
        im.save(b, 'JPEG', quality=90)
        z.writestr(f"paddy_eval/images/{r['label']}/{r['file']}", b.getvalue())
        w.writerow([r['file'], r['label'], r['scene_group'], r['variety']])
    z.writestr('paddy_eval/manifest.csv', buf.getvalue())
print(f'{len(keep)} of {len(rows)} images, {os.path.getsize(out) / 1e6:.0f} MB')
