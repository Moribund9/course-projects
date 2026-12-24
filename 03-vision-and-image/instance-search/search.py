"""Independent instance retrieval implementation. See README.md before use."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def natural(path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', path.name)]


def images(folder):
    paths = sorted((p for p in Path(folder).iterdir() if p.suffix.lower() in EXTENSIONS), key=natural)
    if not paths:
        raise ValueError(f'No images: {folder}')
    return paths


def read_image(path):
    with Image.open(path) as image:
        return image.convert('RGB')  # Preserve stored pixel coordinates; do not EXIF-rotate.


def query_boxes(path, size, cfg):
    w, h = size
    rows = []
    for line_no, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        values = [float(v) for v in re.split(r'[,\s]+', line)]
        if len(values) != 4:
            raise ValueError(f'{path}:{line_no}: require exactly four coordinates per box')
        a, b, c, d = values
        if cfg['normalized']:
            a, c, b, d = a*w, c*w, b*h, d*h
        else:
            a -= cfg.get('coordinate_base', 0)
            b -= cfg.get('coordinate_base', 0)
            if cfg['box_format'] == 'xyxy':
                c -= cfg.get('coordinate_base', 0)
                d -= cfg.get('coordinate_base', 0)
        if cfg['box_format'] == 'xywh':
            c, d = a+c, b+d
        elif cfg['box_format'] != 'xyxy':
            raise ValueError('box_format must be xyxy or xywh')
        if not (0 <= a < c <= w and 0 <= b < d <= h):
            raise ValueError(f'{path}:{line_no}: invalid box {(a,b,c,d)} for {size}')
        rows.append([int(a), int(b), int(np.ceil(c)), int(np.ceil(d))])
    if not rows:
        raise ValueError(f'No boxes in {path}')
    return rows


def dataset(cfg):
    gallery, queries = images(cfg['gallery']), images(cfg['queries'])
    if len(gallery) != cfg['expected_gallery'] or len(queries) != cfg['expected_queries']:
        raise ValueError(f'Counts: gallery={len(gallery)}, queries={len(queries)}; check configuration')
    names = [p.stem for p in gallery]
    if len(set(names)) != len(names) or any(not x.isdigit() for x in names):
        raise ValueError('Gallery stems must be unique numeric image IDs')
    boxes = [query_boxes(Path(cfg['boxes']) / (p.stem+'.txt'), read_image(p).size, cfg) for p in queries]
    return gallery, queries, boxes


def proposals(size, scales):
    w, h = size
    out = []
    for scale in scales:
        if not 0 < scale <= 1:
            raise ValueError('deep_scales must lie in (0,1]')
        bw, bh = max(1, round(w*scale)), max(1, round(h*scale))
        for y in (0, (h-bh)//2, h-bh):
            for x in (0, (w-bw)//2, w-bw):
                box = [x, y, x+bw, y+bh]
                if box not in out:
                    out.append(box)
    return out


class Deep:
    def __init__(self, cfg):
        import torch
        from torchvision.models import resnet50, ResNet50_Weights
        self.torch = torch
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if cfg['device'] == 'auto' else cfg['device']
        torch.manual_seed(0)
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        self.model = torch.nn.Sequential(*list(model.children())[:-1]).to(self.device).eval()
        self.transform = weights.transforms()
        self.batch = cfg['batch_size']

    def encode(self, crops):
        features = []
        with self.torch.inference_mode():
            for start in range(0, len(crops), self.batch):
                batch = self.torch.stack([self.transform(c) for c in crops[start:start+self.batch]]).to(self.device)
                x = self.model(batch).flatten(1)
                x = self.torch.nn.functional.normalize(x, dim=1)
                features.append(x.cpu().numpy())
        return np.concatenate(features)


def sift_extract(image, cfg):
    import cv2
    scale = min(1., cfg['sift_max_side']/max(image.size))
    small = image.resize((max(1, round(image.width*scale)), max(1, round(image.height*scale))))
    gray = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)
    keys, desc = cv2.SIFT_create(nfeatures=cfg['sift_features']).detectAndCompute(gray, None)
    if desc is None:
        return np.empty((0,2), np.float32), np.empty((0,128), np.float32)
    desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1e-8)
    return np.float32([k.pt for k in keys])/scale, np.sqrt(desc).astype(np.float32)


def sift_match(query, target, size, target_size):
    import cv2
    qp, qd = query
    tp, td = target
    if len(qd) < 4 or len(td) < 4:
        return 0., None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(qd, td, k=2)
    good = [a for pair in pairs if len(pair) == 2 for a,b in [pair] if a.distance < .75*b.distance]
    # A train point can support at most one correspondence.
    unique = {}
    for match in sorted(good, key=lambda m: m.distance):
        unique.setdefault(match.trainIdx, match)
    good = list(unique.values())
    if len(good) < 4:
        return len(good)*.001, None
    matrix, mask = cv2.findHomography(np.float32([qp[m.queryIdx] for m in good]), np.float32([tp[m.trainIdx] for m in good]), cv2.RANSAC, 5.)
    if matrix is None or mask is None:
        return len(good)*.001, None
    w,h = size
    corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
    polygon = cv2.perspectiveTransform(corners, matrix).reshape(-1,2)
    tw,th = target_size
    valid = np.isfinite(polygon).all() and cv2.isContourConvex(polygon.astype(np.float32))
    area = abs(cv2.contourArea(polygon.astype(np.float32))) if valid else 0
    if not valid or not 16 <= area <= 1.5*tw*th or int(mask.sum()) < 4:
        return len(good)*.001, None
    x1,y1 = np.maximum(polygon.min(axis=0), [0,0])
    x2,y2 = np.minimum(polygon.max(axis=0), [tw,th])
    if x2 <= x1 or y2 <= y1:
        return len(good)*.001, None
    return float(mask.sum()) + float(mask.mean())*.1, [float(x1),float(y1),float(x2),float(y2)]


def fingerprint(path, cfg, method):
    stat = path.stat()
    payload = [str(path.resolve()), stat.st_size, stat.st_mtime_ns, method, cfg]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def run(cfg, method):
    gallery, queries, boxes = dataset(cfg)
    root = Path(cfg['output']) / method
    cache = root / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    engine = Deep(cfg) if method == 'deep' else None
    query_features = []
    query_sizes = []
    for path, bxs in zip(queries, boxes):
        im = read_image(path)
        crops = [im.crop(b) for b in bxs]
        query_sizes.append([c.size for c in crops])
        query_features.append(engine.encode(crops) if engine else [sift_extract(c,cfg) for c in crops])
    scores = np.zeros((len(queries),len(gallery)), np.float32)
    # Store boxes for every query instance on the current top ten images only.
    best = [[] for _ in queries]
    for gi,path in enumerate(gallery):
        im = read_image(path)
        cp = cache / (fingerprint(path,cfg,method)+'.npz')
        if cp.exists():
            with np.load(cp, allow_pickle=False) as z:
                feat = z['features']
                regions = z['regions']
        else:
            if engine:
                regions = np.asarray(proposals(im.size,cfg['deep_scales']))
                feat = engine.encode([im.crop(tuple(b)) for b in regions])
            else:
                regions, feat = sift_extract(im,cfg)
            temp = cp.with_suffix('.tmp')
            with temp.open('wb') as f:
                np.savez_compressed(f, features=feat, regions=regions)
            temp.replace(cp)
        for qi,qf in enumerate(query_features):
            if engine:
                sim = qf @ feat.T
                indices = sim.argmax(axis=1)
                score = float(sim[np.arange(len(qf)),indices].mean())
                found = regions[indices].tolist()
            else:
                matches = [sift_match(q,(regions,feat),size,im.size) for q,size in zip(qf,query_sizes[qi])]
                score = float(np.mean([m[0] for m in matches]))
                found = [m[1] for m in matches]
            scores[qi,gi] = score
            best[qi].append((score,gi,found))
            best[qi].sort(key=lambda item: (-item[0],item[1]))
            del best[qi][10:]
        if gi % 25 == 0 or gi+1 == len(gallery):
            print(f'{method}: {gi+1}/{len(gallery)}', flush=True)
    order = np.argsort(-scores,axis=1,kind='stable')
    with (root/'rankList.txt').open('w',encoding='utf-8') as f:
        for qi,row in enumerate(order):
            f.write(f'Q{qi+1}: '+ ' '.join(gallery[i].stem for i in row)+'\n')
    manifest = {'method':method,'config':cfg,'query_order':[p.name for p in queries], 'gallery_order':[p.name for p in gallery], 'top10':best}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    np.save(root/'scores.npy',scores)
    render(root,gallery,queries,boxes,best)
    validate(root/'rankList.txt',[p.stem for p in gallery],len(queries))


def render(root,gallery,queries,boxes,best):
    for qi in range(min(5,len(queries))):
        items = [(queries[qi],boxes[qi],'QUERY')]
        items += [(gallery[g],b,f'{i+1}: {gallery[g].stem} score={s:.4f}') for i,(s,g,b) in enumerate(best[qi])]
        sheet = Image.new('RGB',(5*280,3*240),'white')
        for index,(path,bxs,label) in enumerate(items):
            im = read_image(path)
            draw = ImageDraw.Draw(im)
            for bi,box in enumerate(bxs):
                if box is not None:
                    draw.rectangle(tuple(box),outline=['red','lime','cyan','yellow'][bi%4],width=max(2,im.width//150))
            tile = ImageOps.contain(im,(276,205))
            x,y = (index%5)*280,(index//5)*240
            sheet.paste(tile,(x,y))
            ImageDraw.Draw(sheet).text((x+3,y+207),label,fill='black')
            if any(b is None for b in bxs):
                ImageDraw.Draw(sheet).text((x+3,y+222),'Localization unavailable',fill='red')
        sheet.save(root/f'Q{qi+1}_top10.jpg',quality=95)


def validate(path,ids,count):
    lines = path.read_text(encoding='utf-8').splitlines()
    if len(lines) != count:
        raise ValueError('Wrong number of ranking rows')
    for i,line in enumerate(lines):
        prefix,values = line.split(':',1)
        names = values.split()
        if prefix != f'Q{i+1}' or len(names) != len(ids) or set(names) != set(ids):
            raise ValueError(f'Invalid or duplicate IDs at row {i+1}')
    print(f'Validated {count} rows, {len(ids)} IDs each')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=['inspect','sift','deep','validate'])
    parser.add_argument('--config',default='config.json')
    parser.add_argument('--rank')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    if args.command in ('sift','deep'):
        run(cfg,args.command)
    else:
        g,q,b = dataset(cfg)
        if args.command == 'validate':
            if not args.rank:
                parser.error('--rank required')
            validate(Path(args.rank),[p.stem for p in g],len(q))
        else:
            root = Path(cfg['output']); root.mkdir(parents=True,exist_ok=True)
            manifest = {'gallery_count':len(g),'queries':[{'row':i+1,'file':p.name,'boxes':bx} for i,(p,bx) in enumerate(zip(q,b))]}
            (root/'inspection.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            render(root,g,q,b,[[] for _ in q])
            print('Inspection written. Verify query ordering and coordinate overlays before running.')


if __name__ == '__main__':
    main()
