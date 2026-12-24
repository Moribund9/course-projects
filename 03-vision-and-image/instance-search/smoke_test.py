"""Temporary synthetic data only; no network, torch or cv2 needed."""
import tempfile
from pathlib import Path
from PIL import Image
from search import dataset, proposals, validate, render

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    for name in ['gallery','query','boxes','out']:
        (root/name).mkdir()
    for name in ['10','2','1']:
        Image.new('RGB',(100,80),'gray').save(root/'gallery'/f'{name}.jpg')
    Image.new('RGB',(100,80),'blue').save(root/'query'/'1.jpg')
    (root/'boxes'/'1.txt').write_text('10 10 60 50\n20 20 70 60\n')
    cfg = dict(gallery=str(root/'gallery'),queries=str(root/'query'),boxes=str(root/'boxes'),expected_gallery=3,expected_queries=1,box_format='xyxy',normalized=False)
    g,q,b = dataset(cfg)
    assert [p.stem for p in g] == ['1','2','10']
    assert len(b[0]) == 2
    assert proposals((100,80),[1.]) == [[0,0,100,80]]
    rank = root/'rank.txt'
    rank.write_text('Q1: 2 10 1\n')
    validate(rank,['1','2','10'],1)
    rank.write_text('Q1: 2 2 1\n')
    try:
        validate(rank,['1','2','10'],1)
    except ValueError:
        pass
    else:
        raise AssertionError('Duplicate ranking accepted')
    render(root/'out',g,q,b,[[(1.,0,[[1,1,40,40],None])]])
    assert (root/'out'/'Q1_top10.jpg').is_file()
print('Smoke checks passed: ordering, multiple boxes, proposals, ranking rejection, visualization.')
