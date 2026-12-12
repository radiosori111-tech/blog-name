# -*- coding: utf-8 -*-
import os, re, json, html, glob, sys, datetime
D = sys.argv[1] if len(sys.argv) > 1 else 'mate_econ'
IDS = ['meaning87','suji2573','swifty_7','yahoyaho08','totoro3123']
def strip(s):
    s = re.sub(r'<br\s*/?>', '\n', s)
    s = re.sub(r'<[^>]+>', '', s)
    return html.unescape(s).replace('​','').strip()
EMO = re.compile('[\U0001F300-\U0001FAFF☀-➿⭐✅❌]')
def post(path):
    h = open(path, encoding='utf-8', errors='ignore').read()
    m = re.search(r'<meta property="og:title" content="([^"]*)"', h)
    title = html.unescape(m.group(1)) if m else ''
    i = h.find('se-main-container')
    body = h[i:] if i >= 0 else h
    j = body.find('<div class="comment_area'); body = body[:j] if j > 0 else body
    chunks = re.split(r'<div class="se-component se-', body)[1:]
    types = {}; paras = []; heads = []; imgs = 0; tables = 0; links = []
    for c in chunks:
        t = re.match(r'[a-zA-Z]+', c).group(0)
        types[t] = types.get(t, 0) + 1
        if t in ('image','imageStrip','imageGroup','imageSlide'):
            imgs += max(1, len(re.findall(r'se-image-resource', c)))
        if t == 'table': tables += 1
        if t in ('sectionTitle','quotation'):
            heads.append(t[0] + ':' + ' '.join(strip(x) for x in re.findall(r'<p class="se-text-paragraph[^>]*>(.*?)</p>', c, re.S))[:80])
        if t == 'oglink':
            links.append(strip(' '.join(re.findall(r'class="se-oglink-title[^"]*"[^>]*>(.*?)<', c, re.S)))[:60])
        if t == 'text':
            for p in re.findall(r'<p class="se-text-paragraph[^>]*>(.*?)</p>', c, re.S):
                big = bool(re.search(r'se-fs-fs(2[4-9]|3\d)', p)) and len(strip(p)) < 60
                s = strip(p)
                if s:
                    paras.append(s)
                    if big: heads.append('b:' + s[:80])
    text = '\n'.join(paras)
    nospace = len(re.sub(r'\s', '', text))
    exp = {k: text.count(k) for k in ['저는','제가','저희','직접','내가','제 ']}
    colored = len(re.findall(r'style="color:\s*#(?!000000|333333)', body))
    bold = len(re.findall(r'se-text-paragraph[^>]*>[^<]*<span[^>]*se-ff[^>]*>\s*<b>|<b>', body))
    return dict(file=os.path.basename(path), title=title, chars_nospace=nospace, n_paras=len(paras),
        imgs=imgs, tables=tables, videos=types.get('video',0), stickers=types.get('sticker',0),
        components=types, heads=heads[:25], oglinks=links[:6], emoji=len(EMO.findall(text)),
        colored_spans=colored, bold_tags=bold, exp_words=exp,
        first=[p[:200] for p in paras[:4]], last=[p[:200] for p in paras[-3:]])
out = {}
for bid in IDS:
    r = {}
    try:
        rss = open(os.path.join(D, bid + '_rss.xml'), encoding='utf-8', errors='ignore').read()
        m = re.search(r'<channel>.*?<title>(.*?)</title>.*?<description>(.*?)</description>', rss, re.S)
        r['blog_title'] = strip(m.group(1)) if m else ''
        r['blog_desc'] = strip(m.group(2))[:200] if m else ''
        items = re.findall(r'<item>.*?<title>(.*?)</title>.*?<link>(.*?)</link>.*?<category>(.*?)</category>.*?<pubDate>(.*?)</pubDate>', rss, re.S)
        r['rss'] = [[strip(a)[:70], b.strip().split('/')[-1].split('?')[0], strip(c), d.strip()] for a,b,c,d in items[:30]]
    except Exception as e: r['rss_err'] = str(e)
    try:
        s = open(os.path.join(D, bid + '_list.json'), encoding='utf-8', errors='ignore').read()
        js = json.loads(s[s.find('{'):])
        its = js.get('result', {}).get('items', [])
        def dt(ms):
            try: return datetime.datetime.fromtimestamp(ms/1000).strftime('%m-%d %H:%M')
            except: return str(ms)
        r['list'] = [[dt(x.get('addDate',0)), str(x.get('logNo')), (x.get('titleWithInspectMessage') or x.get('title') or '')[:60],
                      x.get('sympathyCnt'), x.get('commentCnt'), x.get('categoryName') or x.get('categoryNo')] for x in its]
        if its: r['list_keys'] = sorted(its[0].keys())
    except Exception as e: r['list_err'] = str(e)
    r['posts'] = [post(p) for p in sorted(glob.glob(os.path.join(D, bid + '_2*.html')))]
    out[bid] = r
    json.dump(r, open(os.path.join(D, 'summary_' + bid + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
for bid in IDS:
    print(bid, os.path.getsize(os.path.join(D, 'summary_' + bid + '.json')))
