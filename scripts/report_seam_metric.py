# -*- coding: utf-8 -*-
"""The 2026-12-02 entry: how the chunk-seam jump is measured, where the frame-difference ratio fails, and what a
frame-by-frame blind labelling of scene 0052 shows about which jumps people can actually see."""
import html
import json
from pathlib import Path

INK, INK2, MUTED, GRID, RULE = '#37352f', '#55544e', '#9b9a92', '#efeee9', '#c9c8c2'
USER_BAND = '#f6ece1'
# line charts: one entity per hue, validated (light surface): R2 slot 1, real video slot 2, clean slot 3
LINE = {'r2_4000': ('#2a78d6', 'R2 第 4000 步'), 'gt': ('#eb6834', '真实视频'), 'clean': ('#1baf7a', 'clean 单行')}
# scatter verdicts: slots 7 / 4 / 5 so they never reuse a line-chart entity's hue; unjudged = hollow ring
VERDICT = {'jump': ('#6250d6', '人眼看出跳'), 'none': ('#eda100', '人眼判不跳'),
           'real': ('#e87ba4', '真实视频（没有 chunk）'), 'unjudged': (None, '还没判')}


def _f(v, spec='.2f'):
    return '—' if v is None else f'{v:{spec}}'


# ------------------------------------------------------------------ line charts
W, ML, MR, MT, MB = 960, 50, 120, 26, 28
PW = W - ML - MR


def _x(t):
    return ML + (t - 1) / 119 * PW


def line_chart(cid, title, unit, series, y0, y1, ticks, chunk_starts, user_ranges, height=200, ref=None,
               points=None, notes=(), tick_fmt='{:g}'):
    ph = height - MT - MB
    y = lambda v: MT + (y1 - min(max(v, y0), y1)) / (y1 - y0) * ph
    g = [f'<svg viewBox="0 0 {W} {height}" role="img" aria-label="{html.escape(title)}" data-chart="{cid}">']
    for lo, hi in user_ranges:
        g.append(f'<rect x="{_x(lo - .5):.1f}" y="{MT}" width="{_x(hi + .5) - _x(lo - .5):.1f}" height="{ph}" fill="{USER_BAND}"/>')
    for v in ticks:
        g.append(f'<line x1="{ML}" x2="{ML + PW}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/>'
                 f'<text x="{ML - 8}" y="{y(v) + 4:.1f}" text-anchor="end" class="ax">{tick_fmt.format(v)}</text>')
    if ref is not None:
        g.append(f'<line x1="{ML}" x2="{ML + PW}" y1="{y(ref):.1f}" y2="{y(ref):.1f}" stroke="{RULE}" stroke-width="1.2"/>')
    for e in chunk_starts:
        g.append(f'<line x1="{_x(e):.1f}" x2="{_x(e):.1f}" y1="{MT}" y2="{MT + ph}" stroke="{RULE}" stroke-dasharray="3 3"/>'
                 f'<text x="{_x(e):.1f}" y="{height - 9}" text-anchor="middle" class="ax">{e}</text>')
    g.append(f'<text x="{ML + PW}" y="{height - 9}" text-anchor="end" class="ax">帧</text>'
             f'<text x="{ML - 30}" y="{MT - 12}" class="ax unit">{html.escape(unit)}</text>')
    ends = []
    for key, color, name, vals in series:
        d = 'M' + ' L'.join(f'{_x(t):.1f},{y(v):.1f}' for t, v in enumerate(vals, 1))
        g.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        ends.append([y(sum(vals[-6:]) / 6), color, name])
    if points:
        for t, v in points:
            g.append(f'<circle cx="{_x(t):.1f}" cy="{y(v):.1f}" r="4.5" fill="{series[0][1]}" stroke="#fff" stroke-width="2"/>')
    for t, v, text, dx, dy in notes:
        g.append(f'<text x="{_x(t) + dx:.1f}" y="{y(v) + dy:.1f}" class="note">{html.escape(text)}</text>')
    if len(series) > 1:  # direct labels, pushed apart so they never overlap
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
        for ly, color, name in ends:
            g.append(f'<line x1="{ML + PW + 8}" x2="{ML + PW + 20}" y1="{ly:.1f}" y2="{ly:.1f}" stroke="{color}" stroke-width="2"/>'
                     f'<text x="{ML + PW + 25}" y="{ly + 4:.1f}" class="lab">{html.escape(name)}</text>')
    g.append(f'<line class="xhair" x1="0" x2="0" y1="{MT}" y2="{MT + ph}" stroke="{INK2}" stroke-width="1" visibility="hidden"/>')
    g.append(f'<rect class="hit" x="{ML}" y="{MT}" width="{PW}" height="{ph}" fill="transparent"/></svg>')
    spec = dict(y0=y0, y1=y1, mt=MT, ph=ph,
                series=[dict(name=n, color=c, values=v) for _, c, n, v in series])
    return (f'<figure class="seam-chart"><figcaption>{title}</figcaption>'
            f'<div class="chart-scroll"><div class="chart-box">{"".join(g)}<div class="tip" hidden></div></div></div></figure>'), spec


# ------------------------------------------------------------------ scatter
def scatter(rows):
    w, h, ml, mr, mt, mb = 960, 380, 58, 30, 18, 48
    pw, ph = w - ml - mr, h - mt - mb
    x0, x1, y0, y1 = 0.8, 4.0, 0, 8
    X = lambda v: ml + (v - x0) / (x1 - x0) * pw
    Y = lambda v: mt + (y1 - v) / (y1 - y0) * ph
    g = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="交界的 RAFT 比值与超出量，按人眼判断着色" data-chart="scatter">',
         f'<rect x="{X(2.5):.1f}" y="{Y(y1):.1f}" width="{X(x1) - X(2.5):.1f}" height="{Y(2) - Y(y1):.1f}" fill="#f4f2fb" stroke="#cfc9f0" stroke-dasharray="4 3"/>',
         f'<text x="{X(2.55):.1f}" y="{Y(2.25):.1f}" class="note">暂定：比值 &gt; 2.5 且超出 &gt; 2 个灰度级</text>']
    for v in (0, 2, 4, 6, 8):
        g.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>'
                 f'<text x="{ml - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" class="ax">{v}</text>')
    for v in (1, 1.5, 2, 2.5, 3, 3.5, 4):
        g.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{mt}" y2="{mt + ph}" stroke="{GRID}"/>'
                 f'<text x="{X(v):.1f}" y="{mt + ph + 18}" text-anchor="middle" class="ax">{v:g}</text>')
    g.append(f'<text x="{ml + pw}" y="{h - 6}" text-anchor="end" class="ax">RAFT 比值：交界帧残差 ÷ 前后同相位帧残差 →</text>'
             f'<text x="{ml - 8}" y="{mt - 4}" text-anchor="end" class="ax unit">超出量（灰度级）</text>')
    label = {('0052/2078', 'R2 第 4000 步', 97): ('0052 第 97 帧 · 判不跳', 10, 16),
             ('0052/2078', 'R2 第 2000 步', 97): ('0052 第 97 帧 · R2 2000', 10, -8),
             ('0089/2115', 'R2 第 2000 步', 85): ('0089 第 85 帧 · R2 2000', 10, 4),
             ('0089/2115', 'R2 第 4000 步', 85): ('R2 4000', -60, -8),
             ('0089/2115', '混训第 1500 步', 85): ('混训 1500', 10, 4),
             ('0153', '真实视频', 25): ('真实 0153', 10, -6),
             ('0062', '真实视频', 97): ('真实 0062', -64, 4),
             ('0151', '真实视频', 109): ('真实 0151（镜头快动）', 10, 4),
             ('0089/2115', 'R2 第 2000 步', 73): ('0089 第 73 帧 ×2', -70, 22)}
    hits = []
    for i, r in enumerate(rows):
        color = VERDICT[r['answer']][0]
        cx, cy = X(r['raft']), Y(r['excess'])
        if color:
            g.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{color}" stroke="#fff" stroke-width="2"/>')
        else:
            g.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#fff" stroke="{INK2}" stroke-width="2"/>')
        lab = label.get((r['scene'], r['variant'], r['frame']))
        if lab:
            g.append(f'<text x="{cx + lab[1]:.1f}" y="{cy + lab[2]:.1f}" class="lab">{html.escape(lab[0])}</text>')
        hits.append(f'<circle class="pt" data-i="{i}" cx="{cx:.1f}" cy="{cy:.1f}" r="13" fill="transparent"/>')
    g += hits
    g.append('</svg>')
    legend = ''.join(
        (f'<span><i style="background:{c}"></i>{html.escape(n)}</span>' if c else
         f'<span><i class="ring"></i>{html.escape(n)}</span>') for c, n in VERDICT.values())
    pts = [dict(t=f'{r["scene"]} · {r["variant"]} · 第 {r["frame"]} 帧', v=VERDICT[r['answer']][1],
                raft=r['raft'], excess=r['excess'], res=r['res'], nb=r['neighbours']) for r in rows]
    return (f'<figure class="seam-chart"><figcaption>每个点是一个交界：横轴是 RAFT 比值，纵轴是交界帧比前后多出来的残差</figcaption>'
            f'<div class="legend">{legend}</div><div class="chart-scroll"><div class="chart-box">{"".join(g)}'
            '<div class="tip" hidden></div></div></div></figure>'), pts


CSS = '''<style>
.seam-chart{margin:26px 0 8px}.seam-chart figcaption{font-size:13px;font-weight:550;color:#55544e;margin:0 0 8px}
.chart-scroll{overflow-x:auto}.chart-box{position:relative;min-width:600px}.chart-box svg{display:block;width:100%;height:auto;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans SC",sans-serif}
.chart-box .ax{font-size:11px;fill:#9b9a92;font-variant-numeric:tabular-nums}.chart-box .unit{text-anchor:start}.chart-box .lab{font-size:12px;fill:#55544e}.chart-box .note{font-size:12px;fill:#55544e}
.chart-box .hit,.chart-box .pt{cursor:crosshair}
.tip{position:absolute;top:0;left:0;pointer-events:none;background:#fff;border:1px solid #e3e2de;box-shadow:0 4px 14px #0000000f;border-radius:4px;padding:8px 10px;font-size:12px;line-height:1.6;color:#37352f;white-space:nowrap;z-index:2}
.tip b{font-weight:600}.tip i,.legend i{display:inline-block;width:10px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:12px;color:#55544e;margin:0 0 8px}.legend i{width:9px;height:9px;border-radius:50%}.legend i.ring{border:2px solid #55544e;background:#fff;width:9px;height:9px;box-sizing:border-box}
.chart-key{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:12px;color:#787774;margin:14px 0 0}.chart-key span{display:inline-flex;align-items:center;gap:6px}
.chart-key .band{width:14px;height:10px;background:#f6ece1}.chart-key .dash{width:14px;border-top:1px dashed #b5b4ae}
.seam-figure{margin:22px 0 0}.seam-figure img{display:block;width:100%;height:auto;border:1px solid #f0f0ed}
.frame-table{min-width:760px}.frame-table td,.frame-table th{padding:5px 8px;font-size:12px}.frame-table tbody th{min-width:0}.frame-table tr.chunk th{color:#2f6b86}
.verdict{display:inline-block;font-size:11px;padding:1px 7px;border-radius:999px;background:#f0f0ed;color:#55544e;white-space:nowrap}
.verdict.jump{background:#ecebfa;color:#3f33a3}.verdict.real{background:#fbeef3;color:#9b3a5f}.verdict.none{background:#fbf3df;color:#7a5600}
</style>'''

JS = '''<script>
(() => {
  const D = JSON.parse(document.getElementById('seam-data').textContent);
  const W = 960, ML = 50, PW = 960 - 50 - 120;
  const boxes = [...document.querySelectorAll('.chart-box')];
  const lines = boxes.map(b => b.querySelector('svg[data-chart]')).filter(s => D.charts[s.dataset.chart]);
  const place = (box, tip, px, py) => {
    const r = box.getBoundingClientRect(), tw = tip.offsetWidth, th = tip.offsetHeight;
    let x = px - r.left + 14, y = py - r.top + 14;
    if (x + tw > r.width) x = px - r.left - tw - 14;
    if (y + th > r.height) y = Math.max(0, py - r.top - th - 14);
    tip.style.transform = `translate(${x}px, ${y}px)`;
  };
  const hide = () => { lines.forEach(s => { s.querySelector('.xhair').setAttribute('visibility', 'hidden'); s.querySelectorAll('.dot').forEach(d => d.remove()); });
                       boxes.forEach(b => b.querySelector('.tip').hidden = true); };
  const show = (t, own, px, py) => {
    const x = ML + (t - 1) / 119 * PW;
    for (const s of lines) {
      const c = D.charts[s.dataset.chart], h = s.querySelector('.xhair');
      h.setAttribute('x1', x); h.setAttribute('x2', x); h.setAttribute('visibility', 'visible');
      s.querySelectorAll('.dot').forEach(d => d.remove());
      for (const se of c.series) {
        const v = se.values[t - 1], y = c.mt + (c.y1 - Math.min(Math.max(v, c.y0), c.y1)) / (c.y1 - c.y0) * c.ph;
        const d = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
        Object.entries({ class: 'dot', cx: x, cy: y, r: 4.5, fill: se.color, stroke: '#fff', 'stroke-width': 2 }).forEach(([k, val]) => d.setAttribute(k, val));
        s.insertBefore(d, h);
      }
    }
    boxes.forEach(b => b.querySelector('.tip').hidden = true);
    const c = D.charts[own.dataset.chart], tip = own.parentNode.querySelector('.tip');
    const chunk = D.chunk_starts.includes(t) ? ' · 新 chunk 第一帧' : '';
    tip.innerHTML = `<b>第 ${t - 1} → ${t} 帧</b>${chunk}` + c.series.map(se => `<div><i style="background:${se.color}"></i>${se.name}　${se.values[t - 1].toFixed(c.digits)}</div>`).join('');
    tip.hidden = false; place(own.parentNode, tip, px, py);
  };
  for (const s of lines) {
    const hit = s.querySelector('.hit');
    const move = e => { const p = s.createSVGPoint(); p.x = e.clientX; p.y = e.clientY;
      const v = p.matrixTransform(s.getScreenCTM().inverse());
      const t = Math.min(120, Math.max(1, Math.round((v.x - ML) / PW * 119) + 1)); show(t, s, e.clientX, e.clientY); };
    hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move); hit.addEventListener('pointerleave', hide);
  }
  const sc = document.querySelector('svg[data-chart="scatter"]');
  if (sc) {
    const tip = sc.parentNode.querySelector('.tip');
    sc.querySelectorAll('.pt').forEach(c => {
      const on = e => { const p = D.points[+c.dataset.i];
        tip.innerHTML = `<b>${p.t}</b><div>${p.v}</div><div>RAFT 比值 ${p.raft.toFixed(2)} · 超出 ${p.excess.toFixed(2)}</div><div>交界帧残差 ${p.res.toFixed(2)}，前后 ${p.nb.toFixed(2)}</div>`;
        tip.hidden = false; place(sc.parentNode, tip, e.clientX, e.clientY); };
      c.addEventListener('pointerenter', on); c.addEventListener('pointermove', on); c.addEventListener('pointerdown', on);
      c.addEventListener('pointerleave', () => tip.hidden = true);
    });
  }
})();
</script>'''


def build_seam_metric_page(base_page, data_dir):
    d = json.loads((Path(data_dir) / 'results.json').read_text())
    S, CH, UR = d['series'], d['scene']['chunk_starts'], d['user_ranges']
    seg, st, sv, top, ub = d['segments'], d['stutter'], d['speed_vs_real'], d['top_ratios'], d['at_user_boundaries']
    lt, rt = d['turns']
    cal = d['calibration']
    by = {(r['scene'], r['variant'], r['frame']): r for r in cal + d['pending']}
    r52, r89 = by[('0052/2078', 'R2 第 4000 步', 97)], by[('0089/2115', 'R2 第 4000 步', 85)]
    c52 = by[('0052/2078', 'clean 单行', 97)]
    g153, g062, g151 = by[('0153', '真实视频', 25)], by[('0062', '真实视频', 97)], by[('0151', '真实视频', 109)]
    p73a, p73b = by[('0089/2115', 'R2 第 2000 步', 73)], by[('0089/2115', '混训第 1500 步', 73)]
    jumps = [r for r in cal if r['answer'] == 'jump']

    # ------------------------------------------------------------------ header
    header = (
        '<header class="entry-header"><div class="page-icon" aria-hidden="true">▤</div>'
        '<div class="entry-date">2026 年 12 月 2 日</div><h1>接缝跳变怎么量</h1>'
        '<p class="entry-deck">之前判断接缝好坏，用的是交界处的帧差比。拿 12 个已知答案的交界去核对，它有三种失效。'
        '接着在场景 0052 上做了逐帧盲标：标出来的“跳”是两次转身转得最快的时候，不是 chunk 交界；'
        'RAFT 光流在这段里找到的最大一处交界重画，人眼反而看不出。和 0089 里确认过的真跳对照后发现，'
        '同样大小的重画，画面静止时很显眼，画面在转时就被盖住了。所以交界突变要看相对量，同时还要一个最小幅度门槛。</p>'
        '<div class="entry-tags"><span>接缝指标</span><span>RAFT 光流</span><span>0052 · 121 帧逐帧盲标</span>'
        '<span>12 个已知答案的交界</span><span>一位标注者</span></div></header>')

    # ------------------------------------------------------------------ 1. current metric
    def verdict(r):
        cls = r['answer']
        text = {'jump': '看出跳', 'none': '不跳', 'real': '没有 chunk', 'unjudged': '还没判'}[cls]
        return f'<span class="verdict {cls}">{text}</span>'

    cal_rows = ''.join(
        f'<tr><th scope="row">{html.escape(r["scene"])} · {html.escape(r["variant"])}<small>第 {r["boundary"]} 个交界（第 {r["frame"]} 帧）'
        f'{"，" + html.escape(r["note"]) if r["note"] else ""}</small></th>'
        f'<td>{verdict(r)}</td><td>{_f(r["fd"])}</td><td>{_f(r["bm"])}</td><td>{_f(r["raft"])}</td><td>{_f(r["excess"])}</td></tr>'
        for r in cal)
    metric = (
        '<section id="metric" class="log-section"><div class="section-head"><div><h2>现行指标怎么量，在哪里失效</h2></div>'
        '<p>每条片段 121 帧、20 fps；第一块 13 帧，之后每块 12 帧，新块的第一帧是第 13、25 … 109 帧，共 9 个交界。</p></div>'
        '<p class="section-intro">现行指标只看交界那一对相邻帧变了多少，再和块内的位置比。</p>'
        '<code class="formula">d[t] = 第 t 帧与第 t−1 帧逐像素差的平均（缩到 416×240）<br>'
        '交界比值 r = d[交界帧] ÷ 平均(d[交界帧−4], d[交界帧+4])<br>'
        '片段 chunk = Σ d[交界帧] ÷ Σ 平均(d[交界帧−4], d[交界帧+4])</code>'
        '<p>参照取前后各 4 帧，是因为 VAE 每 4 帧压成一个 latent，块内每 4 帧也有一次解码脉冲，这样能抵消。'
        '片段汇总先把 9 个交界加起来再相除，等价于以局部运动量为权重对 9 个比值求加权平均：'
        '运动越大的交界权重越大，而那恰恰是比值最不灵敏的位置。</p>'
        '<div class="objective-grid">'
        '<article><span class="number">失效 1 · 漏报</span><h4>运动把重画淹没了</h4>'
        f'<p>比值 =（运动 + 重画）÷ 运动。画面整体在动时，同样的重画打出来的分接近 1。0052 第 97 帧 R2 第 4000 步整幅重画，'
        f'帧差比只有 {r52["fd"]:.2f}，比同一位置的 clean（{c52["fd"]:.2f}，只是前景行人在迈腿）还低。</p></article>'
        '<article><span class="number">失效 2 · 误报</span><h4>把运动当成跳</h4>'
        f'<p>真实视频没有 chunk，不可能有接缝。但 0151 镜头快速移动，帧差比 {g151["fd"]:.2f}；'
        '36 条真实视频里有 5 条最严重的交界超过 2.0，最高 4.88。</p></article>'
        '<article><span class="number">失效 3 · 误报</span><h4>静止画面里小数相除</h4>'
        f'<p>0008、0062 几乎静止，相邻帧平均只差 0.2–1.4 个灰度级，肉眼完全看不出。0008 第 108 帧整体亮了 0.4 级，比值就到 1.63；'
        f'0062 是 {g062["fd"]:.2f}。查过，不是压缩关键帧。</p></article>'
        '<article><span class="number">另外</span><h4>对颜色空间敏感</h4>'
        '<p>同一个交界，灰度和 RGB 算出来不一样：0089 R2 第 4000 步第 7 个交界灰度 3.94、RGB 3.20；'
        '0153 第 2 个交界 3.58 对 2.61。下表全部用 RGB 重算。</p></article></div>'
        '<p>为了替换它，试了两种“先对齐、再比较”的做法。'
        '<b>块匹配</b>：在 416×240 上逐像素搜 ±12 像素位移，取 9×9 块的最小差，相当于把上一帧挪过来对齐后的残差。'
        '<b>RAFT 光流</b>（torchvision <code>raft_large</code>，832×480）：用光流把上一帧对齐到这一帧，'
        '再用前后向一致性去掉被遮挡的像素，剩下的平均差就是“对齐后仍解释不了的变化”。'
        '比值的参照位置都和现行指标一样，取前后各 4 帧。</p>'
        '<div class="table-wrap"><table class="results-table"><caption>12 个已知答案的交界。比值都是“交界帧 ÷ 前后各 4 帧的平均”；'
        '超出量 = 交界帧的 RAFT 残差减去前后平均，单位是 RGB 灰度级（0–255）</caption>'
        '<thead><tr><th scope="col">交界</th><th scope="col">判断</th><th scope="col">帧差比<small>现行</small></th>'
        '<th scope="col">块匹配比值</th><th scope="col">RAFT 比值</th><th scope="col">RAFT 超出量</th></tr></thead>'
        f'<tbody>{cal_rows}</tbody></table></div>'
        '<p class="caption-note">“看出跳”和“不跳”是人眼判断：0089 第 85 帧是之前看视频时确认的；0052 第 97 帧是这次单独问的（见下文）；'
        '两处 clean 是看视频时判的，clean 单行从没看到过跳。0052 R2 第 2000 步和第 4000 步是同一处重画，第 2000 步没有单独判。</p>'
        f'<p><b>对齐修好了运动带来的误报。</b>0151 从 {g151["fd"]:.2f} 降到 {g151["raft"]:.2f}；'
        f'0089 的三处真跳仍然最高（RAFT {min(r["raft"] for r in jumps):.2f}–{max(r["raft"] for r in jumps):.2f}），'
        f'clean 在同一位置只有 {by[("0089/2115", "clean 单行", 85)]["raft"]:.2f}。'
        f'<b>修不好的是静止画面。</b>真实视频 0153、0062 的 RAFT 比值是 {g153["raft"]:.2f}、{g062["raft"]:.2f}，'
        f'但交界帧只比前后多 {g153["excess"]:.2f}、{g062["excess"]:.2f} 个灰度级，肉眼看不出来。'
        '画面不动时，比值会把很小的变化放大。</p>'
        '<div class="timing-box"><span class="small-label">对已有结论的影响</span><h4>LPIPS / PSNR / SSIM 不受影响。</h4>'
        '<p>会话均值只差几个百分点的接缝结论都不能当真：混训比 R2 差 +0.03–0.04、R2 与 R3 分不开、checkpoint 之间排不出序。'
        '这种量级完全可能来自上面三种失效。</p>'
        '<p>“流水线读法在复杂场景会跳、clean 单行不跳”这一条本来就是看视频看出来的，不依赖这个比值；'
        '0089 这种中等运动下的大跳，三种算法都抓得到。</p></div></section>')

    # ------------------------------------------------------------------ 2. blind labelling
    labels = (
        '<section id="labels" class="log-section"><div class="section-head"><div><h2>0052 逐帧盲标</h2></div>'
        '<p>场景 0052 / seed 2078，R2 第 4000 步。片段里先左转、再直走、再右转。</p></div>'
        '<p class="section-intro">把 121 帧排成一张带帧号的大图，再做一段每帧都标了帧号的 3 fps 慢放，'
        '都不标 chunk 交界，请标注者指出哪里在跳。</p>'
        '<div class="viewer-head"><p>R2 第 4000 步 · 3 fps 慢放，每帧标了帧号（第 96→97 帧在 32 秒附近）</p>'
        '<a href="assets/seam-metric-20261202/scene0052-r2-4000-121frames.jpg" target="_blank" rel="noopener">121 帧大图 ↗</a></div>'
        '<div class="video-shell"><video controls playsinline preload="metadata" '
        'poster="assets/seam-metric-20261202/scene0052-r2-4000-slow-3fps.jpg" '
        'aria-label="场景 0052 R2 第 4000 步，每帧标帧号的 3 fps 慢放">'
        '<source src="assets/seam-metric-20261202/scene0052-r2-4000-slow-3fps.mp4" type="video/mp4">请下载 MP4 观看。</video></div>'
        f'<p class="caption-note">40 秒，每帧停留 1/3 秒。原片是 20 fps，正常速度下 121 帧只有 6 秒。</p>'
        f'<p><b>标出来的是第 {UR[0][0]}–{UR[0][1]} 帧和第 {UR[1][0]}–{UR[1][1]} 帧两段。</b>'
        f'之后又单独问了第 96→97 帧：RAFT 在这条片段里比值最高的交界（{r52["raft"]:.2f}）。标注者判<b>不算跳</b>。'
        '下面先看这两段到底是什么，再看第 97 帧为什么看不出来。</p></section>')

    # ------------------------------------------------------------------ 3. curves
    charts, specs = [], {}
    order = ('gt', 'clean', 'r2_4000')
    yaw = S['dyaw']
    html_c, specs['yaw'] = line_chart(
        'yaw', '① 录下来的动作：每帧转了多少度（正 = 左转，负 = 右转）', '度 / 帧',
        [('yaw', INK2, '录下的转角', yaw)], -3.2, 3.2, [-3, -2, -1, 0, 1, 2, 3], CH, UR, height=190, ref=0,
        notes=[(27, 1.15, f'左转约 {lt["degrees"]:.0f}°', -26, 0), (79, -1.4, f'右转约 {rt["degrees"]:.0f}°', -26, 0)])
    charts.append(html_c)
    html_c, specs['flow'] = line_chart(
        'flow', '② 画面运动量：RAFT 光流的平均位移', '像素 / 帧',
        [(k, LINE[k][0], LINE[k][1], S['flow'][k]) for k in order], 0, 30, [0, 10, 20, 30], CH, UR, height=210)
    charts.append(html_c)
    html_c, specs['res'] = line_chart(
        'res', '③ 用光流对齐后仍解释不了的变化：越高，画面越像在“重画”而不是在动', '灰度级',
        [(k, LINE[k][0], LINE[k][1], S['raft_res'][k]) for k in order], 0, 16, [0, 4, 8, 12, 16], CH, UR, height=210)
    charts.append(html_c)
    ratio = S['ratio_r2']
    html_c, specs['ratio'] = line_chart(
        'ratio', '④ R2 第 4000 步：③ ÷ 前后各 4 帧。只在单帧突变处冒尖，圆点是 chunk 第一帧', '比值',
        [('r2_4000', LINE['r2_4000'][0], 'R2 第 4000 步', ratio)], 0.4, 2.2, [0.5, 1, 1.5, 2], CH, UR, height=200, ref=1,
        points=[(e, ratio[e - 1]) for e in CH], tick_fmt='{:.1f}',
        notes=[(97, ratio[96], f'第 97 帧 {ratio[96]:.2f}', 8, -6), (61, ratio[60], f'第 61 帧 {ratio[60]:.2f}', 8, -6),
               (49, ratio[48], f'第 49 帧 {ratio[48]:.2f}', 8, 16), (85, ratio[84], f'第 85 帧 {ratio[84]:.2f}', 8, 16)])
    charts.append(html_c)
    for k, digits in (('yaw', 2), ('flow', 1), ('res', 2), ('ratio', 2)):
        specs[k]['digits'] = digits
    key = ('<div class="legend">' + ''.join(f'<span><i style="background:{LINE[k][0]};height:3px;width:14px;border-radius:2px"></i>{LINE[k][1]}</span>' for k in order)
           + '<span><i style="background:#55544e;height:3px;width:14px;border-radius:2px"></i>录下的转角（①）</span></div>'
           '<div class="chart-key"><span><i class="band"></i>标注者标的两段</span><span><i class="dash"></i>新 chunk 的第一帧</span>'
           '<span>横轴第 t 帧的值描述第 t−1 → t 帧这一对；鼠标移到图上看每帧数值</span></div>')

    def seg_row(name, k):
        return (f'<tr><th scope="row"><span class="swatch" style="background:{LINE[k][0]}"></span>{name}</th>'
                + ''.join(f'<td>{seg[s][k]["flow"]:.1f}</td><td>{seg[s][k]["residual"]:.2f}</td><td>{seg[s][k]["occluded"]:.2f}</td>'
                          for s in ('40-50', '75-85')) + '</tr>')
    seg_table = ('<div class="table-wrap"><table class="results-table"><caption>标出的两段里的平均值。遮挡比例 = 前后向光流对不上、被排除在残差之外的像素占比</caption>'
                 '<thead><tr><th scope="col" rowspan="2">视频</th><th scope="col" colspan="3">第 40–50 帧</th><th scope="col" colspan="3">第 75–85 帧</th></tr>'
                 '<tr><th scope="col">运动（像素/帧）</th><th scope="col">对齐残差</th><th scope="col">遮挡比例</th>'
                 '<th scope="col">运动（像素/帧）</th><th scope="col">对齐残差</th><th scope="col">遮挡比例</th></tr></thead><tbody>'
                 + ''.join(seg_row(LINE[k][1], k) for k in order) + '</tbody></table></div>')

    def st_row(name, k):
        return (f'<tr><th scope="row"><span class="swatch" style="background:{LINE[k][0]}"></span>{name}</th>'
                + ''.join(f'<td>{st[s][k]["flow"]:.1f}</td><td>{st[s][k]["jitter"] * 100:.0f}%</td>'
                          f'<td>{" / ".join(f"{v:.1f}" for v in st[s][k]["by_phase"])}</td>' for s in ('30-50', '72-86')) + '</tr>')
    st_table = ('<div class="table-wrap"><table class="results-table"><caption>转身时的运动是否平顺。逐帧起伏 = 相邻两帧运动量之差的平均 ÷ 运动量平均；'
                '按帧号除以 4 的余数（0 / 1 / 2 / 3）分组的平均运动量，真实视频四组差不多，生成视频总有一组明显更大</caption>'
                '<thead><tr><th scope="col" rowspan="2">视频</th><th scope="col" colspan="3">左转 · 第 30–50 帧</th><th scope="col" colspan="3">右转 · 第 72–86 帧</th></tr>'
                '<tr><th scope="col">运动</th><th scope="col">逐帧起伏</th><th scope="col">按 4 帧相位</th>'
                '<th scope="col">运动</th><th scope="col">逐帧起伏</th><th scope="col">按 4 帧相位</th></tr></thead><tbody>'
                + ''.join(st_row(LINE[k][1], k) for k in order) + '</tbody></table></div>')

    def tops(k):
        return '、'.join(f'第 {x["frame"]} 帧 {x["ratio"]:.2f}{"（交界）" if x["chunk_start"] else ""}' for x in top[k][:3])
    curves = (
        '<section id="curves" class="log-section"><div class="section-head"><div><h2>0052 的逐帧曲线</h2></div>'
        '<p>四张图共用横轴。动作取自这段录像的位姿记录；②–④ 对真实视频、clean 单行和 R2 第 4000 步的全部 120 对相邻帧计算。</p></div>'
        + key + ''.join(charts) +
        '<h3 class="result-title">标出的两段是转身最快的时候，不是 chunk 交界</h3>'
        f'<p>录下来的动作里有两次转身。第 {lt["start"]}–{lt["end"]} 帧左转约 {lt["degrees"]:.0f}°，第 37–47 帧转得最快，'
        f'每帧约 {lt["peak_rate"]:.1f}°，到第 49–53 帧收住；第 {rt["start"]}–{rt["end"]} 帧右转约 {rt["degrees"]:.0f}°，'
        f'第 78–82 帧最快，到第 85–89 帧收住。标出的两段正好落在转得最快、刚要收住的地方。</p>'
        f'<p>两段里各有一个 chunk 第一帧（49、85），但这说明不了什么：chunk 每 12 帧一个，任意 11 帧宽的范围几乎都会碰上一个。'
        f'逐帧看，这两帧没有单帧突变：RAFT 比值 {ub["49"]["raft"]:.2f} / {ub["85"]["raft"]:.2f}，'
        f'帧差比 {ub["49"]["fd"]:.2f} / {ub["85"]["fd"]:.2f}，和前后的帧差不多。</p>'
        '<h3 class="result-title">转身时看上去在跳，原因有两层</h3>'
        f'<p><b>一、生成视频转身时转得慢，而且一顿一顿的，clean 也一样。</b>左转时真实视频每帧平移约 {st["30-50"]["gt"]["flow"]:.0f} 像素，'
        f'很匀，逐帧起伏只有 {st["30-50"]["gt"]["jitter"] * 100:.0f}%；clean 和 R2 只有真实速度的 '
        f'{min(sv.values()) * 100:.0f}–{max(sv.values()) * 100:.0f}%，逐帧起伏 {st["30-50"]["r2_4000"]["jitter"] * 100:.0f}–'
        f'{st["30-50"]["clean"]["jitter"] * 100:.0f}%。起伏有 4 帧的节奏：每 4 帧里总有一帧移得特别多，'
        '和 VAE 每 4 帧压成一个 latent 对得上。clean 单行也这样，所以和 KV 读法无关，是底模或 VAE 的问题。'
        '直走的段落里生成视频同样在抖，只是运动小，不显眼。</p>'
        + st_table +
        f'<p><b>二、R2 在转身时重画得最多。</b>对齐后仍解释不了的变化，第 40–50 帧 R2 {seg["40-50"]["r2_4000"]["residual"]:.1f}、'
        f'clean {seg["40-50"]["clean"]["residual"]:.1f}、真实视频 {seg["40-50"]["gt"]["residual"]:.1f}；'
        f'第 75–85 帧 {seg["75-85"]["r2_4000"]["residual"]:.1f}、{seg["75-85"]["clean"]["residual"]:.1f}、{seg["75-85"]["gt"]["residual"]:.1f}。'
        '生成视频转身时被遮挡排除的像素也多得多（0.3–0.4 对 0.05–0.11），光流在这些帧上有大片对不上。</p>'
        + seg_table +
        f'<p>RAFT 比值最高的几帧：R2 是 {tops("r2_4000")}；clean 是 {tops("clean")}；真实视频是 {tops("gt")}。'
        'R2 最尖的两处都落在交界上，这是 RAFT 比帧差强的地方；但真实视频和 clean 自己也能到 1.4–1.6，单看比值分得不算干净。</p>'
        '<details class="detail"><summary>逐帧数据表</summary><div class="detail-body"><div class="table-wrap">'
        '<table class="results-table frame-table"><thead><tr><th scope="col">帧</th><th scope="col">转角（度）</th>'
        + ''.join(f'<th scope="col">运动 · {LINE[k][1]}</th>' for k in order)
        + ''.join(f'<th scope="col">残差 · {LINE[k][1]}</th>' for k in order)
        + '<th scope="col">R2 比值</th></tr></thead><tbody>'
        + ''.join(f'<tr{" class=chunk" if t in CH else ""}><th scope="row">{t - 1}→{t}</th><td>{yaw[t - 1]:+.2f}</td>'
                  + ''.join(f'<td>{S["flow"][k][t - 1]:.1f}</td>' for k in order)
                  + ''.join(f'<td>{S["raft_res"][k][t - 1]:.2f}</td>' for k in order)
                  + f'<td>{ratio[t - 1]:.2f}</td></tr>' for t in range(1, 121))
        + '</tbody></table></div><p class="caption-note">蓝色帧号是新 chunk 的第一帧。</p></div></details></section>')

    # ------------------------------------------------------------------ 4. threshold
    sc_html, pts = scatter(cal + d['pending'])
    threshold = (
        '<section id="threshold" class="log-section"><div class="section-head"><div><h2>看得见的门槛</h2></div>'
        '<p>第 96→97 帧判不跳；拿它和 0089 第 85 帧的真跳放在一起比。</p></div>'
        f'<p class="section-intro">0052 第 97 帧确实有一次整幅重画：对齐之后，clean 只剩零星几处残差，R2 的店面上半部整片都在变。'
        '但在 3 fps 慢放里单独看这一帧，标注者判不算跳。</p>'
        '<div class="seam-figure"><img loading="lazy" src="assets/seam-metric-20261202/scene0052-f96-97-framediff-vs-residual.jpg" '
        'alt="0052 第 96 到 97 帧，clean 与 R2 第 4000 步的帧差图和对齐残差图对比"></div>'
        '<p class="caption-note">上排 clean 单行，下排 R2 第 4000 步；从左到右是第 96 帧、第 97 帧、帧差、光流对齐后的残差。'
        f'两者帧差几乎一样（12.2 对 12.1），对齐残差 clean 4.1、R2 5.7。</p>'
        '<h3 class="result-title">同样大小的重画，看不看得见，取决于周围画面在不在动</h3>'
        f'<p>0052 第 97 帧和 0089 R2 第 4000 步第 85 帧，交界帧的残差几乎一样：{r52["res"]:.1f} 对 {r89["res"]:.1f}。'
        f'差别在前后的帧：0052 正在转身，前后帧本身就各有约 {r52["neighbours"]:.1f} 的变化，重画混在里面；'
        f'0089 几乎静止（光流不到 1 像素），前后只有约 {r89["neighbours"]:.1f}，同样的重画就跳了出来。'
        f'所以比值是 {r52["raft"]:.2f} 对 {r89["raft"]:.2f}，一个看不出、一个明显在跳。'
        '这说明交界突变该用相对量，“交界帧 ÷ 前后帧”的形式是对的。</p>'
        f'<p>但只看比值不够。真实视频 0153、0062 的比值 {g153["raft"]:.2f}、{g062["raft"]:.2f}，'
        f'已经高过判不跳的 0052（{r52["raft"]:.2f}），可它们只多出 {g153["excess"]:.1f}、{g062["excess"]:.1f} 个灰度级。'
        '画面不动时，比值会把肉眼看不见的小变化放大。所以还要一个最小幅度：交界帧至少要比前后多出几个灰度级。</p>'
        + sc_html +
        f'<p><b>暂定的规则是：比值大于约 2.5，并且超出量大于约 2 个灰度级。</b>到目前为止，所有判过的点都和它一致：'
        f'看得出的三处都在右上角（比值 {min(r["raft"] for r in jumps):.2f}–{max(r["raft"] for r in jumps):.2f}，'
        f'超出 {min(r["excess"] for r in jumps):.1f}–{max(r["excess"] for r in jumps):.1f}）；'
        f'0052 第 97 帧超出量够大但比值不够；静止的真实视频比值够高但超出量太小。</p>'
        '<p>这个门槛还很不牢靠。看得出的样本只有 3 个，而且都来自 0089 的同一个交界。'
        f'正好卡在线上的是 0089 第 73 帧：R2 第 2000 步比值 {p73a["raft"]:.2f}、超出 {p73a["excess"]:.1f}，'
        f'混训第 1500 步 {p73b["raft"]:.2f}、超出 {p73b["excess"]:.1f}，还没人判过。'
        '另外这次是在 3 fps 慢放里判的，正常速度下人眼可能对突变更敏感。</p></section>')

    # ------------------------------------------------------------------ 5. findings
    findings = (
        '<section id="findings" class="log-section"><div class="section-head"><div><h2>Findings</h2></div></div>'
        '<ol class="finding-list">'
        '<li><h3>现行帧差比不能用来比较接近的读法或 checkpoint。</h3>'
        f'<p>它在运动时漏掉重画（0052 第 97 帧 R2 {r52["fd"]:.2f}，低于 clean 的 {c52["fd"]:.2f}），'
        f'把镜头快动当成跳（真实视频 0151 {g151["fd"]:.2f}），在静止画面里放大亮度抖动。'
        '会话均值上几个百分点的差别，都可能来自这些失效。画质三项不受影响。</p></li>'
        '<li><h3>0052 里看到的“跳”是转身时的顿挫和重画，不是 chunk 交界。</h3>'
        f'<p>标出的第 40–50、75–85 帧是两次转身最快的时候；交界帧 49、85 没有单帧突变（RAFT 比值 {ub["49"]["raft"]:.2f} / {ub["85"]["raft"]:.2f}）。'
        '只看交界那一对帧的指标，原理上看不到这种分散在十来帧上的问题。</p></li>'
        '<li><h3>转身顿挫是底模或 VAE 的问题，改 KV 读法解决不了。</h3>'
        f'<p>生成视频转身只有真实速度的 {min(sv.values()) * 100:.0f}–{max(sv.values()) * 100:.0f}%，'
        f'而且按 4 帧的节奏一顿一顿（逐帧起伏 {st["30-50"]["r2_4000"]["jitter"] * 100:.0f}–{st["30-50"]["clean"]["jitter"] * 100:.0f}%，'
        f'真实视频 {st["30-50"]["gt"]["jitter"] * 100:.0f}%）。clean 单行也这样。R2 在此之上多了一些重画。</p></li>'
        '<li><h3>交界重画看不看得见，取决于周围画面在不在动。</h3>'
        f'<p>残差同为约 10 的重画，0052（转身中）看不出，0089（静止）明显在跳。比值 {r52["raft"]:.2f} 对 {r89["raft"]:.2f}。'
        '交界突变要用相对量，再加一个最小幅度门槛，免得静止画面里的微小变化被放大成误报。</p></li>'
        '<li><h3>接缝指标要拆成两部分。</h3>'
        '<p>一是交界突变：RAFT 比值加超出量门槛，阈值由人工标注来定。'
        '二是运动平顺度：快速运动时运动量的逐帧起伏和对齐残差，和真实视频比。后一项 clean 也差，用来衡量底模，不用来比读法。</p></li>'
        '</ol><div class="next-note"><span class="small-label">还没有答案的</span>'
        '<p><b>一、</b>门槛只靠 3 个看得出的样本，都来自同一个交界。正在用视频对照页盲标更多交界，0089 第 73 帧这种卡在线上的点最有用。'
        '<b>二、</b>只有两个场景、一位标注者，而且是在 3 fps 慢放里判的。'
        '<b>三、</b>RAFT 只跑了上表这些交界和 0052 的三条全片，还没有跑全部 72 条片段，所以还不能用它重新比较 R2、R3 和混训。'
        '<b>四、</b>运动平顺度还没有定义成指标，也没有校准。</p></div></section>')

    footer = ('<footer class="entry-footer">'
              '<a href="https://github.com/CeciliaTheBirb/research-log/tree/main/data/2026-12-02/seam-metric" '
              'target="_blank" rel="noopener">逐帧数据与 RAFT 分数 ↗</a>'
              '<span>2026.12.02 · Cecilia</span></footer>')

    data = dict(chunk_starts=CH, charts=specs, points=pts)
    payload = ('<script type="application/json" id="seam-data">'
               + json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/') + '</script>')
    body = header + metric + labels + curves + threshold + findings + footer
    i = base_page.index('<main class="log-content"')
    j = base_page.index('</main>', i) + len('</main>')
    page = base_page[:i] + '<main class="log-content" id="log-2026-12-02">' + body + '</main>' + base_page[j:]
    page = page.replace('</head>', CSS + '</head>', 1)
    page = page.replace('</body>', payload + JS + '</body>', 1)
    page = page.replace('href="#log-2026-10-25"', 'href="#log-2026-12-02"')
    page = page.replace('<span>10.25</span>', '<span>12.02</span>')
    page = page.replace('<title>cecilia-research-log · 2026.10.25</title>',
                        '<title>cecilia-research-log · 2026.12.02 · 接缝跳变怎么量</title>')
    page = page.replace(
        '<meta name="description" content="Cecilia 的研究日志：模型设计与训练细节、定性与定量结果、Findings。'
        'Stage 3 蒸馏，L40S / A5000 优化后推理结果。">',
        '<meta name="description" content="Cecilia 的研究日志：现行接缝帧差比的三种失效；场景 0052 逐帧盲标显示，'
        '看到的跳是转身时的顿挫与重画而不是 chunk 交界；交界重画看不看得见取决于周围画面在不在动。">')
    from report_dates import with_date_navigation
    return with_date_navigation(page, '2026-12-02')
