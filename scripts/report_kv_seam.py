"""The 2026-11-29 entry: retraining the student under the read rule it is actually deployed with."""
import html
import json
from pathlib import Path


def _ci(v, lo, hi, spec='.3f'):
    return f'{v:{spec}} <small>[{lo:{spec}}, {hi:{spec}}]</small>'


def build_kv_seam_page(base_page, data_dir):
    d = json.loads((Path(data_dir) / 'results.json').read_text())
    diagrams = (Path(data_dir).parents[2] / 'scripts/kv-seam-diagrams.html').read_text()
    t, ev, seam, q, sh = d['training'], d['evaluation'], d['seam'], d['quality'], d['sharpness']

    header = (
        '<header class="entry-header"><div class="page-icon" aria-hidden="true">▤</div>'
        '<div class="entry-date">2026 年 11 月 29 日</div><h1>按部署读法重训</h1>'
        '<p class="entry-deck">模型分块生成视频，块与块的交界会有一道接缝。原因之一是训练和部署读历史 KV 的方式不一样：'
        '部署时四张卡流水、相邻块错开一步，训练时却不是。把训练改成和部署完全相同的读法重训之后，接缝降到与必须串行的 clean 学生持平。</p>'
        '<div class="entry-tags"><span>Cosmos3-Edge</span><span>4 × RTX A6000</span><span>2000 步</span>'
        '<span>36 条留出 session × 2 seed</span></div></header>')

    # ---- 1. design + training ----
    recipe = (
        '<div class="common-settings"><dl>'
        f'<div><dt>初始化</dt><dd>student 从 <code>{html.escape(t["warm_start"])}</code> 开始，'
        f'sha256 <code>{t["warm_start_sha256"][:16]}…</code>；与现部署、以及此前几个对照臂是同一个文件。</dd></div>'
        f'<div><dt>目标</dt><dd>DMD stage2：student、fake(critic)、冻结 real 三组 LoRA，forward 权重 1.0、DMD 权重 2.0，'
        'student 与 fake 交替更新。跨块的历史 KV 全程 detach，所以块 n+1 的 loss 不会回传到块 n。</dd></div>'
        f'<div><dt>读法</dt><dd>history_window {t["history_window"]}，相邻块错开一步并允许同拍逐层交换，'
        '新旧块都尽可能读干净重编码的版本。除这一条外，与现部署那轮逐项相同。</dd></div>'
        f'<div><dt>算力</dt><dd>{html.escape(t["hardware"])}，'
        f'world={t["parallel"]["world"]} / dp={t["parallel"]["dp"]} / <b>sp={t["parallel"]["sp"]}</b>（序列并行）。'
        f'lr {t["lr"]:g}，seed {t["seed"]}，{t["steps"]} 步、每 {t["ckpt_every"]} 步存一次，'
        f'{t["seconds_per_step"]} s/步，共 {t["elapsed"]}，作业 {t["job"]} 正常结束。</dd></div>'
        f'<div><dt>一次 rollout 的代价</dt><dd>去噪 {t["forwards_per_rollout"]["denoise"]} 次 + '
        f'干净重编码 {t["forwards_per_rollout"]["clean_commit"]} 次 = <b>{t["forwards_per_rollout"]["total"]} 次</b>模型前向；'
        '不做干净重编码则是 41 次。</dd></div>'
        '</dl></div>')

    caveat = (
        '<div class="timing-box"><span class="small-label">一个必须说清楚的前提</span>'
        '<h4>这条四卡流水线没有真正搭过。</h4>'
        '<p>上面的拍数、设备数都是<b>纸面设计</b>。训练和评测都在单进程里按顺序生成十一个块，'
        '读法只是一条<b>限制</b>：每一步只准读「如果真在那条流水线上跑、此刻已经算出来的」那个版本的 KV，'
        '其余版本虽然在内存里也不给读。所以本页所有结论成立的前提是'
        '「单进程模拟复现了流水线每一刻的信息可得性」——这个等价性本身还没有单独验证过。</p>'
        '<p>训练的四张卡做的是<b>序列并行</b>（把一个样本的序列切成四份），和部署流水线的「每张卡一个去噪步」是两件事，'
        '不要混。</p></div>')

    design = ('<section id="model-design" class="log-section">'
              '<div class="section-head"><div><h2>模型设计与训练细节</h2></div></div>'
              '<p class="section-intro">一条 121 帧的视频由 1 个锚点帧加 10 个块拼成，每个块经过 4 步去噪。'
              '块 n 生成时要读前面若干块的 KV——<b>读到哪个版本</b>，取决于部署时的流水线此刻算到了哪里。'
              '这一页做的事，就是把训练时的读法改成和部署完全一致。</p>'
              + diagrams
              + '<h3 class="result-title">训练配方</h3>' + recipe + caveat + '</section>')

    # ---- 2. results ----
    name = {v['id']: v['name'] for v in seam['variants']}
    qa = {r['id']: r for r in q['absolute']}
    rows = []
    for v in seam['variants']:
        i = v['id']
        r = qa.get(i)
        best = ' class="best"' if i == 'wave1000' else ''
        cells = (f'<td{best}>{_ci(v["chunk"], *v["ci"])}</td>'
                 + (f'<td>{r["lpips"]:.4f}</td><td>{r["psnr"]:.2f}</td><td>{r["ssim"]:.4f}</td>'
                    if r else '<td>—</td><td>—</td><td>—</td>'))
        rows.append(f'<tr><th scope="row">{html.escape(v["name"])}</th>{cells}</tr>')
    main_table = ('<div class="table-wrap"><table class="results-table">'
                  '<caption>36 条留出 session × 2 seed；接缝括号内为配对自助 95% 区间</caption><thead><tr>'
                  '<th scope="col">变体</th><th scope="col">接缝跳变 ↓</th><th scope="col">LPIPS ↓</th>'
                  '<th scope="col">PSNR ↑ dB</th><th scope="col">SSIM ↑</th></tr></thead><tbody>'
                  + ''.join(rows) + '</tbody></table></div>')

    contrast = []
    for i in ('wave1000', 'wave1500', 'wave2000'):
        s = seam['vs_deployed'][i]
        qq = q['vs_deployed'][i]
        contrast.append(
            f'<tr><th scope="row">{html.escape(name[i])}</th>'
            f'<td>{_ci(s["chunk"], *s["ci"])}</td>'
            f'<td>{_ci(qq["lpips"][0], qq["lpips"][1], qq["lpips"][2], ".4f")}</td>'
            f'<td>{_ci(qq["psnr"][0], qq["psnr"][1], qq["psnr"][2], ".3f")}</td>'
            f'<td>{_ci(qq["ssim"][0], qq["ssim"][1], qq["ssim"][2], ".4f")}</td></tr>')
    contrast_table = ('<div class="table-wrap"><table class="results-table">'
                      '<caption>相对现部署的配对差值；负号表示更好（LPIPS 负、PSNR 正为好）</caption><thead><tr>'
                      '<th scope="col">变体 − 现部署</th><th scope="col">接缝跳变</th><th scope="col">LPIPS</th>'
                      '<th scope="col">PSNR dB</th><th scope="col">SSIM</th></tr></thead><tbody>'
                      + ''.join(contrast) + '</tbody></table></div>')

    blocks = ''.join(f'<tr><td>{n+1}</td><td>{p:+.1f}%</td></tr>' for n, p in enumerate(sh['per_block_pct']))
    sharp = ('<h3 class="result-title" id="sharpness">2000 步是真的更糊，还是只是偏离了真实未来？</h3>'
             '<p>LPIPS / PSNR / SSIM 都是拿生成视频和<b>真实未来</b>逐帧比。但这是自由生成的世界模型，它并不在重建那段真实视频，'
             '所以这三个数里混着两样东西：画面本身的退化，和轨迹偏离真实未来的速度。人眼看单条视频看不见后者。</p>'
             '<p>用<b>无参照</b>的高频能量把两者分开（判定规则在开算之前写定）：'
             f'Sobel 梯度能量 1000 步 {sh["sobel"]["wave1000"]:.3f}、2000 步 {sh["sobel"]["wave2000"]:.3f}，'
             f'差 {_ci(*sh["sobel"]["diff"], ".3f")}；Laplacian 方差差 {_ci(*sh["laplacian"]["diff"], ".1f")}。'
             f'两个区间都不含 0，{sh["clips_where_2000_softer"]}的片段上 2000 步更糊。'
             '真实视频的 Sobel 是 6.270，两个模型都明显低于它。</p>'
             '<p>而且退化<b>随 rollout 单调加重</b>，十个块的区间全部不含 0：</p>'
             '<div class="table-wrap"><table class="results-table" style="min-width:0;max-width:430px">'
             '<caption>2000 步相对 1000 步的 Sobel 能量变化，按块</caption>'
             '<thead><tr><th scope="col">第几块</th><th scope="col">变化</th></tr></thead><tbody>'
             + blocks + '</tbody></table></div>'
             '<p class="caption-note">幅度要说清楚：边缘能量只掉约 4.8%，肉眼并不容易看出来。方向上指标是对的，量级上它很小。</p>')

    results = ('<section id="results" class="log-section">'
               '<div class="section-head"><div><h2>定性与定量结果</h2></div></div>'
               '<h3 class="result-title">Qualitative / 同步对比视频</h3>'
               '<div class="viewer-head"><p>左：真实视频　中：现部署　右：波前读法 2000 步</p>'
               '<a href="assets/kv-seam-20261129/seam-comparison.mp4" download>下载 MP4 ↓</a></div>'
               '<div class="video-shell"><video controls playsinline preload="metadata" '
               'poster="assets/kv-seam-20261129/seam-comparison.jpg" aria-label="真实视频、现部署与重训后的同步对比">'
               '<source src="assets/kv-seam-20261129/seam-comparison.mp4" type="video/mp4">请下载 MP4 观看。</video></div>'
               '<p class="caption-note">三个场景合辑，18.15 秒；121 帧/片段，统一 20 FPS 播放。'
               '三条片段按「2000 步相对现部署的接缝改善」取中位附近挑选，不是挑出来的最好案例。'
               '视频为压缩观看副本，指标使用未压缩 RGB。</p>'
               f'<h3 class="result-title" id="quality-results">Quantitative / {ev["sessions"]["all"]} 条留出 session</h3>'
               + main_table
               + '<p class="caption-note">clean 学生每块去噪完都重写一次干净 KV，必须串行，是接缝的下界参照。'
               '真实视频的接缝不是 1.000 而是 0.987，因为这个比值本身有噪声。</p>'
               + contrast_table
               + '<p class="caption-note">三个 checkpoint 的接缝彼此分不开（1500−1000 为 +0.015 [−0.002, +0.033]，'
               '2000−1500 为 +0.004 [−0.017, +0.022]，都跨 0）；真正把它们分开的是画质。</p>'
               + sharp + '</section>')

    # ---- 3. findings ----
    findings = (
        '<section id="findings" class="log-section findings-section">'
        '<div class="section-head"><div><h2>Findings</h2></div></div><ol class="finding-list">'
        '<li><h3>把训练读法改成和部署一致，接缝确实降下来了。</h3>'
        f'<p>2000 步相对现部署为 {seam["vs_deployed"]["wave2000"]["chunk"]:+.3f} '
        f'[{seam["vs_deployed"]["wave2000"]["ci"][0]:+.3f}, {seam["vs_deployed"]["wave2000"]["ci"][1]:+.3f}]，区间不含 0；'
        '绝对值 1.014，与必须串行的 clean 学生（1.017）持平，差值 −0.003 [−0.029, +0.030] 跨 0。'
        '这是本项目第一次在接缝上追平 clean 学生。</p></li>'
        '<li><h3>这是「重训」的功劳，不是「换读法」本身。</h3>'
        '<p>把现部署的权重<b>不重训</b>、只换成同一套读法推理，接缝是 1.060；重训之后是 1.014。'
        '两者差 −0.045 [−0.085, −0.009]，区间不含 0。所以收益来自训练与部署对齐，而不是读法本身更优。</p></li>'
        '<li><h3>代价是画质，而且训得越久越差。</h3>'
        '<p>2000 步相对现部署 LPIPS +0.0288、PSNR −0.825、SSIM −0.0235，三个区间都不含 0。'
        '1000 → 1500 → 2000 这条线上，接缝早在 1000 步就不再改善，画质却单调下滑。'
        '无参照锐度证实这是真实的画面退化，不只是轨迹偏离，而且后段的块掉得更多。</p></li>'
        '<li><h3>1000 步是更好的取舍点。</h3>'
        '<p>接缝 0.995（比 2000 步还低一点），LPIPS <b>完全补平</b>：−0.0001 [−0.0066, +0.0061] 含 0，'
        '逐块看十个块也都压在现部署线上。PSNR −0.224、SSIM −0.0109 仍略差，上界分别是 −0.030 和 −0.0001，'
        '按事先写定的规则严格判仍然不过，但这是目前最接近的一次。训练时间还减半。</p></li>'
        '<li><h3>训练 loss 完全看不出这件事。</h3>'
        f'<p>val/loss 在第 1000、1500、2000 步分别是 {t["val_loss"]["1000"]}、{t["val_loss"]["1500"]}、{t["val_loss"]["2000"]}，'
        '四位小数内是平的，而同期 LPIPS 变化了 +0.029、PSNR 变化了 −0.82。'
        '靠训练 loss 选 checkpoint 会直接选错，只有留出集评测能看见。</p></li>'
        '<li><h3>只有接缝的评测不能用来排 checkpoint。</h3>'
        '<p>同一批 checkpoint 在另一台机器上只测接缝时，1000 与 2000 的名次是反的——两边都不显著，'
        '点估计在噪声里翻了方向。能把它们分开的是画质，而那次评测没有画质指标。'
        '今后任何用于选 checkpoint 的评测都必须带 LPIPS / PSNR / SSIM。</p></li>'
        '</ol><div class="next-note"><span class="small-label">NEXT QUESTIONS</span>'
        '<p>去掉干净重编码那一步能不能也训得回来——那样部署就只要四张卡，每条片段 41 次前向而不是 50 次；'
        '按现有的拆解，干净流是目前最强的单一杠杆，值 0.05–0.08 的接缝，所以这件事并不乐观，但没训过就不算答案。'
        '以及：验证「单进程模拟 = 真流水线」这个所有结论都依赖的前提。</p></div></section>')

    footer = ('<footer class="entry-footer">'
              '<a href="https://github.com/CeciliaTheBirb/research-log/tree/main/data/2026-11-29/kv-read-rule" '
              'target="_blank" rel="noopener">数据与复现记录 ↗</a>'
              f'<span>2026.11.29 · Cecilia</span></footer>')

    body = header + design + results + findings + footer
    i = base_page.index('<main class="log-content"')
    j = base_page.index('</main>', i) + len('</main>')
    page = base_page[:i] + '<main class="log-content" id="log-2026-11-29">' + body + '</main>' + base_page[j:]
    page = page.replace('href="#log-2026-10-25"', 'href="#log-2026-11-29"')
    page = page.replace('<span>10.25</span>', '<span>11.29</span>')
    page = page.replace('<span>2026</span>', '<span>2026</span>', 1)
    page = page.replace('<title>cecilia-research-log · 2026.10.25</title>',
                        '<title>cecilia-research-log · 2026.11.29 · 按部署读法重训</title>')
    page = page.replace(
        '<meta name="description" content="Cecilia 的研究日志：模型设计与训练细节、定性与定量结果、Findings。Stage 3 蒸馏，L40S / A5000 优化后推理结果。">',
        '<meta name="description" content="Cecilia 的研究日志：把训练时读历史 KV 的方式改成与部署一致，重训 2000 步后分块接缝降到与串行 clean 学生持平；代价是画质，1000 步是更好的取舍点。">')
    from report_dates import with_date_navigation
    return with_date_navigation(page, '2026-11-29')
