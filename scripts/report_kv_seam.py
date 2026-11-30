"""The 2026-11-29 entry: retraining the student under the read rule the four-GPU pipeline actually gives it."""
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
        '<div class="entry-date">2026 年 11 月 29 日</div><h1>按流水线读法重训</h1>'
        '<p class="entry-deck">模型分块生成视频，块与块的交界会有一道接缝。四卡流水线上，块 n 要读前面几块的 KV 时，'
        '那些块自己还没算完，只能读到半成品——而训练时并不是这样读的。把训练改成和流水线完全一致的读法重训之后，'
        '接缝追平了必须串行的 clean 学生。代价是逐帧画质，而且训得越久掉得越多。</p>'
        '<div class="entry-tags"><span>Cosmos3-Edge</span><span>4 × RTX A6000</span><span>2000 步</span>'
        '<span>36 条留出 session × 2 seed</span></div></header>')

    recipe = (
        '<div class="common-settings"><dl>'
        f'<div><dt>初始化</dt><dd>student 从 <code>{html.escape(t["warm_start"])}</code> 开始，'
        f'sha256 <code>{t["warm_start_sha256"][:16]}…</code>。下面的 clean 学生是同一个权重按串行干净读法推理的结果，'
        '所以两者同源，差别只在读法与这 2000 步训练。</dd></div>'
        '<div><dt>目标</dt><dd>DMD stage2：student、fake(critic)、冻结 real 三组 LoRA，forward 权重 1.0、DMD 权重 2.0，'
        'student 与 fake 交替更新。跨块的历史 KV 全程 detach，所以块 n+1 的 loss 不会回传到块 n。</dd></div>'
        f'<div><dt>读法</dt><dd>history_window {t["history_window"]}，相邻块错开一步并允许同拍逐层交换，'
        '新旧块都尽可能读干净重编码的版本——也就是上面那张图右半边。</dd></div>'
        f'<div><dt>算力</dt><dd>{html.escape(t["hardware"])}，'
        f'world={t["parallel"]["world"]} / dp={t["parallel"]["dp"]} / <b>sp={t["parallel"]["sp"]}</b>（序列并行）。'
        f'lr {t["lr"]:g}，seed {t["seed"]}，{t["steps"]} 步、每 {t["ckpt_every"]} 步存一次，'
        f'{t["seconds_per_step"]} s/步，共 {t["elapsed"]}，作业 {t["job"]} 正常结束。</dd></div>'
        f'<div><dt>一次 rollout 的代价</dt><dd>去噪 {t["forwards_per_rollout"]["denoise"]} 次 + '
        f'干净重编码 {t["forwards_per_rollout"]["clean_commit"]} 次 = <b>{t["forwards_per_rollout"]["total"]} 次</b>模型前向；'
        '不做干净重编码则是 41 次，部署也就只要四张卡。</dd></div>'
        '</dl></div>')

    caveat = (
        '<div class="timing-box"><span class="small-label">两个必须说清楚的前提</span>'
        '<h4>这条四卡流水线没有真正搭过。</h4>'
        '<p>上面的设备数、拍数都是<b>纸面设计</b>。训练和评测都在单进程里按顺序生成十一个块，'
        '读法只是一条<b>限制</b>：每一步只准读「如果真在那条流水线上跑、此刻已经算出来的」那个版本的 KV，'
        '其余版本虽然在内存里也不给读。所以本页结论成立的前提是「单进程模拟复现了流水线每一刻的信息可得性」，'
        '这个等价性本身还没有单独验证过。</p>'
        '<p>另外，训练用的四张卡做的是<b>序列并行</b>（把一个样本的序列切成四份），'
        '和部署流水线的「每张卡固定一个去噪步」是两件事，不要混。</p></div>')

    design = ('<section id="model-design" class="log-section">'
              '<div class="section-head"><div><h2>模型设计与训练细节</h2></div></div>'
              '<p class="section-intro">一条 121 帧的视频由 1 个锚点帧加 10 个块拼成，每个块经过 4 步去噪。'
              '块 n 生成时要读前面若干块的 KV——<b>读到哪个版本</b>，取决于流水线此刻算到了哪里。'
              '这一页做的事，就是把训练时的读法改成和流水线一致。</p>'
              + diagrams
              + '<h3 class="result-title">训练配方</h3>' + recipe + caveat + '</section>')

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
        s = seam['vs_clean'][i]
        qq = q['vs_clean'][i]
        contrast.append(
            f'<tr><th scope="row">{html.escape(name[i])}</th>'
            f'<td>{_ci(s["chunk"], *s["ci"])}</td>'
            f'<td>{_ci(qq["lpips"][0], qq["lpips"][1], qq["lpips"][2], ".4f")}</td>'
            f'<td>{_ci(qq["psnr"][0], qq["psnr"][1], qq["psnr"][2], ".3f")}</td>'
            f'<td>{_ci(qq["ssim"][0], qq["ssim"][1], qq["ssim"][2], ".4f")}</td></tr>')
    contrast_table = ('<div class="table-wrap"><table class="results-table">'
                      '<caption>相对 clean 学生的配对差值。接缝、LPIPS、SSIM 负号为好，PSNR 正号为好</caption><thead><tr>'
                      '<th scope="col">变体 − clean 学生</th><th scope="col">接缝跳变</th><th scope="col">LPIPS</th>'
                      '<th scope="col">PSNR dB</th><th scope="col">SSIM</th></tr></thead><tbody>'
                      + ''.join(contrast) + '</tbody></table></div>')

    blocks = ''.join(f'<tr><td>{n+1}</td><td>{p:+.1f}%</td></tr>' for n, p in enumerate(sh['per_block_pct']))
    sharp = ('<h3 class="result-title" id="sharpness">训得更久是真的更糊，还是只是偏离了真实未来？</h3>'
             '<p>LPIPS / PSNR / SSIM 都是拿生成视频和<b>真实未来</b>逐帧比。但这是自由生成的世界模型，'
             '它并不在重建那段真实视频，所以这三个数里混着两样东西：画面本身的退化，和轨迹偏离真实未来的速度。'
             '人眼看单条视频看不见后者。</p>'
             '<p>用<b>无参照</b>的高频能量把两者分开（判定规则在开算之前写定）：'
             f'Sobel 梯度能量 1000 步 {sh["sobel"]["wave1000"]:.3f}、2000 步 {sh["sobel"]["wave2000"]:.3f}，'
             f'差 {_ci(*sh["sobel"]["diff"], ".3f")}；Laplacian 方差差 {_ci(*sh["laplacian"]["diff"], ".1f")}。'
             f'两个区间都不含 0，{sh["clips_where_2000_softer"]}上 2000 步更糊。所以是真的更糊，不是单纯偏离。</p>'
             '<p>而且退化<b>随 rollout 单调加重</b>，十个块的区间全部不含 0：</p>'
             '<div class="table-wrap"><table class="results-table" style="min-width:0;max-width:430px">'
             '<caption>2000 步相对 1000 步的 Sobel 能量变化，按块</caption>'
             '<thead><tr><th scope="col">第几块</th><th scope="col">变化</th></tr></thead><tbody>'
             + blocks + '</tbody></table></div>'
             f'<p class="caption-note">但<b>幅度要说清楚</b>：中位数只差 {sh["median_pct"]}%，而且 '
             f'{sh["clips_where_2000_sharper"]}上 2000 步反而更锐。把两条片段并排放着看，'
             '1000 步和 2000 步<b>肉眼分不出来</b>，有些场景 2000 步看着还更好。'
             '所以这两者之间的取舍是按指标做的，不是按肉眼——不要据此声称能看出差别。</p>')

    results = ('<section id="results" class="log-section">'
               '<div class="section-head"><div><h2>定性与定量结果</h2></div></div>'
               '<h3 class="result-title">Qualitative / 同步对比视频</h3>'
               '<div class="viewer-head"><p>左上：真实视频　右上：clean 学生（必须串行）<br>'
               '左下：流水线读法 1000 步　右下：流水线读法 2000 步</p>'
               '<a href="assets/kv-seam-20261129/seam-comparison.mp4" download>下载 MP4 ↓</a></div>'
               '<div class="video-shell"><video controls playsinline preload="metadata" '
               'poster="assets/kv-seam-20261129/seam-comparison.jpg" aria-label="真实视频、clean 学生与两个重训 checkpoint 的同步对比">'
               '<source src="assets/kv-seam-20261129/seam-comparison.mp4" type="video/mp4">请下载 MP4 观看。</video></div>'
               '<p class="caption-note">三个场景合辑，18.15 秒；121 帧/片段，统一 20 FPS 播放。'
               '三条片段按接缝改善取中位附近挑选，不是挑出来的最好案例。视频为压缩观看副本，指标使用未压缩 RGB。</p>'
               f'<h3 class="result-title" id="quality-results">Quantitative / {ev["sessions"]["all"]} 条留出 session</h3>'
               + f'<p class="section-intro">{html.escape(d["baseline_note"])}</p>'
               + main_table
               + '<p class="caption-note">真实视频的接缝不是 1.000 而是 0.987，因为这个比值本身有噪声；'
               '1.000 表示交界处和普通位置一样平滑。</p>'
               + contrast_table
               + '<p class="caption-note">三个 checkpoint 的接缝彼此分不开'
               f'（1500−1000 为 {seam["between"]["1500-1000"]["chunk"]:+.3f} '
               f'[{seam["between"]["1500-1000"]["ci"][0]:+.3f}, {seam["between"]["1500-1000"]["ci"][1]:+.3f}]，'
               f'2000−1500 为 {seam["between"]["2000-1500"]["chunk"]:+.3f} '
               f'[{seam["between"]["2000-1500"]["ci"][0]:+.3f}, {seam["between"]["2000-1500"]["ci"][1]:+.3f}]，都跨 0）；'
               '真正把它们分开的是画质，而画质是单调下滑的。</p>'
               + sharp + '</section>')

    findings = (
        '<section id="findings" class="log-section findings-section">'
        '<div class="section-head"><div><h2>Findings</h2></div></div><ol class="finding-list">'
        '<li><h3>接缝追平了必须串行的 clean 学生。</h3>'
        '<p>1000 步的接缝是 0.995，clean 学生是 1.017，配对差 −0.022 [−0.047, +0.006] 含 0；'
        '2000 步 1.014，差 −0.003 [−0.029, +0.030]。clean 学生每个块都要额外重编码一次、'
        '必须等上一块彻底算完才能开始下一块；重训后的模型按流水线读法跑，接缝却一样平。'
        '这是这条路线上第一次做到。</p></li>'
        '<li><h3>1000 步的 LPIPS 比 clean 学生还好，但 PSNR 和 SSIM 更差。</h3>'
        '<p>LPIPS −0.0120 [−0.0203, −0.0039]，区间不含 0；PSNR −0.4965、SSIM −0.0276 则明显更差。'
        '所以不是全面超越 clean 学生，是换了一组取舍：感知相似度更好，逐像素保真更差。</p></li>'
        '<li><h3>训得越久，接缝不再改善，画质单调下滑。</h3>'
        '<p>接缝从 1000 到 2000 步只动了 +0.019，两段区间都跨 0；同期 LPIPS 从 0.3626 涨到 0.3915，'
        'PSNR 从 16.92 掉到 16.32，每 500 步的差值区间都不含 0。多训的那 1000 步没有买到任何接缝收益。</p></li>'
        '<li><h3>1000 步和 2000 步肉眼分不出来。</h3>'
        f'<p>无参照锐度的中位差只有 {sh["median_pct"]}%，而且 {sh["clips_where_2000_sharper"]}上 2000 步反而更锐。'
        '指标在方向上是对的（2000 步确实更糊，且后段的块掉得更多），但量级小到并排看也看不出来，'
        '有些场景 2000 步看着还更好。选 1000 步的理由是指标更稳、训练时间减半，不是「看得出来」。</p></li>'
        '<li><h3>训练 loss 完全看不出这件事。</h3>'
        f'<p>val/loss 在第 1000、1500、2000 步分别是 {t["val_loss"]["1000"]}、{t["val_loss"]["1500"]}、{t["val_loss"]["2000"]}，'
        '四位小数内是平的，而同期 LPIPS 变了 +0.029、PSNR 变了 −0.60。'
        '靠训练 loss 选 checkpoint 会直接选错，只有留出集评测能看见。</p></li>'
        '<li><h3>只有接缝的评测不能用来排 checkpoint。</h3>'
        '<p>同一批 checkpoint 在另一台机器上只测接缝时，1000 与 2000 的名次是反的——两边都不显著，'
        '点估计在噪声里翻了方向。能把它们分开的是画质，而那次评测没有画质指标。'
        '今后任何用于选 checkpoint 的评测都必须带 LPIPS / PSNR / SSIM。</p></li>'
        '</ol><div class="next-note"><span class="small-label">NEXT QUESTIONS</span>'
        '<p>去掉干净重编码那一步能不能也训得回来——那样每条片段 41 次前向而不是 50 次，部署只要四张卡。'
        '按现有的拆解，干净流是目前最强的单一杠杆，所以这件事并不乐观，但没训过就不算答案，正在训。'
        '以及：验证「单进程模拟 = 真流水线」这个所有结论都依赖的前提。</p></div></section>')

    footer = ('<footer class="entry-footer">'
              '<a href="https://github.com/CeciliaTheBirb/research-log/tree/main/data/2026-11-29/kv-read-rule" '
              'target="_blank" rel="noopener">数据与复现记录 ↗</a>'
              '<span>2026.11.29 · Cecilia</span></footer>')

    body = header + design + results + findings + footer
    i = base_page.index('<main class="log-content"')
    j = base_page.index('</main>', i) + len('</main>')
    page = base_page[:i] + '<main class="log-content" id="log-2026-11-29">' + body + '</main>' + base_page[j:]
    page = page.replace('href="#log-2026-10-25"', 'href="#log-2026-11-29"')
    page = page.replace('<span>10.25</span>', '<span>11.29</span>')
    page = page.replace('<title>cecilia-research-log · 2026.10.25</title>',
                        '<title>cecilia-research-log · 2026.11.29 · 按流水线读法重训</title>')
    page = page.replace(
        '<meta name="description" content="Cecilia 的研究日志：模型设计与训练细节、定性与定量结果、Findings。Stage 3 蒸馏，L40S / A5000 优化后推理结果。">',
        '<meta name="description" content="Cecilia 的研究日志：把训练时读历史 KV 的方式改成与四卡流水线一致，重训之后分块接缝追平必须串行的 clean 学生；代价是逐帧画质，而且训得越久掉得越多。">')
    from report_dates import with_date_navigation
    return with_date_navigation(page, '2026-11-29')
