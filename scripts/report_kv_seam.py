# -*- coding: utf-8 -*-
"""The 2026-11-29 entry: retraining the student under the read rule the deployment pipeline
actually gives it, and then dropping the clean re-encode so the pipeline needs four cards."""
import html
import json
from pathlib import Path


def _ci(v, lo, hi, spec='.3f', sign=False):
    s = '+' if sign else ''
    return f'{v:{s}{spec}} <small>[{lo:+{spec}}, {hi:+{spec}}]</small>'


def _best(flag):
    return ' class="best"' if flag else ''


def build_kv_seam_page(base_page, data_dir):
    d = json.loads((Path(data_dir) / 'results.json').read_text())
    diagrams = (Path(data_dir).parents[2] / 'scripts/kv-seam-diagrams.html').read_text()
    t, ev, seam, q, sh = d['training'], d['evaluation'], d['seam'], d['quality'], d['sharpness']
    r2, fw, fps = d['r2'], d['four_way'], d['fps']
    rt, rev, rp = r2['training'], r2['evaluation'], r2['paired']

    # ------------------------------------------------------------------ header
    header = (
        '<header class="entry-header"><div class="page-icon" aria-hidden="true">▤</div>'
        '<div class="entry-date">2026 年 11 月 29–30 日</div><h1>按流水线读法重训</h1>'
        '<p class="entry-deck">模型分块生成视频，块与块的交界会有一道接缝。流水线上，块 n 要读前面几块的 KV 时，'
        '那些块自己还没算完，只能读到半成品——而训练时并不是这样读的。把训练改成和流水线完全一致的读法重训之后，'
        '接缝追平了必须串行的 clean 学生。接着再问一步：那个专门做干净重编码的第五个设备能不能也去掉？'
        '答案是能——接缝没有变差，逐帧画质反而更好，每条片段少 9 次模型前向，部署只要四张卡。</p>'
        '<div class="entry-tags"><span>Cosmos3-Edge</span><span>两种读法 · 各 2000 步</span>'
        '<span>36 条留出 session × 2 seed</span><span>4 卡 vs 5 设备</span></div></header>')

    # ------------------------------------------------- model design / recipes
    recipe = (
        '<div class="common-settings"><dl>'
        f'<div><dt>共同起点</dt><dd>两条臂都从 <code>{html.escape(t["warm_start"])}</code> 开始，'
        f'sha256 <code>{t["warm_start_sha256"][:16]}…</code>。下面的 clean 学生是同一个权重按串行干净读法推理的结果，'
        '所以三者同源，差别只在读法与这 2000 步训练。</dd></div>'
        '<div><dt>目标</dt><dd>DMD stage2：student、fake(critic)、冻结 real 三组 LoRA，forward 权重 1.0、DMD 权重 2.0，'
        'student 与 fake 交替更新。跨块的历史 KV 全程 detach，所以块 n+1 的 loss 不会回传到块 n。</dd></div>'
        f'<div><dt>读法 R3 · 五个设备</dt><dd><code>nearest: clean / older: clean</code>，'
        f'history_window {t["history_window"]}，相邻块错开一步并允许同拍逐层交换。'
        f'隔两块以上读到的是 <code>C</code>——干净重编码的版本。每条片段 '
        f'{t["forwards_per_rollout"]["denoise"]} 次去噪 + {t["forwards_per_rollout"]["clean_commit"]} 次重编码 = '
        f'<b>{t["forwards_per_rollout"]["total"]} 次</b>前向。'
        f'训练：{html.escape(t["hardware"])}，{t["seconds_per_step"]} s/步，{t["elapsed"]}，作业 {t["job"]}。</dd></div>'
        f'<div><dt>读法 R2 · 四张卡</dt><dd>把 <code>C</code> 整个拿掉：'
        f'<code>nearest: {rt["kv_source"]["nearest"]} / older: {rt["kv_source"]["older"]}</code>，'
        '隔两块以上一律读最脏的 <code>S4</code>。错开、交换、window 全部不变，'
        f'所以这是干净的单因素对照（seed {t["seed"]}、lr {t["lr"]:g}、SP{t["parallel"]["sp"]}、数据顺序都一致）。'
        f'每条片段 {rt["forwards_per_rollout"]["denoise"]} + {rt["forwards_per_rollout"]["clean_commit"]} = '
        f'<b>{rt["forwards_per_rollout"]["total"]} 次</b>前向，<code>clean_store_blocks</code> 为空——'
        '没有任何块需要被重新编码，第五个设备因此消失。'
        f'训练：{html.escape(rt["hardware"])}，{rt["seconds_per_step"]} s/步，{rt["elapsed"]}，作业 {rt["job"]}。</dd></div>'
        f'<div><dt>训练 loss 不能读</dt><dd>R2 的 val/loss {rt["val_loss"]}、boundary_mse {rt["val_boundary_mse"]}，'
        f'都远低于 R3 的 {rt["r3_val_loss"]} / {rt["r3_val_boundary_mse"]}，看上去像大胜。'
        '两个数都不作数：跨读法的 rollout 本来就不同，没有可比性；'
        f'而且 R3 自己的 val/loss 在第 1000/1500/2000 步是 {t["val_loss"]["1000"]}、{t["val_loss"]["1500"]}、'
        f'{t["val_loss"]["2000"]}，四位小数内是平的，同期 LPIPS 却变了 +0.029。结论只能来自留出集。</dd></div>'
        '</dl></div>')

    spd = d['speed']
    caveat = (
        '<div class="timing-box"><span class="small-label">评测与部署是不是同一回事</span>'
        '<h4>单进程评测的输出与真实四卡流水线逐位一致。</h4>'
        '<p>训练和评测都在单进程里按顺序生成十一个块，读法是一条限制：每一步只准读'
        '「在流水线上此刻已经算出来的」那个版本的 KV。四卡流水线也实际搭起来跑过：'
        '每张卡只做一个去噪步，相邻的卡在同一拍里逐层交换 KV。'
        f'同一片段、同一份噪声，两条路径输出的整段 latent <b>最大差为 {spd["pipeline"]["agreement_max_abs"]:.1f}</b>。'
        '所以本页所有接缝与画质数字，对真实部署一字不差地成立。</p>'
        '<p>另外，训练用的四张卡做的是<b>序列并行</b>（把一个样本的序列切成四份），'
        '和部署流水线的「每张卡固定一个去噪步」是两件不同的事。</p></div>')

    design = ('<section id="model-design" class="log-section">'
              '<div class="section-head"><div><h2>模型设计与训练细节</h2></div></div>'
              '<p class="section-intro">一条 121 帧的视频由 1 个锚点帧加 10 个块拼成，每个块经过 4 步去噪。'
              '块 n 生成时要读前面若干块的 KV——<b>读到哪个版本</b>，取决于流水线此刻算到了哪里。'
              '这一页做的事，就是把训练时的读法改成和流水线一致，然后比较下图的<b>左右两种</b>读法。</p>'
              + diagrams
              + '<p class="caption-note">右半边隔两块以上读到的是 <code>C</code>，由第五个设备专门产出；'
                '左半边把 <code>C</code> 整个拿掉，于是第五个设备没有存在的理由，每条片段也少 9 次前向。</p>'
              '<h3 class="result-title">训练配方</h3>' + recipe + caveat + '</section>')

    # --------------------------------------------------------- four-way video
    scene_list = '；'.join(f'{html.escape(s["clip"])}（{html.escape(s["note"])}，差 {s["diff"]:+.3f}）'
                          for s in fw['scenes'])
    sp = fw['diff_spread']
    video = ('<h3 class="result-title">Qualitative / 四路同步对比</h3>'
             '<div class="viewer-head"><p>左上：真实视频　右上：clean 单行（必须串行，51 次前向，1 卡）<br>'
             '左下：clean 跨 chunk（R3，50 次，5 设备）　右下：noisy 跨 chunk（R2，41 次，4 卡）</p>'
             '<a href="assets/kv-seam-20261129/four-way-comparison.mp4" download>下载 MP4 ↓</a></div>'
             '<div class="video-shell"><video controls playsinline preload="metadata" '
             'poster="assets/kv-seam-20261129/four-way-comparison.jpg" '
             'aria-label="真实视频、串行 clean 学生与两种跨块读法的同步对比">'
             '<source src="assets/kv-seam-20261129/four-way-comparison.mp4" type="video/mp4">'
             '请下载 MP4 观看。</video></div>'
             '<p class="caption-note">三个场景合辑，18.15 秒；121 帧/片段，统一 20 FPS 播放。'
             '四路使用<b>完全相同的初始噪声</b>（48 条片段的 <code>initial_noise_sha256</code> 与 '
             '<code>reference_rgb_sha256</code> 逐条一致），所以画面差异只来自读法和各自训出来的权重。'
             f'<br>片段按 R2 − R3 的接缝差值挑，<b>两个方向都放</b>：{scene_list}。'
             f'全体 {sp["total"]} 条里 {sp["r2_better"]} 条 R2 更好，差值中位数 {sp["median"]:+.4f}，'
             f'范围 {sp["min"]:+.3f} 到 {sp["max"]:+.3f}——<b>范围比均值大一个量级，所以单看任何一条都会被带偏。</b>'
             '视频为压缩观看副本，指标使用未压缩 RGB。</p>')

    arm_rows = ''.join(
        f'<tr><th scope="row">{html.escape(a["name"])}<small>{html.escape(a["detail"])}</small></th>'
        f'<td>{_ci(a["chunk"], *a["ci"], spec=".4f")}</td><td>{a["pulse"]:.4f}</td>'
        f'<td>{a["calls"] or "—"}</td><td>{a["devices"] or "—"}</td></tr>' for a in fw['arms'])
    four_table = ('<div class="table-wrap"><table class="results-table">'
                  f'<caption>{fw["sessions"]} 个 extension 会话 × 2 seed，共 {fw["clips_per_arm"]} 条/路；'
                  '括号内为配对自助 95% 区间</caption><thead><tr>'
                  '<th scope="col">读法</th><th scope="col">接缝跳变 ↓</th><th scope="col">潜在帧脉冲 ↓</th>'
                  '<th scope="col">模型前向</th><th scope="col">设备</th></tr></thead><tbody>'
                  + arm_rows + '</tbody></table></div>')

    vc = fw['vs_clean']
    vs_clean_four = ('<div class="table-wrap"><table class="results-table" style="min-width:0;max-width:560px">'
                     '<caption>接缝相对 clean 单行的配对差，负号表示交界更平</caption><thead><tr>'
                     '<th scope="col">− clean 单行</th><th scope="col">接缝跳变</th><th scope="col">判定</th>'
                     '</tr></thead><tbody>'
                     + ''.join(f'<tr><th scope="row">{html.escape(n)}</th>'
                               f'<td>{_ci(*vc[i], spec=".4f", sign=True)}</td>'
                               f'<td>{"含 0，分不开" if vc[i][1] * vc[i][2] < 0 else "不含 0，显著"}</td></tr>'
                               for i, n in (('r2', 'noisy 跨 chunk（R2）'),
                                            ('r3', 'clean 跨 chunk（R3）'), ('gt', '真实视频')))
                     + '</tbody></table></div>')

    # --------------------------------------------- R3 checkpoint sweep tables
    name = {v['id']: v['name'] for v in seam['variants']}
    qa = {r['id']: r for r in q['absolute']}
    rows = []
    for v in seam['variants']:
        i = v['id']
        r = qa.get(i)
        cells = (f'<td{_best(i == "wave1000")}>{_ci(v["chunk"], *v["ci"])}</td>'
                 + (f'<td>{r["lpips"]:.4f}</td><td>{r["psnr"]:.2f}</td><td>{r["ssim"]:.4f}</td>'
                    if r else '<td>—</td><td>—</td><td>—</td>'))
        rows.append(f'<tr><th scope="row">{html.escape(v["name"])}</th>{cells}</tr>')
    main_table = ('<div class="table-wrap"><table class="results-table">'
                  f'<caption>R3 读法的三个 checkpoint，对照 clean 学生与真实视频；作业 {ev["job"]}，'
                  f'{html.escape(ev["hardware"])}，{ev["sessions"]["all"]} 条 session × 2 seed</caption><thead><tr>'
                  '<th scope="col">变体</th><th scope="col">接缝跳变 ↓</th><th scope="col">LPIPS ↓</th>'
                  '<th scope="col">PSNR ↑ dB</th><th scope="col">SSIM ↑</th></tr></thead><tbody>'
                  + ''.join(rows) + '</tbody></table></div>')

    contrast = []
    for i in ('wave1000', 'wave1500', 'wave2000'):
        s, qq = seam['vs_clean'][i], q['vs_clean'][i]
        contrast.append(
            f'<tr><th scope="row">{html.escape(name[i])}</th>'
            f'<td>{_ci(s["chunk"], *s["ci"])}</td>'
            f'<td>{_ci(*qq["lpips"], spec=".4f")}</td>'
            f'<td>{_ci(*qq["psnr"], spec=".3f")}</td>'
            f'<td>{_ci(*qq["ssim"], spec=".4f")}</td></tr>')
    contrast_table = ('<div class="table-wrap"><table class="results-table">'
                      '<caption>相对 clean 学生的配对差值。接缝、LPIPS、SSIM 负号为好，PSNR 正号为好</caption>'
                      '<thead><tr><th scope="col">变体 − clean 学生</th><th scope="col">接缝跳变</th>'
                      '<th scope="col">LPIPS</th><th scope="col">PSNR dB</th><th scope="col">SSIM</th>'
                      '</tr></thead><tbody>' + ''.join(contrast) + '</tbody></table></div>')

    # ------------------------------------------------------ R2 vs R3 pairings
    def paired_table(step):
        p = rp[step]
        order = (('seam', '接缝跳变 ↓'), ('pulse', '潜在帧脉冲 ↓'), ('lpips', 'LPIPS 全片 ↓'),
                 ('lpips_last3', 'LPIPS 后三块 ↓'), ('psnr', 'PSNR ↑ dB'), ('ssim', 'SSIM ↑'))
        spec = {'seam': '.3f', 'pulse': '.3f', 'lpips': '.4f', 'lpips_last3': '.4f',
                'psnr': '.3f', 'ssim': '.4f'}
        out = []
        for k, label in order:
            r = p[k]
            up = k in ('psnr', 'ssim')
            better = 'r2' if (r['diff'][0] > 0) == up else 'r3'
            verdict = ('<b>R2 更好</b>' if better == 'r2' else '<b>R3 更好</b>') if r['sig'] else '分不开'
            out.append(f'<tr><th scope="row">{label}</th>'
                       f'<td{_best(r["sig"] and better == "r2")}>{r["r2"]:{spec[k]}}</td>'
                       f'<td{_best(r["sig"] and better == "r3")}>{r["r3"]:{spec[k]}}</td>'
                       f'<td>{_ci(*r["diff"], spec=spec[k], sign=True)}</td><td>{verdict}</td></tr>')
        return ('<div class="table-wrap"><table class="results-table">'
                f'<caption>第 {step} 步，{rev["sessions"]} 个会话 × 2 seed；差值为 R2 − R3，'
                '接缝/脉冲/LPIPS 负号为好，PSNR/SSIM 正号为好</caption><thead><tr>'
                '<th scope="col">指标</th><th scope="col">R2 · 四张卡</th><th scope="col">R3 · 五个设备</th>'
                '<th scope="col">R2 − R3</th><th scope="col">判定</th></tr></thead><tbody>'
                + ''.join(out) + '</tbody></table></div>')

    ops = r2['operating_points']
    best = {'seam': min(o['seam'] for o in ops), 'lpips': min(o['lpips'] for o in ops),
            'psnr': max(o['psnr'] for o in ops), 'ssim': max(o['ssim'] for o in ops)}
    op_table = ('<div class="table-wrap"><table class="results-table">'
                '<caption>两条臂各自的两个工作点；每列最好的一格加深</caption><thead><tr>'
                '<th scope="col">工作点</th><th scope="col">接缝跳变 ↓</th><th scope="col">LPIPS ↓</th>'
                '<th scope="col">PSNR ↑ dB</th><th scope="col">SSIM ↑</th></tr></thead><tbody>'
                + ''.join(f'<tr><th scope="row">{html.escape(o["name"])}<small>{o["devices"]} 设备</small></th>'
                          + ''.join(f'<td{_best(o[k] == best[k])}>{o[k]:{s}}</td>'
                                    for k, s in (('seam', '.3f'), ('lpips', '.4f'),
                                                 ('psnr', '.3f'), ('ssim', '.4f')))
                          + '</tr>' for o in ops)
                + '</tbody></table></div>')

    # ---------------------------------------------------------- sharpness bit
    blocks = ''.join(f'<tr><td>{n + 1}</td><td>{p:+.1f}%</td></tr>'
                     for n, p in enumerate(sh['per_block_pct']))
    sharp = ('<h3 class="result-title" id="sharpness">训得更久是真的更糊，还是只是偏离了真实未来？</h3>'
             '<p>LPIPS / PSNR / SSIM 都是拿生成视频和<b>真实未来</b>逐帧比。但这是自由生成的世界模型，'
             '它并不在重建那段真实视频，所以这三个数里混着两样东西：画面本身的退化，和轨迹偏离真实未来的速度。'
             '人眼看单条视频看不见后者。</p>'
             '<p>用<b>无参照</b>的高频能量把两者分开（判定规则在开算之前写定）：'
             f'Sobel 梯度能量 1000 步 {sh["sobel"]["wave1000"]:.3f}、2000 步 {sh["sobel"]["wave2000"]:.3f}，'
             f'差 {_ci(*sh["sobel"]["diff"], spec=".3f")}；Laplacian 方差差 {_ci(*sh["laplacian"]["diff"], spec=".1f")}。'
             f'两个区间都不含 0，{sh["clips_where_2000_softer"]}上 2000 步更糊。所以是真的更糊，不是单纯偏离。</p>'
             '<p>而且退化<b>随 rollout 单调加重</b>，十个块的区间全部不含 0：</p>'
             '<div class="table-wrap"><table class="results-table" style="min-width:0;max-width:430px">'
             '<caption>2000 步相对 1000 步的 Sobel 能量变化，按块</caption>'
             '<thead><tr><th scope="col">第几块</th><th scope="col">变化</th></tr></thead><tbody>'
             + blocks + '</tbody></table></div>'
             '<div class="viewer-head"><p>左上：真实视频　右上：clean 学生<br>'
             '左下：R3 读法 1000 步　右下：R3 读法 2000 步</p>'
             '<a href="assets/kv-seam-20261129/seam-comparison.mp4" download>下载 MP4 ↓</a></div>'
             '<div class="video-shell"><video controls playsinline preload="metadata" '
             'poster="assets/kv-seam-20261129/seam-comparison.jpg" '
             'aria-label="真实视频、clean 学生与两个 R3 checkpoint 的同步对比">'
             '<source src="assets/kv-seam-20261129/seam-comparison.mp4" type="video/mp4">'
             '请下载 MP4 观看。</video></div>'
             f'<p class="caption-note"><b>幅度要说清楚</b>：中位数只差 {sh["median_pct"]}%，而且 '
             f'{sh["clips_where_2000_sharper"]}上 2000 步反而更锐。把两条片段并排放着看（上面这段视频的下排），'
             '1000 步和 2000 步<b>肉眼分不出来</b>，有些场景 2000 步看着还更好。'
             '所以这两者之间的取舍是按指标做的，不是按肉眼——不要据此声称能看出差别。</p>')

    results = ('<section id="results" class="log-section">'
               '<div class="section-head"><div><h2>定性与定量结果</h2></div></div>'
               + video
               + '<h3 class="result-title">四路的接缝</h3>'
               + f'<p class="section-intro">{html.escape(fw["note"])}</p>'
               + four_table + vs_clean_four
               + '<p class="caption-note">这是本条路线第一次把<b>必须串行的 clean 学生</b>和两种可流水线的读法'
                 '放在同一组噪声上直接比，不再是经由别的变体搭的推链。结论：'
                 '<b>三者的接缝彼此分不开，也都和真实视频分不开。</b>'
                 'R2 用四张卡、41 次前向，接缝做到了和 51 次前向、完全不能流水线的 clean 学生一样平。</p>'
               f'<h3 class="result-title" id="quality-results">Quantitative / {ev["sessions"]["all"]} 条留出 session</h3>'
               + f'<p class="section-intro">{html.escape(d["baseline_note"])}</p>'
               + main_table
               + '<p class="caption-note">真实视频的接缝不是 1.000 而是 0.987，因为这个比值本身有噪声；'
                 '1.000 表示交界处和普通位置一样平滑。</p>'
               + contrast_table
               + '<p class="caption-note">R3 的三个 checkpoint 接缝彼此分不开'
               f'（1500−1000 为 {seam["between"]["1500-1000"]["chunk"]:+.3f} '
               f'[{seam["between"]["1500-1000"]["ci"][0]:+.3f}, {seam["between"]["1500-1000"]["ci"][1]:+.3f}]，'
               f'2000−1500 为 {seam["between"]["2000-1500"]["chunk"]:+.3f} '
               f'[{seam["between"]["2000-1500"]["ci"][0]:+.3f}, {seam["between"]["2000-1500"]["ci"][1]:+.3f}]，都跨 0）；'
               '真正把它们分开的是画质，而画质是单调下滑的。'
               '<b>所以只有接缝的评测不能用来排 checkpoint。</b></p>'
               + '<h3 class="result-title">去掉干净重编码之后</h3>'
               + f'<p>作业 {rev["job_2000"]}（2000 步）与 {rev["job_1000"]}（1000 步），'
                 f'{html.escape(rev["device"])}，每臂 {rev["clips_per_arm"]} 条。'
                 f'{html.escape(rev["pairing"])}，所以同一片段两边从完全相同的噪声出发，'
                 '唯一的差别是读法和各自训出来的权重。</p>'
               + paired_table('2000')
               + '<p class="caption-note">在第 2000 步上，接缝分不开，三项画质 R2 全部显著更好。</p>'
               + paired_table('1000')
               + '<p class="caption-note">但在第 1000 步上<b>结论翻了一半</b>：R3 的接缝显著更好'
                 '（区间上界 −0.0014，属于边缘显著），而 PSNR / SSIM 仍是 R2 更好，LPIPS 打平。</p>'
               + op_table
               + '<p class="caption-note">两条臂的甜点不在同一步：R2 从 1000 到 2000 接缝改善 0.012、画质略退；'
                 'R3 则接缝退化 0.017、画质退得更多。<b>所以正确的说法不是「R2 全面更好」，而是：'
                 '去掉干净重编码是一个取舍。</b>代价是约 0.017 的接缝（只在 1000 步那一档显著），'
                 '换来少一张卡、少 9 次前向、单卡快 21%、省 1.1 GiB 显存，外加 PSNR/SSIM 小幅更好。'
                 '参照系：真实视频 0.987、clean 学生 1.017，这四个工作点全都落在 0.99–1.01 之间。</p>'
               + sharp + '</section>')

    # ------------------------------------------------------------- throughput
    pl, m = spd['pipeline'], fps['measured']
    base = next(r for r in spd['rows'] if r['id'] == 'clean')
    speed_table = (
        '<div class="table-wrap"><table class="results-table">'
        f'<caption>全部实测，同一节点同一型号的卡（{html.escape(spd["device"])}），同一片段同一份噪声；'
        f'预热 {spd["warmup"]} 次后取 {spd["reps"]} 次中位数。fps = 120 个新帧 ÷ 去噪耗时</caption><thead><tr>'
        '<th scope="col">读法</th><th scope="col">怎么跑</th><th scope="col">模型前向</th>'
        '<th scope="col">每条片段</th><th scope="col">fps</th><th scope="col">相对 clean 单行</th>'
        '<th scope="col">每卡峰值显存</th></tr></thead><tbody>'
        + ''.join(
            f'<tr><th scope="row">{html.escape(r["name"])}</th><td>{html.escape(r["mode"])}</td>'
            f'<td>{r["calls"]}</td>'
            f'<td{_best(r["id"] == "r2pipe")}>{r["seconds"]:.2f} s</td>'
            f'<td{_best(r["id"] == "r2pipe")}>{r["fps"]:.1f}<small>FPS</small></td>'
            f'<td>{base["seconds"] / r["seconds"]:.2f}×</td><td>{r["peak_gib"]:.1f} GiB</td></tr>'
            for r in spd['rows'])
        + '</tbody></table></div>')

    tick_table = (
        '<div class="table-wrap"><table class="results-table" style="min-width:0;max-width:620px">'
        '<caption>流水线逐拍耗时（逐拍同步的诊断那一遍，rank 0 视角）</caption><thead><tr>'
        '<th scope="col">拍</th><th scope="col">同时在算的卡</th><th scope="col">这一拍</th>'
        '</tr></thead><tbody>'
        + ''.join(f'<tr><th scope="row">{html.escape(t["ticks"])}</th><td>{t["active"]}</td>'
                  f'<td>{html.escape(t["seconds"])}</td></tr>' for t in pl['tick_rows'])
        + '</tbody></table></div>')

    l40s_table = (
        '<div class="table-wrap"><table class="results-table">'
        f'<caption>单卡串行，{html.escape(m["device"])}，{html.escape(m["basis"])}</caption><thead><tr>'
        '<th scope="col">读法</th><th scope="col">模型前向</th><th scope="col">去噪</th>'
        '<th scope="col">去噪 fps</th><th scope="col">含解码</th><th scope="col">含解码 fps</th>'
        '<th scope="col">峰值显存</th></tr></thead><tbody>'
        + ''.join(f'<tr><th scope="row">{html.escape(r["name"])}</th><td>{r["calls"]}</td>'
                  f'<td>{r["rollout_s"]:.3f} s</td><td>{r["rollout_fps"]:.1f}<small>FPS</small></td>'
                  f'<td>{r["combined_s"]:.3f} s</td><td>{r["combined_fps"]:.1f}<small>FPS</small></td>'
                  f'<td>{r["mem_gib"]:.2f} GiB</td></tr>' for r in m['rows'])
        + '</tbody></table></div>')

    r2s = next(r for r in spd['rows'] if r['id'] == 'r2')
    throughput = (
        '<section id="throughput-results" class="log-section">'
        '<div class="section-head"><div><h2>推理速度</h2></div></div>'
        '<p class="section-intro">这一节的每个数都是实测。四卡流水线和三种单卡串行在<b>同一节点、同一型号的卡</b>上、'
        '用同一片段同一份噪声量出来，可以直接相比。</p>'
        + speed_table
        + f'<p class="caption-note"><b>R2 四卡流水线每条片段 {pl["seconds"]:.2f} 秒、{pl["fps"]:.1f} fps，'
          f'比同一张卡上的 R2 串行快 {pl["speedup_same_job"]:.2f} 倍，'
          f'比必须串行的 clean 单行快 {base["seconds"] / pl["seconds"]:.2f} 倍。</b>'
          '每张卡的显存峰值也更低，因为每张卡只负责一步。'
          'R3 部署要多一个专门做干净重编码的设备，本页只测了它的单卡串行时间。'
          f'倍数取自同一作业里紧挨着跑的串行对照（{pl["serial_same_job_seconds"]:.2f} 秒），'
          f'与表中另一作业量的 {r2s["seconds"]:.2f} 秒相差不到 1%。</p>'
        + '<h3 class="result-title">比纸面推算慢在哪里</h3>'
        + f'<p>纸面推算是「{pl["ticks"]} 拍 × 每次前向」，即 {pl["projected_seconds"]:.2f} 秒、'
          f'{pl["projected_speedup"]:.2f} 倍；实测 {pl["seconds"]:.2f} 秒、'
          f'{pl["speedup_same_job"]:.2f} 倍，只到推算的 '
          f'{pl["projected_seconds"] / pl["seconds"] * 100:.0f}%。逐拍看：</p>'
        + tick_table
        + f'<p class="caption-note"><b>只有一张卡在算的拍约等于一次前向；四张卡同时在算的稳态拍是一次前向的 '
          f'{pl["steady_over_forward"]:.1f} 倍。</b>多出来的是卡间搬运 KV：每条片段 rank 3 一家就要发出 '
          f'{pl["rank3_sent_gib"]:.1f} GB，四张卡合计约 {pl["total_moved_gib"]:.1f} GB，'
          f'稳态每拍约 {pl["per_tick_gib"]:.1f} GB。这台机器上四张卡两两之间是 '
          f'<code>{html.escape(spd["topology"])}</code>（经 PCIe 再穿过 CPU 之间的互联，没有 NVLink），'
          '是卡间通信最慢的一种连法。相邻卡逐层等待本身只占约 3 层的时间，不是大头。</p>'
        + '<p class="caption-note">这也意味着：<b>卡越快，搬运占的比例越大。</b>'
          '搬运的成本由卡之间怎么连决定，不随算力缩小；在一次前向快几倍的卡上，'
          '同样的连法会吃掉更大一部分收益。所以换硬件时，流水线的提速倍数要在目标机器上重新量。</p>'
        + '<h3 class="result-title">读法本身的代价：L40S 上 72 条片段</h3>'
        + l40s_table
        + '<p class="caption-note">配对差 R3 − R2 的去噪耗时为 '
        + _ci(*m['paired_rollout_diff'], spec='.3f', sign=True)
        + ' 秒，区间很窄。<b>每次前向两边几乎一样</b>（62.7 对 62.2 ms），差别纯粹是次数：41 对 50。'
          '这一组样本大，用来确认读法的代价；上面那张同卡表用来比较怎么部署。</p>'
        + '</section>')

    # ---------------------------------------------------------------- findings
    cont = r2['continuation']
    findings = (
        '<section id="findings" class="log-section findings-section">'
        '<div class="section-head"><div><h2>Findings</h2></div></div><ol class="finding-list">'
        '<li><h3>按流水线读法重训，接缝追平了必须串行的 clean 学生。</h3>'
        '<p>R3 读法 1000 步的接缝是 0.995，clean 学生是 1.017，配对差 −0.022 [−0.047, +0.006] 含 0。'
        'clean 学生每个块都要额外重编码一次、必须等上一块彻底算完才能开始下一块；'
        '重训后的模型按流水线读法跑，接缝却一样平。这是这条路线上第一次做到。</p></li>'
        '<li><h3>干净重编码可以整个去掉，接缝不变差。</h3>'
        '<p>在同一组噪声上，R2（四张卡、41 次前向）与必须串行的 clean 学生配对差 '
        f'{_ci(*fw["vs_clean"]["r2"], spec=".4f", sign=True)}，区间含 0；与 R3（五个设备、50 次）的差 '
        f'{_ci(*fw["r2_minus_r3"], spec=".4f", sign=True)}，也含 0。少一张卡、少 9 次前向，交界一样平。</p></li>'
        '<li><h3>这推翻了我们自己先前的预测。</h3>'
        '<p>根据一次<b>不重训、只换读法</b>的消融，先前预测「干净流值 0.05–0.08 的接缝，'
        '去掉大致等于把整轮重训的收益还回去」。实测是接缝分不开、画质还更好。'
        '错在哪：不重训时模型从没见过带噪历史，干净流当然是救命的；'
        '<b>一旦按这个读法重训，模型学会了从带噪历史里取信息，那个杠杆就消失了。</b>'
        '教训：未重训的读法消融不能外推到重训之后。</p></li>'
        '<li><h3>但这是取舍，不是白拿——要看工作点。</h3>'
        '<p>在第 2000 步上 R2 三项画质全胜、接缝分不开；可在第 1000 步上 R3 的接缝显著更好（−0.0169）。'
        '两条臂的甜点不在同一步，只拿一个步数去比就会得出过头的结论。'
        '代价约 0.017 接缝，换少一张卡、单卡快 21%、省 1.1 GiB。</p></li>'
        '<li><h3>四卡流水线实际跑起来了：输出与评测逐位一致，提速 '
        f'{spd["pipeline"]["speedup_same_job"]:.2f} 倍。</h3>'
        f'<p>每张卡只做一个去噪步、相邻卡同拍逐层交换 KV，每条片段 {spd["pipeline"]["seconds"]:.2f} 秒、'
        f'{spd["pipeline"]["fps"]:.1f} fps；同一张卡上串行是 {spd["pipeline"]["serial_same_job_seconds"]:.2f} 秒。'
        f'输出的整段 latent 与单进程评测最大差 {spd["pipeline"]["agreement_max_abs"]:.1f}，'
        '所以本页所有画质结论对真实部署成立。提速比纸面推算的 '
        f'{spd["pipeline"]["projected_speedup"]:.2f} 倍低，差在卡间搬运 KV：'
        f'四张卡同时在算的一拍是一次前向的 {spd["pipeline"]["steady_over_forward"]:.1f} 倍。</p></li>'
        '<li><h3>训练 loss 完全看不出这些事，有时还把方向指反。</h3>'
        f'<p>R3 的 val/loss 在第 1000、1500、2000 步分别是 {t["val_loss"]["1000"]}、{t["val_loss"]["1500"]}、'
        f'{t["val_loss"]["2000"]}，四位小数内是平的，而同期 LPIPS 变了 +0.029、PSNR 变了 −0.60。'
        f'跨读法更糟：R2 的 val/loss {rt["val_loss"]} 远低于 R3 的 {rt["r3_val_loss"]}，看上去像大胜，'
        '实际结论是接缝分不开、1000 步那一档还输。靠训练 loss 选 checkpoint 会直接选错。</p></li>'
        '</ol><div class="next-note"><span class="small-label">还没有答案的</span>'
        f'<p><b>一、</b>R2 训得更久会怎样。作业 {cont["job"]} 正在从第 {cont["from_step"]} 步续到第 '
        f'{cont["to_step"]} 步（{html.escape(cont["node"])}，{html.escape(cont["started"])} 起跑），'
        '要看接缝是否继续下探、画质是否继续滑。'
        '<b>二、</b>两条臂都只训了一次，没有训练种子重复；R2 自己在 500 / 1500 步的表现也没查。'
        '<b>三、</b>换一台卡间连得更好的机器（同一 PCIe 交换芯片或 NVLink）重测流水线；'
        '以及把 rank 3 发给三张下游卡的三份相同 KV 改成一次广播，看搬运能省多少。'
        '<b>四、</b>两条臂的训练硬件不同（R3 在 A6000、R2 在 L40S），这个差别没有量过；'
        '评测两边同机同噪声，所以判定本身不受影响。</p></div></section>')

    footer = ('<footer class="entry-footer">'
              '<a href="https://github.com/CeciliaTheBirb/research-log/tree/main/data/2026-11-29/kv-read-rule" '
              'target="_blank" rel="noopener">数据与复现记录 ↗</a>'
              '<span>2026.11.29–30 · Cecilia</span></footer>')

    body = header + design + results + throughput + findings + footer
    i = base_page.index('<main class="log-content"')
    j = base_page.index('</main>', i) + len('</main>')
    page = base_page[:i] + '<main class="log-content" id="log-2026-11-29">' + body + '</main>' + base_page[j:]
    page = page.replace('href="#log-2026-10-25"', 'href="#log-2026-11-29"')
    page = page.replace('<span>10.25</span>', '<span>11.29</span>')
    page = page.replace('<title>cecilia-research-log · 2026.10.25</title>',
                        '<title>cecilia-research-log · 2026.11.29 · 按流水线读法重训</title>')
    page = page.replace(
        '<meta name="description" content="Cecilia 的研究日志：模型设计与训练细节、定性与定量结果、Findings。'
        'Stage 3 蒸馏，L40S / A5000 优化后推理结果。">',
        '<meta name="description" content="Cecilia 的研究日志：把训练时读历史 KV 的方式改成与部署流水线一致，'
        '重训之后分块接缝追平必须串行的 clean 学生；再去掉专做干净重编码的第五个设备，接缝不变差、画质更好、'
        '每条片段少 9 次前向、部署只要四张卡。">')
    from report_dates import with_date_navigation
    return with_date_navigation(page, '2026-11-29')
