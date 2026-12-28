/* ==========================================================================
   HoloDreams-Auto Desktop Frontend Controller (WebView2 GPU)
   ========================================================================== */

const App = {
  data: null,
  activePage: 'daily',
  lastLogSeq: 0,
  stickLogBottom: true,
  recordingHotkey: false,
  saveTimer: null,
  allRecords: [],
  chartSongs: null,
  board: {
    state: null,
    zoom: 1,
    panX: 0,
    panY: 0,
    dragging: false,
    dragMoved: false,
    dragStartX: 0,
    dragStartY: 0,
    dragOriginX: 0,
    dragOriginY: 0,
    nodeScreenPos: [],
    hoverCell: null,
  },

  api() {
    return window.pywebview && window.pywebview.api;
  },

  toast(message, kind = 'info', duration = 2200) {
    const stack = document.getElementById('toastStack');
    const el = document.createElement('div');
    el.className = `toast-pill ${kind}`;
    el.textContent = message;
    stack.appendChild(el);
    setTimeout(() => {
      el.classList.add('leaving');
      setTimeout(() => el.remove(), 200);
    }, duration);
  },

  esc(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  },

  async init() {
    const api = this.api();
    if (!api) {
      setTimeout(() => this.init(), 40);
      return;
    }
    this.data = await api.get_bootstrap();
    this.hydrateTopbar();
    this.bindStaticEvents();
    this.renderTaskList();
    this.renderContextPanel(false);
    this.hydrateSettings();
    this.updateRunButton();
    this.moveNavIndicator(document.querySelector('.nav-tab.is-active'));
    this.startPolling();
  },

  payload() {
    return {
      config: this.data.config,
      gui_state: this.data.gui_state,
      selected_task: this.data.selected_task,
      debug_log: this.data.debug_log,
    };
  },

  scheduleSave() {
    clearTimeout(this.saveTimer);
    this.saveTimer = setTimeout(() => {
      const api = this.api();
      if (api && this.data) {
        api.save_state(this.payload(), false).catch(() => {});
      }
    }, 260);
  },

  /* ==================== 顶栏与导航动画 ==================== */
  hydrateTopbar() {
    const d = this.data;
    document.getElementById('appVersion').textContent = `v${d.version}${d.is_admin ? ' · 管理员' : ''}`;
    if (d.icon_data_url) {
      const logo = document.getElementById('brandLogo');
      logo.innerHTML = `<img src="${d.icon_data_url}" alt="HoloDreams" />`;
    }
    const selProf = document.getElementById('selProfile');
    selProf.innerHTML = d.profiles
      .map((p) => `<option value="${this.esc(p.id)}"${p.id === d.active_profile.id ? ' selected' : ''}>${this.esc(p.name)}</option>`)
      .join('');

    const fillBackends = (sel) => {
      sel.innerHTML = d.options.backends
        .map((b) => `<option value="${this.esc(b)}"${b === d.config.backend_label ? ' selected' : ''}>${this.esc(b)}</option>`)
        .join('');
    };
    fillBackends(document.getElementById('selTopBackend'));
    fillBackends(document.getElementById('selSetBackend'));

    const selPost = document.getElementById('selPostAction');
    selPost.innerHTML = d.options.post_actions
      .map((a) => `<option value="${this.esc(a)}"${a === d.gui_state.post_action ? ' selected' : ''}>${this.esc(a)}</option>`)
      .join('');
    document.getElementById('chkDebugLog').checked = !!d.debug_log;
    this.updateRunningBadge(d.running, d.status_text);
  },

  moveNavIndicator(tabEl) {
    const ind = document.getElementById('navIndicator');
    if (!tabEl || !ind) return;
    ind.style.width = `${tabEl.offsetWidth}px`;
    ind.style.transform = `translateX(${tabEl.offsetLeft}px)`;
  },

  switchPage(page) {
    if (this.recordingHotkey && page !== 'settings') {
      this.stopHotkeyRecord(false);
    }
    this.activePage = page;
    document.querySelectorAll('.nav-tab').forEach((btn) => {
      const active = btn.dataset.page === page;
      btn.classList.toggle('is-active', active);
      if (active) this.moveNavIndicator(btn);
    });
    document.querySelectorAll('.page').forEach((sec) => {
      sec.classList.toggle('is-active', sec.dataset.page === page);
    });
    if (page === 'records') this.refreshRecords();
    if (page === 'board') this.refreshBoardState();
  },

  /* ==================== 任务队列（流畅拖拽 + 选中动画） ==================== */
  taskTitle(key) {
    if (key === 'standalone_play') return '独立打歌（仅打歌）';
    const found = this.data.options.tasks.find((t) => t.key === key);
    return found ? found.title : key;
  },

  renderTaskList() {
    const list = document.getElementById('taskList');
    const order = this.data.gui_state.task_order || [];
    const selected = this.data.selected_task;
    const standaloneBtn = document.getElementById('btnStandalonePlay');
    if (standaloneBtn) {
      standaloneBtn.classList.toggle('is-active', selected === 'standalone_play');
    }
    list.innerHTML = order
      .map((key) => {
        const checked = !!this.data.gui_state[`queue_${key}`];
        const active = key === selected;
        return `
          <div class="task-row${active ? ' is-active' : ''}" data-key="${this.esc(key)}" draggable="true" role="listitem">
            <span class="task-grip" title="拖动调整顺序">⋮⋮</span>
            <input type="checkbox" class="custom-check task-chk" data-key="${this.esc(key)}" ${checked ? 'checked' : ''} />
            <span class="task-name">${this.esc(this.taskTitle(key))}</span>
            <span class="task-chevron">›</span>
          </div>`;
      })
      .join('');

    let dragKey = null;
    list.querySelectorAll('.task-row').forEach((row) => {
      const key = row.dataset.key;
      row.addEventListener('click', (e) => {
        if (e.target.closest('.task-chk')) return;
        if (this.data.selected_task !== key) {
          this.data.selected_task = key;
          this.renderTaskList();
          this.renderContextPanel(true);
          this.scheduleSave();
        }
      });
      row.querySelector('.task-chk').addEventListener('change', (e) => {
        this.data.gui_state[`queue_${key}`] = e.target.checked;
        this.updateRunButton();
        this.refreshDailyPreviewText();
        this.scheduleSave();
      });
      row.addEventListener('dragstart', (e) => {
        dragKey = key;
        row.classList.add('is-dragging');
        e.dataTransfer.effectAllowed = 'move';
        e.dataTransfer.setData('text/plain', key);
      });
      row.addEventListener('dragend', () => {
        dragKey = null;
        list.querySelectorAll('.task-row').forEach((r) => r.classList.remove('is-dragging', 'is-drop-before', 'is-drop-after'));
      });
      row.addEventListener('dragover', (e) => {
        if (!dragKey || dragKey === key) return;
        e.preventDefault();
        const rect = row.getBoundingClientRect();
        const after = e.clientY > rect.top + rect.height / 2;
        list.querySelectorAll('.task-row').forEach((r) => r.classList.remove('is-drop-before', 'is-drop-after'));
        row.classList.add(after ? 'is-drop-after' : 'is-drop-before');
      });
      row.addEventListener('drop', (e) => {
        if (!dragKey || dragKey === key) return;
        e.preventDefault();
        const rect = row.getBoundingClientRect();
        const after = e.clientY > rect.top + rect.height / 2;
        const arr = [...this.data.gui_state.task_order];
        const fromIdx = arr.indexOf(dragKey);
        if (fromIdx < 0) return;
        arr.splice(fromIdx, 1);
        let toIdx = arr.indexOf(key);
        if (after) toIdx += 1;
        arr.splice(toIdx, 0, dragKey);
        this.data.gui_state.task_order = arr;
        this.renderTaskList();
        this.refreshDailyPreviewText();
        this.scheduleSave();
        this.toast('已更新任务执行顺序', 'info', 1600);
      });
    });
  },

  updateRunButton() {
    const btn = document.getElementById('btnMainRun');
    const txt = document.getElementById('btnMainRunText');
    const btnSingle = document.getElementById('btnRunSingle');
    const btnStandaloneStart = document.getElementById('ctxStandaloneStart');
    const selProf = document.getElementById('selProfile');
    if (btnSingle) {
      btnSingle.textContent = this.data.selected_task === 'standalone_play' ? '启动独立打歌' : '单独运行此项';
    }
    if (this.data.running) {
      const hk = this.data.config.stop_hotkey;
      btn.classList.add('is-stop');
      txt.textContent = hk && hk !== 'none' ? `停止任务 (${hk})` : '停止任务';
      btnSingle.disabled = true;
      if (btnStandaloneStart) btnStandaloneStart.disabled = true;
      selProf.disabled = true;
    } else {
      const enabledCount = this.data.options.tasks.filter((t) => !!this.data.gui_state[`queue_${t.key}`]).length;
      btn.classList.remove('is-stop');
      txt.textContent = enabledCount > 0 ? `开始运行（已选 ${enabledCount} 项）` : '开始运行（未选任务）';
      btnSingle.disabled = false;
      if (btnStandaloneStart) btnStandaloneStart.disabled = false;
      selProf.disabled = false;
    }
  },

  updateRunningBadge(running, statusText) {
    const pill = document.getElementById('statusPill');
    const lbl = document.getElementById('statusText');
    pill.classList.toggle('is-running', !!running);
    lbl.textContent = running ? `运行中：${statusText}` : (statusText || '空闲就绪');
  },

  /* ==================== 中栏：各任务参数面板（0 简报、0 视觉校准） ==================== */
  selectHtml(id, options, value, cls = 'select-control w-220') {
    const opts = options
      .map((o) => `<option value="${this.esc(o)}"${o === value ? ' selected' : ''}>${this.esc(o)}</option>`)
      .join('');
    return `<select id="${id}" class="${cls}">${opts}</select>`;
  },

  segHtml(id, values, activeVal) {
    return `<div class="seg-control" id="${id}">${values
      .map((v) => `<button type="button" class="seg-option${v === activeVal ? ' is-active' : ''}" data-val="${this.esc(v)}">${this.esc(v)}</button>`)
      .join('')}</div>`;
  },

  chartOffsetRowHtml() {
    const cfg = this.data.config || {};
    return `
      <div class="form-row">
        <div class="form-meta">
          <label class="form-label" for="ctxChartOffset">看谱判定偏移微调（ms）</label>
          <span class="form-hint">看谱专用（与视觉隔离），负值提前、正值延后，改一处全部看谱模式共用</span>
        </div>
        <div class="offset-stepper">
          <button type="button" class="btn-soft btn-xs" id="btnChartOffMinus">-0.5</button>
          <input type="number" step="0.5" min="-200" max="200" id="ctxChartOffset" class="input-control w-100" value="${this.esc(cfg.chart_offset_ms ?? '0')}" />
          <button type="button" class="btn-soft btn-xs" id="btnChartOffPlus">+0.5</button>
        </div>
      </div>`;
  },

  humanizePrefixForTask(key) {
    if (key === 'clear_solo') return 'solo';
    if (key === 'clear_multi_grade') return 'grade';
    if (key === 'clear_multi_party') return 'party';
    if (key === 'score') return 'score';
    if (key === 'ap_s') return 'aps';
    if (key === 'standalone_play') return 'standalone';
    return null;
  },

  chartHumanizeRowsHtml(prefix) {
    const st = this.data.gui_state || {};
    const on = !!st[`${prefix}_humanize_enabled`];
    return `
      <div class="form-row">
        <div class="form-meta">
          <label class="form-label" for="ctxHumanizeEnabled">拟人化随机偏移（看谱）</label>
          <span class="form-hint">仅对当前功能生效，与其他模式独立；每局随机挑 N 颗安全单键加大偏移（默认关闭；28~42ms 稳落普通 PERFECT 保 AP）</span>
        </div>
        <input type="checkbox" id="ctxHumanizeEnabled" class="switch-input" ${on ? 'checked' : ''} />
      </div>
      <div class="form-row" id="ctxHumanizeDetailRow"${on ? '' : ' hidden style="display:none;"'}>
        <div class="form-meta">
          <span class="form-label">随机键数与幅度</span>
          <span class="form-hint">范围 0~500 颗 / ±0~120ms（68~85ms 可随机出 GREAT 保 FC）</span>
        </div>
        <div class="offset-stepper">
          <label class="form-hint" for="ctxHumanizeCount">随机键数 N</label>
          <input type="number" min="0" max="500" step="1" id="ctxHumanizeCount" class="input-control" style="width:68px;" value="${this.esc(st[`${prefix}_humanize_count`] ?? '8')}" />
          <label class="form-hint" for="ctxHumanizeMin">幅度（ms）</label>
          <input type="number" min="0" max="120" step="1" id="ctxHumanizeMin" class="input-control" style="width:66px;" value="${this.esc(st[`${prefix}_humanize_min_ms`] ?? '28')}" />
          <span class="form-hint">~</span>
          <input type="number" min="0" max="120" step="1" id="ctxHumanizeMax" class="input-control" style="width:66px;" value="${this.esc(st[`${prefix}_humanize_max_ms`] ?? '42')}" />
        </div>
      </div>`;
  },

  chartSyncRowHtml() {
    const syncing = !!this.data.chart_syncing;
    return `
      <div class="form-row">
        <div class="form-meta">
          <span class="form-label">看谱谱面库</span>
          <span class="form-hint">离线预下载全部 .sus 谱面，打歌零等待</span>
        </div>
        <div class="chart-sync-inline">
          <button type="button" class="btn-soft-accent" id="btnChartSync">${syncing ? '取消同步' : '同步全部谱面'}</button>
          <span class="chart-status-text" id="lblChartStatus">${this.esc(this.data.chart_status_text || '')}</span>
        </div>
      </div>`;
  },

  renderContextPanel(animate = true) {
    const key = this.data.selected_task;
    const st = this.data.gui_state;
    const cfg = this.data.config;
    const opts = this.data.options;
    document.getElementById('ctxTitle').textContent = this.taskTitle(key);
    const btnSingleTop = document.getElementById('btnRunSingle');
    if (btnSingleTop) {
      btnSingleTop.textContent = key === 'standalone_play' ? '启动独立打歌' : '单独运行此项';
    }
    const body = document.getElementById('ctxBody');

    let html = '';
    if (key === 'start') {
      html = `
        <div class="tip-callout">自动唤起并连接游戏窗口，就绪后继续执行后续队列任务。</div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxBackend">当前运行平台</label></div>
          ${this.selectHtml('ctxBackend', opts.backends, cfg.backend_label)}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxPackage">游戏区服包名</label></div>
          ${this.selectHtml('ctxPackage', opts.packages, cfg.package)}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxInstance">MuMu 实例编号</label><span class="form-hint">默认单开填 0</span></div>
          <input type="number" min="0" id="ctxInstance" class="input-control w-100" value="${this.esc(cfg.instance)}" />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxLang">OCR 语言模型</label></div>
          ${this.selectHtml('ctxLang', opts.lang_models, cfg.lang_model)}
        </div>
        <div class="form-row" style="margin-top:10px;">
          <button type="button" class="btn-soft" id="ctxTestConn">测试连接并截图</button>
          <button type="button" class="btn-soft-accent" id="ctxGoSettings">更多设备设置 →</button>
        </div>`;
    } else if (key === 'daily') {
      const jobsHtml = opts.daily_jobs
        .map((j) => {
          const chk = !!(st.daily_jobs && st.daily_jobs[j.key]);
          return `
            <label class="daily-job-item">
              <input type="checkbox" class="custom-check daily-job-chk" data-job="${this.esc(j.key)}" ${chk ? 'checked' : ''} />
              <span>${this.esc(j.label)}</span>
            </label>`;
        })
        .join('');
      html = `
        <div class="daily-toolbar">
          <button type="button" class="btn-soft btn-xs" id="btnDailyRec">推荐项</button>
          <button type="button" class="btn-soft btn-xs" id="btnDailyAll">全选</button>
          <button type="button" class="btn-soft btn-xs" id="btnDailyNone">清空</button>
        </div>
        <div class="daily-jobs-list">${jobsHtml}</div>
        <div class="queue-preview-box">
          <div class="queue-preview-title">当前执行队列 · 0 钻石安全护栏</div>
          <div id="dailyQueuePreview"></div>
        </div>`;
    } else if (key === 'clear_solo' || key === 'clear_multi_grade' || key === 'clear_multi_party') {
      const prefix = key === 'clear_solo' ? 'solo' : key === 'clear_multi_grade' ? 'grade' : 'party';
      const spec = opts.clear_specs[prefix];
      const lbValues =
        prefix === 'party'
          ? ['0', '1', '2', '3', '5', '10', '自动（按持有能量）', '保持游戏设置']
          : ['自动（按持有能量）', '保持游戏设置', '0', '1', '2', '3', '5', '10'];
      html = `
        <div class="tip-callout">${this.esc(spec.tip)}</div>
        <div class="section-divider"><span>演出能量与停止条件</span></div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxRefill">使用恢复饮料</label><span class="form-hint">不足时仅用道具补充，绝不消耗钻石</span></div>
          <input type="checkbox" id="ctxRefill" class="switch-input" ${st[`${prefix}_lb_refill`] ? 'checked' : ''} />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxRefillLimit">补充上限（演出能量）</label><span class="form-hint">0 = 直到饮料用完</span></div>
          <input type="number" min="0" id="ctxRefillLimit" class="input-control w-100" value="${this.esc(st[`${prefix}_refill_limit`])}" />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxLbCost">单局演出能量消耗</label></div>
          ${this.selectHtml('ctxLbCost', lbValues, st[`${prefix}_lb_cost`], 'select-control w-160')}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxMaxPlays">最多演出局数</label><span class="form-hint">${prefix === 'party' ? '0 = 直到手动停止' : '0 = 直到演出能量耗尽'}</span></div>
          <input type="number" min="0" id="ctxMaxPlays" class="input-control w-100" value="${this.esc(st[`${prefix}_max_plays`])}" />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxTargetPt">目标累计活动 Pt</label><span class="form-hint">0 = 不限；达到累计值后停止</span></div>
          <input type="text" id="ctxTargetPt" class="input-control w-120" value="${this.esc(st[`${prefix}_target_event_pt`])}" />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxTargetBadges">目标持有活动徽章</label><span class="form-hint">0 = 不限；达到持有值后停止</span></div>
          <input type="text" id="ctxTargetBadges" class="input-control w-120" value="${this.esc(st[`${prefix}_target_event_badges`])}" />
        </div>

        <div class="section-divider"><span>打歌与选曲设置</span></div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxPlayMethod">执行方式</label></div>
          ${this.selectHtml('ctxPlayMethod', opts.play_methods, st[`${prefix}_play_method`])}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxNoteSpeed">游戏流速 note_speed</label><span class="form-hint">须与游戏内音符流速一致（如 10.0）</span></div>
          <input type="text" id="ctxNoteSpeed" class="input-control w-100" value="${this.esc(cfg.note_speed)}" />
        </div>
        ${this.chartOffsetRowHtml()}
        ${this.chartHumanizeRowsHtml(prefix)}
        ${this.chartSyncRowHtml()}
        <div class="form-row">
          <div class="form-meta"><span class="form-label">乐曲难度</span></div>
          ${this.segHtml('ctxDiffSeg', ['EASY', 'NORMAL', 'HARD', 'EXPERT'], st[`${prefix}_difficulty`])}
        </div>
        ${
          spec.has_pickup
            ? `<div class="form-row">
                 <div class="form-meta"><label class="form-label" for="ctxPickup">共同演出 Pickup</label><span class="form-hint">${spec.has_song_select ? '选曲时点 Pickup（关闭按选曲方式）' : '选曲时点 Pickup（关闭直接确认当前曲目）'}</span></div>
                 <input type="checkbox" id="ctxPickup" class="switch-input" ${st[`${prefix}_multi_pickup`] ? 'checked' : ''} />
               </div>`
            : ''
        }
        ${
          spec.has_reselect
            ? `<div class="form-row">
                 <div class="form-meta"><label class="form-label" for="ctxReselect">多人重切领队</label><span class="form-hint">切其他领队再切回，防领队加成失效 Bug</span></div>
                 <input type="checkbox" id="ctxReselect" class="switch-input" ${st[`${prefix}_multi_reselect_leader`] ? 'checked' : ''} />
               </div>`
            : ''
        }
        ${
          spec.has_song_select
            ? `<div class="form-row">
                 <div class="form-meta"><label class="form-label" for="ctxSongMode">选曲方式</label></div>
                 ${this.selectHtml('ctxSongMode', opts.song_modes, st[`${prefix}_song_mode`], 'select-control w-160')}
               </div>
               <div class="form-row">
                 <div class="form-meta"><label class="form-label" for="ctxSongList">指定曲名 / 歌单</label><span class="form-hint">单曲或逗号分隔，留空按选曲方式</span></div>
                 <input type="text" id="ctxSongList" class="input-control w-220" placeholder="留空按选曲方式" value="${this.esc(st[`${prefix}_song_list`])}" />
               </div>`
            : ''
        }`;
    } else if (key === 'score') {
      html = `
        <div class="tip-callout">仅支持单人个人演出（SOLO）；打歌至结算页读取 SCORE，低于目标分数自动重刷，达标后停止并通知（默认 0 体力）。</div>
        <div class="section-divider"><span>刷分目标与体力</span></div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxTargetScore">目标单局分数</label><span class="form-hint">&gt;= 该分数才停止，支持逗号分隔（0 = 不限）</span></div>
          <input type="text" id="ctxTargetScore" class="input-control w-160" placeholder="例如 2,963,619" value="${this.esc(cfg.target_score)}" />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxScoreLb">单局演出能量消耗</label><span class="form-hint">默认 0（刷分不扣体力）</span></div>
          ${this.selectHtml('ctxScoreLb', ['0', '保持游戏设置', '自动（按持有能量）', '1', '2', '3', '5', '10'], st.score_lb_cost, 'select-control w-160')}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxScoreMax">最多兜底局数</label><span class="form-hint">0 = 一直刷直到分数达标</span></div>
          <input type="number" min="0" id="ctxScoreMax" class="input-control w-100" value="${this.esc(st.score_max_plays)}" />
        </div>

        <div class="section-divider"><span>打歌与选曲设置</span></div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxScorePm">执行方式</label></div>
          ${this.selectHtml('ctxScorePm', opts.play_methods, st.score_play_method)}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxNoteSpeed">游戏流速 note_speed</label><span class="form-hint">须与游戏内音符流速一致</span></div>
          <input type="text" id="ctxNoteSpeed" class="input-control w-100" value="${this.esc(cfg.note_speed)}" />
        </div>
        ${this.chartOffsetRowHtml()}
        ${this.chartHumanizeRowsHtml('score')}
        ${this.chartSyncRowHtml()}
        <div class="form-row">
          <div class="form-meta"><span class="form-label">乐曲难度</span></div>
          ${this.segHtml('ctxScoreDiffSeg', ['EASY', 'NORMAL', 'HARD', 'EXPERT'], st.score_difficulty)}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxScoreSm">选曲方式</label></div>
          ${this.selectHtml('ctxScoreSm', opts.song_modes, st.score_song_mode, 'select-control w-160')}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxScoreSongs">指定曲名 / 歌单</label></div>
          <input type="text" id="ctxScoreSongs" class="input-control w-220" placeholder="单曲或逗号歌单" value="${this.esc(st.score_song_list)}" />
        </div>`;
    } else if (key === 'ap_s') {
      html = `
        <div class="tip-callout">自动扫描个人演出列表的 AP 彩虹圆点与 S/S+ 评级，缺项自动补打、已达标自动跳过（默认 0 体力且绝不消耗钻石）。</div>
        <div class="section-divider"><span>补打目标与筛选</span></div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxApsTarget">补打目标</label></div>
          ${this.selectHtml('ctxApsTarget', opts.aps_targets, st.aps_target)}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxApsDiff">目标难度</label></div>
          ${this.selectHtml('ctxApsDiff', opts.aps_difficulties, st.aps_difficulty)}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxApsFilter">游戏内筛选加速</label><span class="form-hint">使用「未达成AP / 未获得S」过滤，结束自动还原</span></div>
          <input type="checkbox" id="ctxApsFilter" class="switch-input" ${st.aps_use_filter ? 'checked' : ''} />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxApsRetries">单曲最多尝试次数</label><span class="form-hint">默认 2；超过仍未达标则跳过</span></div>
          <input type="number" min="1" id="ctxApsRetries" class="input-control w-100" value="${this.esc(st.aps_retries)}" />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxApsLb">单局演出能量消耗</label><span class="form-hint">默认 0（补 AP/S 不扣体力）</span></div>
          ${this.selectHtml('ctxApsLb', ['0', '保持游戏设置', '自动（按持有能量）', '1', '2', '3', '5', '10'], st.aps_lb_cost, 'select-control w-160')}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxApsMax">最多补打局数</label><span class="form-hint">0 = 扫完全部未达标曲目</span></div>
          <input type="number" min="0" id="ctxApsMax" class="input-control w-100" value="${this.esc(st.aps_max_plays)}" />
        </div>

        <div class="section-divider"><span>打歌与谱面设置</span></div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxApsPm">执行方式</label><span class="form-hint">补 AP 推荐看谱打歌或实时视觉（AUTO 不计 AP）</span></div>
          ${this.selectHtml('ctxApsPm', opts.play_methods, st.aps_play_method)}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxNoteSpeed">游戏流速 note_speed</label></div>
          <input type="text" id="ctxNoteSpeed" class="input-control w-100" value="${this.esc(cfg.note_speed)}" />
        </div>
        ${this.chartOffsetRowHtml()}
        ${this.chartHumanizeRowsHtml('aps')}
        ${this.chartSyncRowHtml()}`;
    } else if (key === 'high_low') {
      html = `
        <div class="tip-callout">开启「自动寻路」会自动打开地图前往「电玩巨蛋城 → 强欲之牌」并进入开打；支持 MuMu 与 Steam PC。</div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxHlNav">自动寻路</label><span class="form-hint">不在界面时自动前往并进入猜高低</span></div>
          <input type="checkbox" id="ctxHlNav" class="switch-input" ${st.high_low_auto_nav ? 'checked' : ''} />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxHlStrat">策略模式</label></div>
          ${this.selectHtml('ctxHlStrat', opts.hl_strategies, st.high_low_strategy)}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxHlCoins">今日代币上限</label><span class="form-hint">默认 20000；达到上限自动停止</span></div>
          <input type="number" min="0" id="ctxHlCoins" class="input-control w-120" value="${this.esc(st.high_low_max_coins)}" />
        </div>
        <div class="form-row" style="margin-top:10px;">
          <button type="button" class="btn-soft" id="ctxHlNative">打开原版独立窗口（仅 Steam PC）</button>
        </div>`;
    } else if (key === 'fishing') {
      html = `
        <div class="tip-callout">开启「自动寻路」会自动打开地图前往「汽水泡泡海湾 → 菈米的冰天雪堡」开钓；建议使用 MuMu IPC 或 Steam PC。</div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxFishNav">自动寻路</label><span class="form-hint">不在界面时自动前往雪堡钓场</span></div>
          <input type="checkbox" id="ctxFishNav" class="switch-input" ${st.fishing_auto_nav ? 'checked' : ''} />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxFishCatches">目标钓获数量</label><span class="form-hint">0 = 不限</span></div>
          <input type="number" min="0" id="ctxFishCatches" class="input-control w-100" value="${this.esc(st.fishing_target_catches)}" />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxFishStreak">目标连续成功数</label><span class="form-hint">0 = 不限</span></div>
          <input type="number" min="0" id="ctxFishStreak" class="input-control w-100" value="${this.esc(st.fishing_target_streak)}" />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxFishSec">最长运行时长（秒）</label><span class="form-hint">0 = 不限</span></div>
          <input type="number" min="0" id="ctxFishSec" class="input-control w-100" value="${this.esc(st.fishing_max_seconds)}" />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxFishLead">刹车提前量 lead（秒）</label><span class="form-hint">默认 0.20</span></div>
          <input type="text" id="ctxFishLead" class="input-control w-100" value="${this.esc(st.fishing_lead)}" />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxFishFps">识别帧率 (fps)</label><span class="form-hint">默认 40</span></div>
          <input type="number" min="1" id="ctxFishFps" class="input-control w-100" value="${this.esc(st.fishing_fps)}" />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxFishLang">游戏界面语言</label></div>
          ${this.selectHtml('ctxFishLang', opts.fishing_languages, st.fishing_language, 'select-control w-120')}
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxFishOnce">单次模式</label><span class="form-hint">只钓一轮后立即停止</span></div>
          <input type="checkbox" id="ctxFishOnce" class="switch-input" ${st.fishing_once ? 'checked' : ''} />
        </div>
        <div class="form-row" style="margin-top:10px;">
          <button type="button" class="btn-soft" id="ctxFishNative">打开原版独立窗口（仅 Steam PC）</button>
        </div>`;
    } else if (key === 'standalone_play') {
      const hk = cfg.stop_hotkey && cfg.stop_hotkey !== 'none' ? cfg.stop_hotkey : '停止按钮';
      const methods = opts.standalone_methods || ['看谱打歌（推荐）', '实时视觉'];
      const diffs = opts.standalone_difficulties || ['自动识别', 'EXPERT', 'HARD', 'NORMAL', 'EASY'];
      html = `
        <div class="tip-callout">不会点击任何菜单，请在游戏内自行选模式 / 选歌开始（适配分数/技术/错漏/生存比拼、练习与多人房），按 <strong>${this.esc(hk)}</strong> 随时停止。</div>
        <div class="section-divider"><span>打歌引擎与曲目</span></div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxStandaloneMethod">打歌方式</label><span class="form-hint">看谱模式未命中或无谱时自动回退实时视觉</span></div>
          ${this.selectHtml('ctxStandaloneMethod', methods, st.standalone_play_method || '看谱打歌（推荐）', 'select-control w-160')}
        </div>
        <div class="form-row form-row-stack">
          <div class="form-meta"><label class="form-label" for="ctxStandaloneSong">指定曲目（留空=自动识曲）</label><span class="form-hint">支持关键字搜索本地曲库（中/英/日或 music_id），留空将在开歌前自动 OCR 识曲</span></div>
          <div class="song-picker-wrap">
            <div class="song-picker-row">
              <input type="text" id="ctxStandaloneSong" class="input-control song-picker-input" autocomplete="off" placeholder="留空 = 自动识曲；或输入曲名 / m0187 搜索" value="${this.esc(st.standalone_song || '')}" />
              <button type="button" class="btn-soft btn-xs" id="btnStandaloneSongClear" title="清空并切换回自动识曲">自动识曲</button>
            </div>
            <div class="song-picker-drop" id="ctxStandaloneSongDrop" hidden></div>
          </div>
        </div>
        <div class="form-row">
          <div class="form-meta"><span class="form-label">目标难度</span><span class="form-hint">指定难度优先；选「自动识别」则从画面提取</span></div>
          ${this.segHtml('ctxStandaloneDiffSeg', diffs, st.standalone_difficulty || 'EXPERT')}
        </div>
        <div class="section-divider"><span>待命与精调</span></div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxStandaloneLoop">连续待命（打完一局自动等下一局）</label><span class="form-hint">未固定曲目时每局自动清空缓存重新识曲</span></div>
          <input type="checkbox" id="ctxStandaloneLoop" class="switch-input" ${st.standalone_loop !== false ? 'checked' : ''} />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxStandaloneNoLife">无血条守卫（适配技术/生存/多人等特殊模式）</label><span class="form-hint">关闭 No Life 提前停手并兼容非标准血条界面</span></div>
          <input type="checkbox" id="ctxStandaloneNoLife" class="switch-input" ${st.standalone_no_life_guard !== false ? 'checked' : ''} />
        </div>
        <div class="form-row">
          <div class="form-meta"><label class="form-label" for="ctxNoteSpeed">游戏流速 note_speed</label><span class="form-hint">须与游戏内音符流速一致（如 10.0）</span></div>
          <input type="text" id="ctxNoteSpeed" class="input-control w-100" value="${this.esc(cfg.note_speed)}" />
        </div>
        ${this.chartOffsetRowHtml()}
        ${this.chartHumanizeRowsHtml('standalone')}
        ${this.chartSyncRowHtml()}
        <div class="standalone-cta-bar">
          <button type="button" class="btn-primary-cta" id="ctxStandaloneStart"${this.data.running ? ' disabled' : ''}>
            <span class="cta-spark" aria-hidden="true">♪</span>
            <span>启动独立打歌</span>
          </button>
        </div>`;
    }

    body.innerHTML = `<div class="${animate ? 'ctx-anim' : ''}">${html}</div>`;
    body.scrollTop = 0;
    this.bindContextEvents(key);
    if (key === 'daily') this.refreshDailyPreviewText();
  },

  refreshDailyPreviewText() {
    const el = document.getElementById('dailyQueuePreview');
    if (!el) return;
    const st = this.data.gui_state;
    const steps = (st.task_order || []).filter((k) => !!st[`queue_${k}`]).map((k) => this.taskTitle(k));
    const jobsOn = Object.values(st.daily_jobs || {}).filter(Boolean).length;
    el.innerHTML = `
      <div>连续队列：<strong>${this.esc(steps.length ? steps.join(' → ') : '未勾选任何步骤')}</strong></div>
      <div>日常启用：${jobsOn}/${this.data.options.daily_jobs.length} 项 · 商店免费礼包严格校验 0 钻石</div>`;
  },

  bindContextEvents(key) {
    const st = this.data.gui_state;
    const cfg = this.data.config;
    const bindVal = (id, targetObj, field, isCheck = false) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.addEventListener(isCheck ? 'change' : 'input', () => {
        targetObj[field] = isCheck ? el.checked : el.value;
        this.scheduleSave();
      });
      if (!isCheck && el.tagName === 'SELECT') {
        el.addEventListener('change', () => {
          targetObj[field] = el.value;
          this.scheduleSave();
        });
      }
    };
    const bindSeg = (id, targetObj, field) => {
      const wrap = document.getElementById(id);
      if (!wrap) return;
      wrap.querySelectorAll('.seg-option').forEach((btn) => {
        btn.addEventListener('click', () => {
          wrap.querySelectorAll('.seg-option').forEach((b) => b.classList.remove('is-active'));
          btn.classList.add('is-active');
          targetObj[field] = btn.dataset.val;
          this.scheduleSave();
        });
      });
    };

    const btnSync = document.getElementById('btnChartSync');
    if (btnSync) {
      btnSync.addEventListener('click', async () => {
        const res = await this.api().toggle_chart_sync();
        if (res && res.ok) {
          this.data.chart_syncing = !!res.syncing;
          this.data.chart_status_text = res.status;
          btnSync.textContent = res.syncing ? '取消同步' : '同步全部谱面';
          const lbl = document.getElementById('lblChartStatus');
          if (lbl) lbl.textContent = res.status;
        }
      });
    }
    bindVal('ctxNoteSpeed', cfg, 'note_speed');
    const inpChartOff = document.getElementById('ctxChartOffset');
    if (inpChartOff) {
      const syncChartOff = (rawVal) => {
        cfg.chart_offset_ms = String(rawVal);
        st.standalone_offset_ms = String(rawVal);
        this.scheduleSave();
      };
      inpChartOff.addEventListener('input', () => syncChartOff(inpChartOff.value));
      const stepChartOff = (delta) => {
        const cur = Number.parseFloat(inpChartOff.value);
        const rawNext = Math.round(((Number.isFinite(cur) ? cur : 0) + delta) * 10) / 10;
        const clamped = Math.max(-200, Math.min(200, rawNext));
        const valStr = String(Object.is(clamped, -0) ? 0 : clamped);
        inpChartOff.value = valStr;
        syncChartOff(valStr);
      };
      document.getElementById('btnChartOffMinus')?.addEventListener('click', () => stepChartOff(-0.5));
      document.getElementById('btnChartOffPlus')?.addEventListener('click', () => stepChartOff(0.5));
    }
    const chkHum = document.getElementById('ctxHumanizeEnabled');
    const humPrefix = this.humanizePrefixForTask(key);
    if (chkHum && humPrefix) {
      const detailRow = document.getElementById('ctxHumanizeDetailRow');
      chkHum.addEventListener('change', () => {
        const on = chkHum.checked;
        st[`${humPrefix}_humanize_enabled`] = on;
        if (detailRow) {
          detailRow.hidden = !on;
          detailRow.style.display = on ? '' : 'none';
        }
        this.scheduleSave();
      });
      bindVal('ctxHumanizeCount', st, `${humPrefix}_humanize_count`);
      bindVal('ctxHumanizeMin', st, `${humPrefix}_humanize_min_ms`);
      bindVal('ctxHumanizeMax', st, `${humPrefix}_humanize_max_ms`);
    }

    if (key === 'start') {
      const selB = document.getElementById('ctxBackend');
      if (selB) {
        selB.addEventListener('change', () => this.onBackendChanged(selB.value));
      }
      bindVal('ctxPackage', cfg, 'package');
      bindVal('ctxInstance', cfg, 'instance');
      bindVal('ctxLang', cfg, 'lang_model');
      document.getElementById('ctxTestConn')?.addEventListener('click', () => this.runConnectionPreview());
      document.getElementById('ctxGoSettings')?.addEventListener('click', () => this.switchPage('settings'));
    } else if (key === 'daily') {
      document.querySelectorAll('.daily-job-chk').forEach((chk) => {
        chk.addEventListener('change', () => {
          st.daily_jobs[chk.dataset.job] = chk.checked;
          this.refreshDailyPreviewText();
          this.scheduleSave();
        });
      });
      document.getElementById('btnDailyRec')?.addEventListener('click', () => {
        this.data.options.daily_jobs.forEach((j) => { st.daily_jobs[j.key] = !!j.default; });
        this.renderContextPanel(false);
        this.scheduleSave();
      });
      document.getElementById('btnDailyAll')?.addEventListener('click', () => {
        this.data.options.daily_jobs.forEach((j) => { st.daily_jobs[j.key] = true; });
        this.renderContextPanel(false);
        this.scheduleSave();
      });
      document.getElementById('btnDailyNone')?.addEventListener('click', () => {
        this.data.options.daily_jobs.forEach((j) => { st.daily_jobs[j.key] = false; });
        this.renderContextPanel(false);
        this.scheduleSave();
      });
    } else if (key === 'clear_solo' || key === 'clear_multi_grade' || key === 'clear_multi_party') {
      const p = key === 'clear_solo' ? 'solo' : key === 'clear_multi_grade' ? 'grade' : 'party';
      bindVal('ctxRefill', st, `${p}_lb_refill`, true);
      bindVal('ctxRefillLimit', st, `${p}_refill_limit`);
      bindVal('ctxLbCost', st, `${p}_lb_cost`);
      bindVal('ctxMaxPlays', st, `${p}_max_plays`);
      bindVal('ctxTargetPt', st, `${p}_target_event_pt`);
      bindVal('ctxTargetBadges', st, `${p}_target_event_badges`);
      bindVal('ctxPlayMethod', st, `${p}_play_method`);
      bindSeg('ctxDiffSeg', st, `${p}_difficulty`);
      bindVal('ctxPickup', st, `${p}_multi_pickup`, true);
      bindVal('ctxReselect', st, `${p}_multi_reselect_leader`, true);
      bindVal('ctxSongMode', st, `${p}_song_mode`);
      bindVal('ctxSongList', st, `${p}_song_list`);
    } else if (key === 'score') {
      bindVal('ctxTargetScore', cfg, 'target_score');
      bindVal('ctxScoreLb', st, 'score_lb_cost');
      bindVal('ctxScoreMax', st, 'score_max_plays');
      bindVal('ctxScorePm', st, 'score_play_method');
      bindSeg('ctxScoreDiffSeg', st, 'score_difficulty');
      bindVal('ctxScoreSm', st, 'score_song_mode');
      bindVal('ctxScoreSongs', st, 'score_song_list');
    } else if (key === 'ap_s') {
      bindVal('ctxApsTarget', st, 'aps_target');
      bindVal('ctxApsDiff', st, 'aps_difficulty');
      bindVal('ctxApsFilter', st, 'aps_use_filter', true);
      bindVal('ctxApsRetries', st, 'aps_retries');
      bindVal('ctxApsLb', st, 'aps_lb_cost');
      bindVal('ctxApsMax', st, 'aps_max_plays');
      bindVal('ctxApsPm', st, 'aps_play_method');
    } else if (key === 'high_low') {
      bindVal('ctxHlNav', st, 'high_low_auto_nav', true);
      bindVal('ctxHlStrat', st, 'high_low_strategy');
      bindVal('ctxHlCoins', st, 'high_low_max_coins');
      document.getElementById('ctxHlNative')?.addEventListener('click', async () => {
        const res = await this.api().launch_minigame_ui('high_low');
        if (!res.ok) this.toast(res.error || '打开失败', 'err');
      });
    } else if (key === 'fishing') {
      bindVal('ctxFishNav', st, 'fishing_auto_nav', true);
      bindVal('ctxFishCatches', st, 'fishing_target_catches');
      bindVal('ctxFishStreak', st, 'fishing_target_streak');
      bindVal('ctxFishSec', st, 'fishing_max_seconds');
      bindVal('ctxFishLead', st, 'fishing_lead');
      bindVal('ctxFishFps', st, 'fishing_fps');
      bindVal('ctxFishLang', st, 'fishing_language');
      bindVal('ctxFishOnce', st, 'fishing_once', true);
      document.getElementById('ctxFishNative')?.addEventListener('click', async () => {
        const res = await this.api().launch_minigame_ui('fishing');
        if (!res.ok) this.toast(res.error || '打开失败', 'err');
      });
    } else if (key === 'standalone_play') {
      bindVal('ctxStandaloneMethod', st, 'standalone_play_method');
      bindSeg('ctxStandaloneDiffSeg', st, 'standalone_difficulty');
      bindVal('ctxStandaloneLoop', st, 'standalone_loop', true);
      bindVal('ctxStandaloneNoLife', st, 'standalone_no_life_guard', true);

      const inpSong = document.getElementById('ctxStandaloneSong');
      const drop = document.getElementById('ctxStandaloneSongDrop');
      const ensureSongs = async () => {
        if (this.chartSongs !== null) return this.chartSongs;
        try {
          const res = await this.api().get_chart_songs('');
          this.chartSongs = res && res.ok && Array.isArray(res.songs) ? res.songs : [];
        } catch (_e) {
          this.chartSongs = [];
        }
        return this.chartSongs;
      };
      const renderSongDrop = async (showAll = false) => {
        if (!inpSong || !drop) return;
        const songs = await ensureSongs();
        const q = inpSong.value.trim().toLowerCase();
        if (!songs.length) {
          drop.innerHTML = '<div class="song-picker-empty">本地暂无 song_index.json（可先点「同步全部谱面」或留空自动识曲）</div>';
          drop.hidden = !showAll && !q;
          return;
        }
        const matched = q
          ? songs.filter((s) => `${s.music_id} ${s.chs} ${s.eng} ${s.jpn}`.toLowerCase().includes(q))
          : songs;
        const sliced = matched.slice(0, 30);
        if (!sliced.length) {
          drop.innerHTML = '<div class="song-picker-empty">未找到匹配曲目（也可直接输入曲名或留空自动识曲）</div>';
          drop.hidden = false;
          return;
        }
        drop.innerHTML = sliced
          .map(
            (s) => `
              <button type="button" class="song-picker-item" data-val="${this.esc(s.label)}">
                <span class="song-picker-title">${this.esc(s.primary)}</span>
                <span class="song-picker-meta">${this.esc(s.music_id)}${s.sub ? ' · ' + this.esc(s.sub) : ''}</span>
              </button>`
          )
          .join('');
        drop.hidden = false;
        drop.querySelectorAll('.song-picker-item').forEach((btn) => {
          btn.addEventListener('mousedown', (e) => {
            e.preventDefault();
            const val = btn.dataset.val || '';
            inpSong.value = val;
            st.standalone_song = val;
            drop.hidden = true;
            this.scheduleSave();
          });
        });
      };
      inpSong?.addEventListener('focus', () => renderSongDrop(true));
      inpSong?.addEventListener('input', () => {
        st.standalone_song = inpSong.value;
        this.scheduleSave();
        renderSongDrop(true);
      });
      inpSong?.addEventListener('blur', () => {
        setTimeout(() => { if (drop) drop.hidden = true; }, 140);
      });
      document.getElementById('btnStandaloneSongClear')?.addEventListener('click', () => {
        if (inpSong) inpSong.value = '';
        st.standalone_song = '';
        if (drop) drop.hidden = true;
        this.scheduleSave();
        this.toast('已清空曲目，切换为自动识曲', 'info', 1500);
      });

      document.getElementById('ctxStandaloneStart')?.addEventListener('click', async () => {
        const res = await this.api().run_single_task('standalone_play', this.payload());
        if (!res.ok) this.toast(res.error || '启动失败', 'err');
      });
    }
  },

  /* ==================== 日志流 ==================== */
  formatLogMsgHtml(msg) {
    const raw = String(msg ?? '');
    if (!raw.includes('\n')) {
      return this.esc(raw);
    }
    return raw
      .split(/\r?\n/)
      .map((line) => {
        const t = line.trim();
        if (/^[-=─━]{8,}$/.test(t)) {
          return '<span class="log-subline sub-sep"></span>';
        }
        let cls = 'log-subline';
        if (t.startsWith('❌') || t.startsWith('✖') || t.includes('[偏差]')) {
          cls += ' sub-err';
        } else if (t.startsWith('⚠') || t.startsWith('🛑')) {
          cls += ' sub-warn';
        } else if (t.startsWith('✅') || t.startsWith('✔')) {
          cls += ' sub-ok';
        } else if (/^[=─]{3,}.*[=─]{3,}$/.test(t) || /^【.+】$/.test(t)) {
          cls += ' sub-head';
        }
        return `<span class="${cls}">${this.esc(line)}</span>`;
      })
      .join('');
  },

  appendLogs(entries) {
    if (!entries || !entries.length) return;
    const vp = document.getElementById('logViewport');
    const frag = document.createDocumentFragment();
    for (const e of entries) {
      const text = String(e.msg ?? '');
      const multiline = text.includes('\n');
      const div = document.createElement('div');
      div.className = `log-line tag-${e.tag || 'info'}${multiline ? ' is-multiline' : ''}`;
      div.innerHTML = `<span class="log-ts">${this.esc(e.ts)}</span><span class="log-msg">${this.formatLogMsgHtml(text)}</span>`;
      frag.appendChild(div);
    }
    vp.appendChild(frag);
    while (vp.childElementCount > 2000) {
      vp.firstElementChild.remove();
    }
    if (this.stickLogBottom) {
      vp.scrollTop = vp.scrollHeight;
    } else {
      document.getElementById('btnLogBottom').hidden = false;
    }
  },

  startPolling() {
    const tick = async () => {
      try {
        const api = this.api();
        if (api && this.data) {
          const u = await api.poll_updates(this.lastLogSeq);
          if (u) {
            if (u.logs && u.logs.length) {
              this.appendLogs(u.logs);
            }
            this.lastLogSeq = u.last_seq ?? this.lastLogSeq;
            const runChanged = this.data.running !== !!u.running;
            this.data.running = !!u.running;
            this.data.status_text = u.status_text || '空闲就绪';
            this.data.config.stop_hotkey = u.stop_hotkey || this.data.config.stop_hotkey;
            this.updateRunningBadge(this.data.running, this.data.status_text);
            if (runChanged) {
              this.updateRunButton();
              if (!this.data.running && this.activePage === 'records') {
                this.refreshRecords();
              }
            }
            this.data.chart_syncing = !!u.chart_syncing;
            this.data.chart_status_text = u.chart_status_text;
            const btnSync = document.getElementById('btnChartSync');
            const lblSync = document.getElementById('lblChartStatus');
            if (btnSync) btnSync.textContent = u.chart_syncing ? '取消同步' : '同步全部谱面';
            if (lblSync) lblSync.textContent = u.chart_status_text || '';
          }
        }
      } catch (_e) {
        // ignore transient poll errors
      }
      setTimeout(tick, 180);
    };
    tick();
  },

  /* ==================== 演出记录 ==================== */
  async refreshRecords() {
    const res = await this.api().get_records();
    if (!res) return;
    document.getElementById('recTotal').textContent = res.total;
    document.getElementById('recFc').textContent = res.fc;
    document.getElementById('recAp').textContent = res.ap;
    const off = Number(res.learned_offset_ms || 0);
    document.getElementById('recOffset').textContent = `${off >= 0 ? '+' : ''}${off.toFixed(1)}ms`;
    this.allRecords = res.items || [];
    this.renderRecordsList();
  },

  renderRecordsList() {
    const q = (document.getElementById('inpRecordSearch').value || '').trim().toLowerCase();
    const list = document.getElementById('recordsList');
    const items = q
      ? this.allRecords.filter((r) => `${r.title} ${r.difficulty}`.toLowerCase().includes(q))
      : this.allRecords;
    if (!items.length) {
      list.innerHTML = `<div style="padding:36px;text-align:center;color:var(--text-muted);">暂无匹配的演出记录</div>`;
      return;
    }
    list.innerHTML = items
      .map((r) => {
        const badge = r.is_ap
          ? '<span class="result-badge ap">ALL PERFECT</span>'
          : r.is_fc
            ? '<span class="result-badge fc">FULL COMBO</span>'
            : '';
        const evBits = [];
        if (r.event_pt_gained != null || r.event_pt_total != null) {
          evBits.push(`Pt +${r.event_pt_gained ?? '?'}/${r.event_pt_total ?? '?'}`);
        }
        if (r.event_badges_gained != null || r.event_badges_held != null) {
          evBits.push(`徽章 +${r.event_badges_gained ?? '?'}/${r.event_badges_held ?? '?'}`);
        }
        return `
          <div class="record-row">
            <div class="record-main">
              <div class="record-title-line">
                <span>${this.esc(r.title)}</span>
                <span class="diff-tag ${this.esc(r.difficulty)}">${this.esc(r.difficulty)}</span>
                ${badge}
              </div>
              <div class="record-sub">${this.esc(r.summary)}${evBits.length ? ` · ${this.esc(evBits.join(' | '))}` : ''}</div>
            </div>
            <div class="record-right">
              <div>${this.esc(r.timestamp)}</div>
              <div>offset ${r.offset_ms >= 0 ? '+' : ''}${r.offset_ms.toFixed(1)}ms</div>
            </div>
          </div>`;
      })
      .join('');
  },

  /* ==================== 设置页与连接测试 ==================== */
  hydrateSettings() {
    const cfg = this.data.config;
    const opts = this.data.options;
    const fill = (id, vals, cur) => {
      const sel = document.getElementById(id);
      sel.innerHTML = vals.map((v) => `<option value="${this.esc(v)}"${v === cur ? ' selected' : ''}>${this.esc(v)}</option>`).join('');
    };
    fill('selSetBackend', opts.backends, cfg.backend_label);
    fill('selTouch', opts.touches, cfg.touch);
    fill('selPackage', opts.packages, cfg.package);
    fill('selLangModel', opts.lang_models, cfg.lang_model);
    fill('selNotifyChannel', opts.notify_channels, cfg.notify_channel);

    document.getElementById('inpMumuPath').value = cfg.mumu_path || '';
    document.getElementById('inpInstance').value = cfg.instance || '0';
    document.getElementById('inpWinTitle').value = cfg.win_title || 'hololive';
    document.getElementById('inpPcKeys').value = cfg.pc_keys || 'S,D,F,J,K,L';
    document.getElementById('inpNotifyTarget').value = cfg.notify_target || '';
    this.updateHotkeyBtn();
  },

  updateHotkeyBtn() {
    const btn = document.getElementById('btnHotkeyRecord');
    btn.classList.toggle('is-recording', this.recordingHotkey);
    if (this.recordingHotkey) {
      btn.textContent = '请按下快捷键 (Esc取消)';
    } else {
      const hk = this.data.config.stop_hotkey || 'none';
      btn.textContent = hk !== 'none' ? `${hk}（点击修改）` : '已关闭（点击录制）';
    }
  },

  async stopHotkeyRecord(saveKey = false, combo = null) {
    this.recordingHotkey = false;
    await this.api().set_hotkey_paused(false);
    if (saveKey && combo) {
      const res = await this.api().set_stop_hotkey(combo);
      if (res && res.ok) {
        this.data.config.stop_hotkey = res.stop_hotkey;
        this.toast(`全局停止快捷键已设为 ${res.stop_hotkey}`, 'ok');
      }
    }
    this.updateHotkeyBtn();
    this.updateRunButton();
  },

  onBackendChanged(newLabel) {
    this.data.config.backend_label = newLabel;
    document.getElementById('selTopBackend').value = newLabel;
    document.getElementById('selSetBackend').value = newLabel;
    const ctxB = document.getElementById('ctxBackend');
    if (ctxB) ctxB.value = newLabel;
    this.scheduleSave();
    this.toast(`已切换运行平台：${newLabel}`, 'info', 1700);
  },

  async runConnectionPreview() {
    const dlg = document.getElementById('dlgPreview');
    const meta = document.getElementById('previewMeta');
    const img = document.getElementById('previewImg');
    const spin = document.getElementById('previewSpinner');
    meta.textContent = '正在连接设备并截取画面...';
    img.hidden = true;
    spin.hidden = false;
    spin.textContent = '正在连接并抓帧...';
    dlg.showModal();
    const res = await this.api().test_connection_capture(this.payload());
    if (res && res.ok) {
      meta.textContent = `连接成功 · 分辨率 ${res.width}×${res.height} · 平台 ${res.backend}（已存至 debug/${res.saved_file}）`;
      img.src = res.image_data_url;
      img.hidden = false;
      spin.hidden = true;
    } else {
      meta.textContent = '连接或截图失败';
      spin.textContent = res?.error || '未知错误';
    }
  },

  /* ==================== 多配置方案弹窗 ==================== */
  renderProfileModal() {
    const list = document.getElementById('profileModalList');
    const curId = this.data.active_profile.id;
    list.innerHTML = this.data.profiles
      .map(
        (p) => `
        <div class="profile-item${p.id === curId ? ' is-current' : ''}">
          <div>
            <div class="profile-item-name">${this.esc(p.name)}${p.id === curId ? ' · 当前' : ''}</div>
          </div>
          <div class="profile-item-btns">
            ${p.id !== curId ? `<button type="button" class="btn-soft btn-xs" data-p-act="use" data-pid="${this.esc(p.id)}">切换</button>` : ''}
            <button type="button" class="btn-soft btn-xs" data-p-act="clone" data-pid="${this.esc(p.id)}" data-pname="${this.esc(p.name)}">复制</button>
            ${!p.is_default ? `<button type="button" class="btn-soft btn-xs btn-danger-ghost" data-p-act="del" data-pid="${this.esc(p.id)}">删除</button>` : ''}
          </div>
        </div>`
      )
      .join('');
    list.querySelectorAll('[data-p-act]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const act = btn.dataset.pAct;
        const pid = btn.dataset.pid;
        if (act === 'use') {
          await this.doSwitchProfile(pid);
          this.renderProfileModal();
        } else if (act === 'clone') {
          const res = await this.api().create_profile(`${btn.dataset.pname} 副本`, pid);
          if (res.ok) {
            this.data = res.bootstrap;
            this.hydrateTopbar();
            this.renderProfileModal();
            this.toast('已复制配置方案', 'ok');
          } else {
            this.toast(res.error || '复制失败', 'err');
          }
        } else if (act === 'del') {
          const res = await this.api().delete_profile(pid);
          if (res.ok) {
            this.data = res.bootstrap;
            this.applyFullBootstrap();
            this.renderProfileModal();
            this.toast('已删除配置方案', 'info');
          } else {
            this.toast(res.error || '删除失败', 'err');
          }
        }
      });
    });
  },

  async doSwitchProfile(idOrName) {
    const res = await this.api().switch_profile(idOrName, this.payload());
    if (res && res.ok) {
      this.data = res.bootstrap;
      this.applyFullBootstrap();
      this.toast(`已切换配置方案：${this.data.active_profile.name}`, 'ok');
    } else {
      this.toast(res?.error || '切换失败', 'err');
      this.hydrateTopbar();
    }
  },

  applyFullBootstrap() {
    this.hydrateTopbar();
    this.renderTaskList();
    this.renderContextPanel(false);
    this.hydrateSettings();
    this.updateRunButton();
  },

  /* ==================== 自动调面板（120fps HiDPI HTML5 Canvas） ==================== */
  async refreshBoardState() {
    const st = await this.api().get_board_state();
    this.applyBoardState(st);
  },

  applyBoardState(st) {
    if (!st) return;
    this.board.state = st;
    document.getElementById('boardMemberCount').textContent = `${st.members.length} 人`;
    document.getElementById('chkBoardFast').checked = !!st.options.fast_path;
    document.getElementById('chkBoardConnect').checked = !!st.options.connect;
    document.getElementById('chkBoardSkip').checked = !!st.options.skip_matched;
    document.getElementById('chkBoardReconcile').checked = !!st.options.reconcile;
    document.getElementById('chkBoardDryRun').checked = !!st.options.dry_run;

    const sel = document.getElementById('selBoardMember');
    if (!st.members.length) {
      sel.innerHTML = '<option value="">尚未导入成员</option>';
    } else {
      sel.innerHTML = st.members
        .map(
          (m) =>
            `<option value="${m.index}"${m.index === st.selected_idx ? ' selected' : ''}>${m.index + 1}/${st.members.length} ${this.esc(m.member)} (解${m.unlock_count}/重${m.reset_count})</option>`
        )
        .join('');
    }

    const matBox = document.getElementById('boardMaterials');
    if (st.materials_lines && st.materials_lines.length) {
      matBox.hidden = false;
      matBox.innerHTML = st.materials_lines.map((l) => `<div>${this.esc(l)}</div>`).join('');
    } else {
      matBox.hidden = true;
    }

    const empty = document.getElementById('boardEmpty');
    empty.hidden = !!st.active;
    this.renderBoardSummary();
    requestAnimationFrame(() => this.drawBoardCanvas());
  },

  renderBoardSummary() {
    const st = this.board.state;
    const pre = document.getElementById('boardSummaryPre');
    if (!st || !st.members.length) {
      pre.textContent = '尚未导入任何成员面板方案。';
      return;
    }
    const lines = st.members.map((m) => {
      const pts = m.points_remaining != null ? ` | 余点 ${m.points_remaining}` : '';
      return `[${m.index + 1}] ${m.member}  —  解锁 ${m.unlock_count} 格 (${m.unlock_clicks} 次点击) · 重置 ${m.reset_count} 格 (${m.reset_clicks} 次点击) · 连结卡 ${m.connect_count} 张${pts}`;
    });
    if (st.materials_lines?.length) {
      lines.push('', '--- 所需素材汇总 ---', ...st.materials_lines);
    }
    pre.textContent = lines.join('\n');
  },

  drawBoardCanvas() {
    const canvas = document.getElementById('boardCanvas');
    if (!canvas) return;
    const wrap = document.getElementById('boardCanvasWrap');
    const rect = canvas.getBoundingClientRect();
    const cw = Math.max(240, rect.width || wrap.clientWidth);
    const ch = Math.max(200, rect.height || (wrap.clientHeight - 36));
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const active = this.board.state && this.board.state.active;
    this.board.nodeScreenPos = [];
    if (!active || !active.nodes.length) return;

    let minC = 0, maxC = 0, minR = 0, maxR = 0;
    for (const n of active.nodes) {
      if (n.c < minC) minC = n.c;
      if (n.c > maxC) maxC = n.c;
      if (n.r < minR) minR = n.r;
      if (n.r > maxR) maxR = n.r;
    }
    const spanC = Math.max(12, maxC - minC + 2);
    const spanR = Math.max(10, maxR - minR + 2);
    const baseStep = Math.min((cw - 64) / spanC, (ch - 64) / spanR);
    const step = baseStep * this.board.zoom;
    const midC = (minC + maxC) / 2;
    const midR = (minR + maxR) / 2;
    const ox = cw / 2 + this.board.panX;
    const oy = ch / 2 + this.board.panY;

    const toXY = (c, r) => [ox + (c - midC) * step, oy + (r - midR) * step];
    const nodeMap = new Map();
    for (const n of active.nodes) nodeMap.set(`${n.c},${n.r}`, n);

    // 1. 柔和网格连线
    ctx.lineWidth = Math.max(1.2, step * 0.08);
    ctx.strokeStyle = 'rgba(148, 178, 212, 0.42)';
    ctx.beginPath();
    for (const n of active.nodes) {
      const [x1, y1] = toXY(n.c, n.r);
      for (const [dc, dr] of [[1, 0], [0, 1]]) {
        const nb = nodeMap.get(`${n.c + dc},${n.r + dr}`);
        if (nb) {
          const [x2, y2] = toXY(nb.c, nb.r);
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
        }
      }
    }
    ctx.stroke();

    // 2. 节点绘制
    const armFill = {
      red: '#F43F5E',
      green: '#10B981',
      blue: '#0EA5E9',
      yellow: '#F59E0B',
      origin: '#6366F1',
    };
    const rad = Math.max(5.5, Math.min(18, step * 0.34));
    for (const n of active.nodes) {
      const [x, y] = toXY(n.c, n.r);
      this.board.nodeScreenPos.push({ n, x, y, rad });

      const isHovered = this.board.hoverCell && this.board.hoverCell.c === n.c && this.board.hoverCell.r === n.r;
      if (isHovered) {
        ctx.beginPath();
        ctx.arc(x, y, rad + 6, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(28, 200, 255, 0.22)';
        ctx.fill();
      }

      // 节点外环（解锁/重置/末端/连结槽）
      if (n.state === 'unlock') {
        ctx.beginPath();
        ctx.arc(x, y, rad + 3, 0, Math.PI * 2);
        ctx.strokeStyle = '#10B981';
        ctx.lineWidth = 2.4;
        ctx.stroke();
      } else if (n.state === 'reset') {
        ctx.beginPath();
        ctx.arc(x, y, rad + 3, 0, Math.PI * 2);
        ctx.strokeStyle = '#EF4444';
        ctx.lineWidth = 2.4;
        ctx.stroke();
      }

      if (n.is_tip) {
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(x, y, rad + 5.5, 0, Math.PI * 2);
        ctx.strokeStyle = '#F59E0B';
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.restore();
      }

      // 主圆心
      ctx.beginPath();
      if (n.is_socket) {
        // 菱形连结槽
        const s = rad * 1.18;
        ctx.moveTo(x, y - s);
        ctx.lineTo(x + s, y);
        ctx.lineTo(x, y + s);
        ctx.lineTo(x - s, y);
        ctx.closePath();
      } else {
        ctx.arc(x, y, rad, 0, Math.PI * 2);
      }

      if (n.state === 'locked') {
        ctx.fillStyle = '#CBD5E1';
      } else {
        ctx.fillStyle = armFill[n.arm] || '#38BDF8';
      }
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#FFFFFF';
      ctx.stroke();

      if (n.state === 'reset') {
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 1.8;
        const k = rad * 0.42;
        ctx.beginPath();
        ctx.moveTo(x - k, y - k);
        ctx.lineTo(x + k, y + k);
        ctx.moveTo(x + k, y - k);
        ctx.lineTo(x - k, y + k);
        ctx.stroke();
      } else if (n.connect_card) {
        ctx.fillStyle = '#FFFFFF';
        ctx.font = `700 ${Math.max(9, Math.round(rad * 0.95))}px sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('◆', x, y + 0.5);
      }
    }
  },

  hitTestBoard(mx, my) {
    let best = null;
    let bestD2 = Infinity;
    for (const item of this.board.nodeScreenPos) {
      const dx = mx - item.x;
      const dy = my - item.y;
      const hitR = Math.max(item.rad + 4, 10);
      const d2 = dx * dx + dy * dy;
      if (d2 <= hitR * hitR && d2 < bestD2) {
        bestD2 = d2;
        best = item.n;
      }
    }
    return best;
  },

  /* ==================== 静态事件绑定 ==================== */
  bindStaticEvents() {
    // 顶部主导航
    document.querySelectorAll('.nav-tab').forEach((btn) => {
      btn.addEventListener('click', () => this.switchPage(btn.dataset.page));
    });
    window.addEventListener('resize', () => {
      this.moveNavIndicator(document.querySelector('.nav-tab.is-active'));
      if (this.activePage === 'board') this.drawBoardCanvas();
    });

    // 配置方案 & 顶栏平台切换
    document.getElementById('selProfile').addEventListener('change', (e) => this.doSwitchProfile(e.target.value));
    document.getElementById('btnProfileMgr').addEventListener('click', () => {
      this.renderProfileModal();
      document.getElementById('dlgProfiles').showModal();
    });
    document.getElementById('selTopBackend').addEventListener('change', (e) => this.onBackendChanged(e.target.value));
    document.getElementById('selSetBackend').addEventListener('change', (e) => this.onBackendChanged(e.target.value));

    // 任务队列快捷操作
    document.getElementById('btnStandalonePlay')?.addEventListener('click', () => {
      if (this.data.selected_task !== 'standalone_play') {
        this.data.selected_task = 'standalone_play';
        this.renderTaskList();
        this.renderContextPanel(true);
        this.updateRunButton();
        this.scheduleSave();
      }
    });
    document.getElementById('btnQueueRec').addEventListener('click', () => {
      const rec = { start: true, daily: true, clear_solo: true };
      this.data.options.tasks.forEach((t) => { this.data.gui_state[`queue_${t.key}`] = !!rec[t.key]; });
      this.renderTaskList();
      this.updateRunButton();
      this.refreshDailyPreviewText();
      this.scheduleSave();
      this.toast('已勾选推荐日常队列', 'info', 1600);
    });
    document.getElementById('btnQueueAll').addEventListener('click', () => {
      this.data.options.tasks.forEach((t) => { this.data.gui_state[`queue_${t.key}`] = true; });
      this.renderTaskList();
      this.updateRunButton();
      this.refreshDailyPreviewText();
      this.scheduleSave();
    });
    document.getElementById('btnQueueNone').addEventListener('click', () => {
      this.data.options.tasks.forEach((t) => { this.data.gui_state[`queue_${t.key}`] = false; });
      this.renderTaskList();
      this.updateRunButton();
      this.refreshDailyPreviewText();
      this.scheduleSave();
    });
    document.getElementById('selPostAction').addEventListener('change', (e) => {
      this.data.gui_state.post_action = e.target.value;
      this.scheduleSave();
    });

    // 启动 / 停止 / 单任务运行
    document.getElementById('btnMainRun').addEventListener('click', async () => {
      if (this.data.running) {
        await this.api().stop_current_task(false);
      } else {
        const res = await this.api().start_task_queue(this.payload());
        if (!res.ok) this.toast(res.error || '启动失败', 'err');
      }
    });
    document.getElementById('btnRunSingle').addEventListener('click', async () => {
      const res = await this.api().run_single_task(this.data.selected_task, this.payload());
      if (!res.ok) this.toast(res.error || '启动失败', 'err');
    });

    // 日志栏操作与智能滚底
    document.getElementById('chkDebugLog').addEventListener('change', (e) => {
      this.data.debug_log = e.target.checked;
      this.scheduleSave();
    });
    document.getElementById('btnOpenDebug').addEventListener('click', () => this.api().open_debug_folder());
    document.getElementById('btnCopyLog').addEventListener('click', async () => {
      const res = await this.api().copy_logs();
      if (res && res.ok) this.toast('✔ 日志已复制到剪贴板', 'ok');
    });
    document.getElementById('btnClearLog').addEventListener('click', async () => {
      await this.api().clear_logs();
      document.getElementById('logViewport').innerHTML = '';
    });
    const logVp = document.getElementById('logViewport');
    const btnBot = document.getElementById('btnLogBottom');
    logVp.addEventListener('scroll', () => {
      const atBottom = logVp.scrollHeight - logVp.scrollTop - logVp.clientHeight < 28;
      this.stickLogBottom = atBottom;
      if (atBottom) btnBot.hidden = true;
    });
    btnBot.addEventListener('click', () => {
      this.stickLogBottom = true;
      logVp.scrollTop = logVp.scrollHeight;
      btnBot.hidden = true;
    });

    // 演出记录页
    document.getElementById('btnRefreshRecords').addEventListener('click', () => {
      this.refreshRecords();
      this.toast('记录已刷新', 'info', 1400);
    });
    document.getElementById('inpRecordSearch').addEventListener('input', () => this.renderRecordsList());

    // 设置页绑定
    const cfg = () => this.data.config;
    const bindCfg = (id, field) => {
      const el = document.getElementById(id);
      el.addEventListener(el.tagName === 'SELECT' ? 'change' : 'input', () => {
        cfg()[field] = el.value;
        this.scheduleSave();
      });
    };
    bindCfg('inpMumuPath', 'mumu_path');
    bindCfg('inpInstance', 'instance');
    bindCfg('selTouch', 'touch');
    bindCfg('selPackage', 'package');
    bindCfg('selLangModel', 'lang_model');
    bindCfg('inpWinTitle', 'win_title');
    bindCfg('inpPcKeys', 'pc_keys');
    bindCfg('selNotifyChannel', 'notify_channel');
    bindCfg('inpNotifyTarget', 'notify_target');

    document.getElementById('btnBrowseMumu').addEventListener('click', async () => {
      const res = await this.api().browse_mumu_path();
      if (res && res.ok && res.path) {
        this.data.config.mumu_path = res.path;
        document.getElementById('inpMumuPath').value = res.path;
        this.scheduleSave();
      }
    });
    document.getElementById('btnDetectMumu').addEventListener('click', async () => {
      const res = await this.api().auto_detect_mumu();
      if (res && res.ok && res.path) {
        this.data.config.mumu_path = res.path;
        document.getElementById('inpMumuPath').value = res.path;
        this.scheduleSave();
        this.toast(`检测到 MuMu：${res.path}`, 'ok');
      }
    });
    document.getElementById('btnTestConn').addEventListener('click', () => this.runConnectionPreview());
    document.getElementById('btnNotifyTest').addEventListener('click', async () => {
      const res = await this.api().run_single_task('notify_test', this.payload());
      if (res.ok) {
        this.switchPage('daily');
      } else {
        this.toast(res.error || '发送失败', 'err');
      }
    });
    document.getElementById('btnSaveSettings').addEventListener('click', async () => {
      const res = await this.api().save_state(this.payload(), true);
      if (res && res.ok) this.toast('✔ 设置已保存', 'ok');
    });

    // 全局停止热键录制
    document.getElementById('btnHotkeyRecord').addEventListener('click', async () => {
      if (this.recordingHotkey) {
        await this.stopHotkeyRecord(false);
      } else {
        this.recordingHotkey = true;
        await this.api().set_hotkey_paused(true);
        this.updateHotkeyBtn();
      }
    });
    document.getElementById('btnHotkeyClear').addEventListener('click', () => this.stopHotkeyRecord(true, 'none'));
    window.addEventListener('keydown', (e) => {
      if (!this.recordingHotkey) return;
      e.preventDefault();
      e.stopPropagation();
      if (e.key === 'Escape') {
        this.stopHotkeyRecord(false);
        return;
      }
      if (['Control', 'Shift', 'Alt', 'Meta'].includes(e.key)) return;
      const parts = [];
      if (e.ctrlKey) parts.push('Ctrl');
      if (e.altKey) parts.push('Alt');
      if (e.shiftKey) parts.push('Shift');
      const k = e.key.length === 1 ? e.key.toUpperCase() : e.key;
      parts.push(k);
      this.stopHotkeyRecord(true, parts.join('+'));
    });

    // 配置方案弹窗新建 + 关闭按钮
    document.getElementById('btnCreateProfile').addEventListener('click', async () => {
      const inp = document.getElementById('inpNewProfile');
      const name = (inp.value || '').trim();
      if (!name) return;
      const res = await this.api().create_profile(name, null);
      if (res && res.ok) {
        inp.value = '';
        this.data = res.bootstrap;
        this.hydrateTopbar();
        this.renderProfileModal();
        this.toast(`已创建配置方案：${name}`, 'ok');
      } else {
        this.toast(res?.error || '创建失败', 'err');
      }
    });
    document.querySelectorAll('[data-close-dialog]').forEach((btn) => {
      btn.addEventListener('click', () => document.getElementById(btn.dataset.closeDialog)?.close());
    });

    // 自动调面板事件
    this.bindBoardEvents();
  },

  bindBoardEvents() {
    const syncOpt = async (patch) => {
      const st = await this.api().set_board_options(patch);
      this.applyBoardState(st);
    };
    document.getElementById('chkBoardFast').addEventListener('change', (e) => syncOpt({ fast_path: e.target.checked }));
    document.getElementById('chkBoardConnect').addEventListener('change', (e) => syncOpt({ connect: e.target.checked }));
    document.getElementById('chkBoardSkip').addEventListener('change', (e) => syncOpt({ skip_matched: e.target.checked }));
    document.getElementById('chkBoardReconcile').addEventListener('change', (e) => syncOpt({ reconcile: e.target.checked }));
    document.getElementById('chkBoardDryRun').addEventListener('change', (e) => syncOpt({ dry_run: e.target.checked }));

    document.getElementById('selBoardMember').addEventListener('change', (e) => {
      if (e.target.value !== '') syncOpt({ selected_idx: Number(e.target.value) });
    });
    document.getElementById('btnBoardPrev').addEventListener('click', () => {
      const st = this.board.state;
      if (!st || !st.members.length) return;
      syncOpt({ selected_idx: (st.selected_idx - 1 + st.members.length) % st.members.length });
    });
    document.getElementById('btnBoardNext').addEventListener('click', () => {
      const st = this.board.state;
      if (!st || !st.members.length) return;
      syncOpt({ selected_idx: (st.selected_idx + 1) % st.members.length });
    });

    document.getElementById('btnBoardCopyJs').addEventListener('click', async () => {
      const res = await this.api().board_copy_extractor_js();
      this.toast(res.message || '已复制网页提取脚本', 'ok', 3400);
    });
    document.getElementById('btnBoardPasteJson').addEventListener('click', async () => {
      const res = await this.api().board_paste_json();
      if (res.ok) {
        this.applyBoardState(res.board);
        this.toast(`✔ 已导入 ${res.count} 位成员方案`, 'ok');
      } else {
        this.toast(res.error || '导入失败', 'err', 3200);
      }
    });
    document.getElementById('btnBoardImportJson').addEventListener('click', async () => {
      const res = await this.api().board_import_json();
      if (res.ok) {
        this.applyBoardState(res.board);
        this.toast(`✔ 已导入 ${res.count} 位成员方案`, 'ok');
      } else if (!res.cancelled) {
        this.toast(res.error || '导入失败', 'err');
      }
    });
    document.getElementById('btnBoardExportJson').addEventListener('click', async () => {
      const res = await this.api().board_export_json();
      if (res.ok) this.toast(`✔ 已导出 ${res.count} 位成员方案`, 'ok');
      else if (!res.cancelled) this.toast(res.error || '导出失败', 'err');
    });
    document.getElementById('btnBoardImportImg').addEventListener('click', async () => {
      const res = await this.api().board_import_screenshots();
      if (res.ok) {
        this.applyBoardState(res.board);
        this.toast(`✔ 已解析 ${res.count} 张面板截图`, 'ok');
      } else if (!res.cancelled) {
        this.toast(res.error || '解析失败', 'err');
      }
    });
    document.getElementById('btnBoardPasteImg').addEventListener('click', async () => {
      const res = await this.api().board_paste_screenshot();
      if (res.ok) {
        this.applyBoardState(res.board);
        this.toast(`✔ 已解析截图：${res.member || '成员'}`, 'ok');
      } else {
        this.toast(res.error || '粘贴截图失败', 'err');
      }
    });
    document.getElementById('btnBoardSwapLr').addEventListener('click', async () => {
      const res = await this.api().board_swap_lr_colors();
      if (res.ok) this.applyBoardState(res.board);
    });
    document.getElementById('btnBoardClear').addEventListener('click', async () => {
      const res = await this.api().board_clear_plans();
      if (res.ok) {
        this.applyBoardState(res.board);
        this.toast('已清空面板方案', 'info');
      }
    });
    document.getElementById('btnBoardAudit').addEventListener('click', async () => {
      const res = await this.api().board_get_audit_report();
      if (res.ok) {
        document.getElementById('boardSummaryPre').textContent = res.text;
        this.setBoardSubView('summary');
      } else {
        this.toast(res.error || '暂无校对报告', 'info', 3000);
      }
    });
    document.getElementById('btnBoardApply').addEventListener('click', async () => {
      const ov = document.getElementById('inpBoardOverride').value || '';
      const res = await this.api().board_start_apply(this.payload(), ov);
      if (res.ok) {
        this.switchPage('daily');
        this.toast('已启动自动调面板', 'ok');
      } else {
        this.toast(res.error || '启动失败', 'err');
      }
    });

    // 画布 / 方案清单切换
    document.querySelectorAll('#boardViewSeg .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => this.setBoardSubView(btn.dataset.bview));
    });

    // 画布缩放、平移、点击编辑、悬停提示
    document.getElementById('btnBoardZoomIn').addEventListener('click', () => {
      this.board.zoom = Math.min(3.4, this.board.zoom * 1.22);
      this.drawBoardCanvas();
    });
    document.getElementById('btnBoardZoomOut').addEventListener('click', () => {
      this.board.zoom = Math.max(0.55, this.board.zoom / 1.22);
      this.drawBoardCanvas();
    });
    document.getElementById('btnBoardResetView').addEventListener('click', () => {
      this.board.zoom = 1;
      this.board.panX = 0;
      this.board.panY = 0;
      this.drawBoardCanvas();
    });

    const cv = document.getElementById('boardCanvas');
    cv.addEventListener('wheel', (e) => {
      e.preventDefault();
      const rect = cv.getBoundingClientRect();
      const mx = e.clientX - rect.left - rect.width / 2;
      const my = e.clientY - rect.top - rect.height / 2;
      const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
      const oldZ = this.board.zoom;
      const newZ = Math.max(0.55, Math.min(3.4, oldZ * factor));
      const ratio = newZ / oldZ;
      this.board.panX = mx - (mx - this.board.panX) * ratio;
      this.board.panY = my - (my - this.board.panY) * ratio;
      this.board.zoom = newZ;
      this.drawBoardCanvas();
    }, { passive: false });

    cv.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      this.board.dragging = true;
      this.board.dragMoved = false;
      this.board.dragStartX = e.clientX;
      this.board.dragStartY = e.clientY;
      this.board.dragOriginX = this.board.panX;
      this.board.dragOriginY = this.board.panY;
      cv.setPointerCapture(e.pointerId);
    });
    cv.addEventListener('pointermove', (e) => {
      const rect = cv.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      if (this.board.dragging) {
        const dx = e.clientX - this.board.dragStartX;
        const dy = e.clientY - this.board.dragStartY;
        if (dx * dx + dy * dy > 20) this.board.dragMoved = true;
        if (this.board.dragMoved) {
          this.board.panX = this.board.dragOriginX + dx;
          this.board.panY = this.board.dragOriginY + dy;
          this.drawBoardCanvas();
        }
        return;
      }
      const hit = this.hitTestBoard(mx, my);
      const prev = this.board.hoverCell;
      if ((hit && (!prev || prev.c !== hit.c || prev.r !== hit.r)) || (!hit && prev)) {
        this.board.hoverCell = hit;
        this.drawBoardCanvas();
        if (hit) {
          const stMap = { origin: '中心原点', unlock: '需解锁', reset: '需重置', kept: '保留已激活', locked: '未激活' };
          const cc = hit.connect_card ? ` · ◆连结卡：${hit.connect_card}` : '';
          const tag = hit.is_tip ? ' ⚡路径末端' : hit.is_root ? ' ✂重置根' : '';
          document.getElementById('boardStatusBar').textContent =
            `格 (${hit.c}, ${hit.r}) · ${stMap[hit.state] || hit.state}${tag}${cc} ｜ 左键编辑 · 右键清空 · 滚轮缩放 · 拖动平移`;
        }
      }
    });
    cv.addEventListener('pointerup', async (e) => {
      if (!this.board.dragging) return;
      const moved = this.board.dragMoved;
      this.board.dragging = false;
      this.board.dragMoved = false;
      if (moved) return;
      const rect = cv.getBoundingClientRect();
      const hit = this.hitTestBoard(e.clientX - rect.left, e.clientY - rect.top);
      if (hit && !(hit.c === 0 && hit.r === 0)) {
        const mode = document.getElementById('selBoardBrush').value;
        const res = await this.api().board_edit_cell(hit.c, hit.r, mode);
        if (res.ok) this.applyBoardState(res.board);
      }
    });
    cv.addEventListener('contextmenu', async (e) => {
      e.preventDefault();
      const rect = cv.getBoundingClientRect();
      const hit = this.hitTestBoard(e.clientX - rect.left, e.clientY - rect.top);
      if (hit && !(hit.c === 0 && hit.r === 0)) {
        const res = await this.api().board_edit_cell(hit.c, hit.r, 'locked');
        if (res.ok) this.applyBoardState(res.board);
      }
    });
  },

  setBoardSubView(view) {
    document.querySelectorAll('#boardViewSeg .seg-btn').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.bview === view);
    });
    document.getElementById('boardCanvasWrap').hidden = view !== 'canvas';
    document.getElementById('boardSummaryWrap').hidden = view !== 'summary';
    if (view === 'canvas') requestAnimationFrame(() => this.drawBoardCanvas());
  },
};

window.addEventListener('pywebviewready', () => App.init());
if (window.pywebview && window.pywebview.api) {
  App.init();
}
