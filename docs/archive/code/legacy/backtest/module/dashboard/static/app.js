(() => {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
  const PAGE_SIZE = 30;
  const DAILY_PAGE_SIZE = 25;
  const TRADE_PAGE_SIZE = 20;
  const state = {
    family: 'all', search: '', sort: 'sharpe', direction: 'desc', page: 1,
    listRequest: 0, detailRequest: 0, detailId: '', detail: null,
    year: 'all', month: '', dailyPage: 1, tradePage: 1, toastTimer: 0,
  };

  const familyNames = {
    all: '策略总览', basket: '题材组合回测', portfolio: '题材内选股',
    comparison: '题材与选股对比',
  };
  const metricNames = {
    sharpe: '夏普比率', annualized_return: '年化收益率', max_drawdown: '最大回撤',
    total_return: '累计收益率', trades: '交易数', win_rate: '胜率',
    invested_day_ratio: '投入日比例', trading_days: '交易日数',
    active_trade_days: '投入交易日', mean_trade_return: '平均单笔收益',
  };
  const tradeLabels = {
    signal_date: '信号日', entry_date: '入场日', exit_date: '离场日',
    date: '日期', theme: '题材', themes: '题材', code: '股票代码', codes: '股票代码',
    stock_code: '股票代码', stock_name: '股票名称', probability: '题材概率',
    theme_probability: '题材概率', stock_score: '个股得分', return: '收益率',
    net_return: '净收益率', net_return_pct: '净收益率', stop_loss: '止损',
    status: '状态', entry_open: '入场价', exit_close: '离场价',
    stock_count: '持仓数', holding_days: '持有日数', market_momentum_20: '大盘20日动量',
    market_breadth_20: '大盘20日宽度', theme_momentum_5: '题材5日动量',
    theme_breadth_20: '题材20日宽度',
  };

  function escapeHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, char => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    })[char]);
  }

  function number(value, digits = 2) {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed.toLocaleString('zh-CN', {
      minimumFractionDigits: digits, maximumFractionDigits: digits,
    }) : '—';
  }

  function percent(value, digits = 2) {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? `${(parsed * 100).toFixed(digits)}%` : '—';
  }

  function dateLabel(value, compact = false) {
    const str = String(value ?? '').replace(/\D/g, '');
    if (str.length < 8) return String(value ?? '');
    return compact ? `${str.slice(2, 4)}/${str.slice(4, 6)}/${str.slice(6, 8)}`
      : `${str.slice(0, 4)}-${str.slice(4, 6)}-${str.slice(6, 8)}`;
  }

  function showToast(message) {
    const toast = $('#toast');
    toast.textContent = message;
    toast.classList.add('visible');
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => toast.classList.remove('visible'), 2400);
  }

  async function api(path, options = {}) {
    const response = await fetch(path, { cache: 'no-store', ...options });
    let payload;
    try { payload = await response.json(); } catch { throw new Error('服务器返回了无法识别的数据。'); }
    if (!response.ok) throw new Error(payload?.error || `请求失败（${response.status}）`);
    return payload;
  }

  function metricClass(key, value) {
    if (value == null || !Number.isFinite(Number(value))) return 'muted-cell';
    if (key === 'max_drawdown' || key === 'annualized_return' || key === 'win_rate') {
      if (Number(value) < 0) return 'negative';
      if (Number(value) > 0) return 'positive';
    }
    return '';
  }

  function sortDirectionLabel() {
    return state.direction === 'desc' ? '从高到低' : '从低到高';
  }

  async function loadOverview() {
    const requestId = ++state.listRequest;
    const body = $('#strategy-rows');
    $('#overview-error').hidden = true;
    body.innerHTML = '<tr><td colspan="10" class="loading-cell"><span class="loader"></span>正在读取策略结果…</td></tr>';
    const params = new URLSearchParams({
      page: String(state.page), page_size: String(PAGE_SIZE), q: state.search,
      family: state.family, sort: state.sort, direction: state.direction,
    });
    try {
      const [result, summary] = await Promise.all([
        api(`/api/strategies?${params}`), api('/api/overview'),
      ]);
      if (requestId !== state.listRequest) return;
      renderOverview(result, summary);
    } catch (error) {
      if (requestId !== state.listRequest) return;
      body.innerHTML = '<tr><td colspan="10" class="empty-cell">无法加载策略列表</td></tr>';
      $('#overview-error').textContent = error.message;
      $('#overview-error').hidden = false;
      $('#result-count-label').textContent = '读取本地回测结果失败';
    }
  }

  function renderOverview(result, summary) {
    $('#stat-strategies').textContent = number(summary.strategies, 0);
    $('#stat-runs').textContent = number(summary.runs, 0);
    $('#stat-families').textContent = number(summary.families, 0);
    const firstYear = summary.start_date ? String(summary.start_date).slice(0, 4) : '';
    const lastYear = summary.end_date ? String(summary.end_date).slice(0, 4) : '';
    $('#stat-range').textContent = firstYear && lastYear
      ? (firstYear === lastYear ? firstYear : `${firstYear}—${lastYear}`) : '日期待确认';
    $('#nav-all-count').textContent = number(summary.strategies, 0);
    $('#nav-basket-count').textContent = number(summary.family_counts?.basket || 0, 0);
    $('#nav-portfolio-count').textContent = number(summary.family_counts?.portfolio || 0, 0);
    $('#nav-comparison-count').textContent = number(summary.family_counts?.comparison || 0, 0);
    $('#result-count-label').textContent = state.search
      ? `匹配 ${number(result.total, 0)} 个策略 · 当前按${sortLabel()}${sortDirectionLabel()}`
      : `${familyNames[state.family] || '策略'} · 共 ${number(result.total, 0)} 条 · 按${sortLabel()}${sortDirectionLabel()}`;
    $('#page-summary').textContent = result.total
      ? `显示 ${(result.page - 1) * result.page_size + 1}–${Math.min(result.page * result.page_size, result.total)} 条，共 ${number(result.total, 0)} 条`
      : '没有找到符合条件的策略';
    $('#page-number').textContent = `${result.page} / ${result.pages}`;
    $('#previous-page').disabled = result.page <= 1;
    $('#next-page').disabled = result.page >= result.pages;
    $('#sort-select').value = state.sort;
    $('#sort-direction').textContent = state.direction === 'desc' ? '↓' : '↑';
    $('#sort-direction').setAttribute('aria-label', `当前${sortDirectionLabel()}，切换排序方向`);
    $$('.side-link').forEach(button => button.classList.toggle('active', button.dataset.nav === state.family));

    const body = $('#strategy-rows');
    if (!result.items.length) {
      body.innerHTML = '<tr><td colspan="10" class="empty-cell">没有匹配结果。试试更短的关键词或切换策略类型。</td></tr>';
      return;
    }
    body.innerHTML = result.items.map(row => {
      const metrics = row.metrics || {};
      const target = `#/strategy/${encodeURIComponent(row.id)}`;
      const metricCell = (key, formatter, extra = '') => {
        const value = metrics[key];
        const label = value == null ? '未记录' : formatter(value);
        return `<td class="numeric-cell ${metricClass(key, value)} ${extra}">${escapeHtml(label)}</td>`;
      };
      return `<tr>
        <td><a class="strategy-name-link" href="${target}" title="打开策略详情"><span>${escapeHtml(row.name)}</span><span class="link-arrow" aria-hidden="true">↗</span></a><div class="strategy-run" title="${escapeHtml(row.run)}">${escapeHtml(row.run)}</div></td>
        <td><span class="family-tag">${escapeHtml(row.family)}</span></td>
        <td class="period-cell">${escapeHtml(row.period || '—')}</td>
        ${metricCell('sharpe', value => number(value, 2))}
        ${metricCell('annualized_return', value => percent(value), 'return-cell')}
        ${metricCell('max_drawdown', value => percent(value), 'risk-cell')}
        ${metricCell('trades', value => number(value, 0))}
        ${metricCell('win_rate', value => percent(value), 'optional-col')}
        ${metricCell('invested_day_ratio', value => percent(value), 'optional-col')}
        <td class="open-col"><a href="${target}" aria-label="查看${escapeHtml(row.name)}详情">›</a></td>
      </tr>`;
    }).join('');
  }

  function sortLabel() {
    return ({ sharpe: '夏普比率', annualized_return: '年化收益率', max_drawdown: '最大回撤',
      trades: '交易数', win_rate: '胜率', invested_day_ratio: '投入日比例', name: '策略名称' })[state.sort] || '夏普比率';
  }

  function route() {
    const match = location.hash.match(/^#\/strategy\/([^/?#]+)/);
    if (match) {
      const id = decodeURIComponent(match[1]);
      $('#overview-view').hidden = true;
      $('#detail-view').hidden = false;
      $('#topbar-current').textContent = '策略详情';
      if (id !== state.detailId) loadDetail(id);
      return;
    }
    $('#detail-view').hidden = true;
    $('#overview-view').hidden = false;
    $('#topbar-current').textContent = familyNames[state.family] || '策略总览';
    if (!state.detailId || state.detail) loadOverview();
    window.scrollTo({ top: 0, behavior: 'instant' });
  }

  async function loadDetail(id) {
    const requestId = ++state.detailRequest;
    state.detailId = id;
    state.detail = null;
    state.year = 'all'; state.month = ''; state.dailyPage = 1; state.tradePage = 1;
    $('#detail-content').hidden = true;
    $('#detail-loading').hidden = false;
    $('#detail-error').hidden = true;
    try {
      const payload = await api(`/api/strategy/${encodeURIComponent(id)}`);
      if (requestId !== state.detailRequest) return;
      state.detail = payload;
      renderDetail(payload);
    } catch (error) {
      if (requestId !== state.detailRequest) return;
      $('#detail-loading').hidden = true;
      $('#detail-error').textContent = error.message;
      $('#detail-error').hidden = false;
    }
  }

  function renderDetail(payload) {
    const strategy = payload.strategy || {};
    state.detail = payload;
    $('#detail-title').textContent = strategy.name || '策略详情';
    $('#detail-family').textContent = strategy.family || '策略';
    $('#detail-run').textContent = strategy.run || '';
    $('#detail-run').title = strategy.run || '';
    $('#detail-period').textContent = strategy.period || '区间未标注';
    $('#data-provenance').textContent = `数据来源：${strategy.run || '本地回测结果'} · 指标口径以该实验报告为准`;
    const notes = Array.isArray(payload.notes) ? payload.notes.filter(Boolean) : [];
    $('#detail-notes').innerHTML = notes.map(note => `<span class="note-chip">${escapeHtml(note)}</span>`).join('');
    $('#detail-notes').hidden = !notes.length;
    renderMetrics(payload.metrics || {});
    renderYearOptions(payload.daily || []);
    renderMonthly(payload.monthly || []);
    renderDetailSlice();
    renderTrades(payload);
    $('#detail-loading').hidden = true;
    $('#detail-content').hidden = false;
    window.scrollTo({ top: 0, behavior: 'instant' });
  }

  function renderMetrics(metrics) {
    const definitions = [
      ['sharpe', value => number(value, 2), '基于日收益的风险调整表现'],
      ['annualized_return', value => percent(value), '按该实验报告口径'],
      ['max_drawdown', value => percent(value), '相对历史净值高点'],
      ['total_return', value => percent(value), '回测区间累计'],
      ['trades', value => number(value, 0), '报告记录的交易数'],
      ['win_rate', value => percent(value), '报告统计的胜率'],
      ['invested_day_ratio', value => percent(value), '有仓位的交易日占比'],
    ];
    $('#detail-metrics').innerHTML = definitions.map(([key, formatter, hint]) => {
      const value = metrics[key];
      const formatted = value == null || !Number.isFinite(Number(value)) ? '未记录' : formatter(value);
      const sign = key === 'max_drawdown' || key === 'annualized_return' || key === 'total_return'
        ? (Number(value) < 0 ? 'negative' : Number(value) > 0 ? 'positive' : '') : '';
      return `<div class="metric-card"><div class="metric-label">${metricNames[key]}</div><div class="metric-value ${sign}" title="${escapeHtml(formatted)}">${escapeHtml(formatted)}</div><div class="metric-hint">${hint}</div></div>`;
    }).join('');
  }

  function renderYearOptions(daily) {
    const years = [...new Set(daily.map(row => String(row.date).slice(0, 4)).filter(value => /^\d{4}$/.test(value)))].sort();
    const select = $('#year-filter');
    select.innerHTML = '<option value="all">全部区间</option>' + years.map(year => `<option value="${year}">${year}年</option>`).join('');
    select.value = state.year;
  }

  function selectedDaily() {
    const daily = state.detail?.daily || [];
    return daily.filter(row => {
      const date = String(row.date);
      return (state.year === 'all' || date.startsWith(state.year)) &&
        (!state.month || date.startsWith(state.month.replace('-', '')));
    });
  }

  function annualDaily() {
    const daily = state.detail?.daily || [];
    return daily.filter(row => state.year === 'all' || String(row.date).startsWith(state.year));
  }

  function renderDetailSlice() {
    const daily = annualDaily();
    const subset = selectedDaily();
    $('#equity-end-value').textContent = daily.length ? number(daily[daily.length - 1].equity, 3) : '—';
    const worst = daily.reduce((minimum, row) => Math.min(minimum, Number(row.drawdown) || 0), 0);
    $('#drawdown-min-value').textContent = percent(worst);
    drawLineChart($('#equity-chart'), daily, 'equity');
    drawLineChart($('#drawdown-chart'), daily, 'drawdown');
    drawDailyChart($('#daily-chart'), subset);
    const positiveDays = subset.filter(row => Number(row.return) > 0).length;
    $('#daily-summary').textContent = subset.length
      ? `${subset.length} 个交易日 · ${positiveDays} 个上涨日 · 区间 ${percent(compoundReturn(subset))}`
      : '所选区间没有日度数据';
    renderDailyRows(subset);
  }

  function compoundReturn(rows) {
    return rows.reduce((equity, row) => equity * (1 + (Number(row.return) || 0)), 1) - 1;
  }

  function svgText(x, y, text, anchor = 'start') {
    return `<text class="axis-label" x="${x}" y="${y}" text-anchor="${anchor}">${escapeHtml(text)}</text>`;
  }

  function drawLineChart(host, data, key) {
    if (!data.length) { host.innerHTML = '<div class="empty-state">所选期间没有曲线数据。</div>'; return; }
    const width = Math.max(300, Math.floor(host.clientWidth || 600)), height = 180, left = 54, right = 10, top = 12, bottom = 30;
    const plotW = width - left - right, plotH = height - top - bottom;
    const raw = data.map(row => Number(row[key])).filter(Number.isFinite);
    let min = Math.min(...raw), max = Math.max(...raw);
    if (key === 'drawdown') max = Math.max(0, max);
    if (max - min < 1e-9) { max += .01; min -= .01; }
    const pad = (max - min) * .07;
    if (key === 'equity') min = Math.max(0, min - pad); else min -= pad;
    max += pad;
    const x = index => left + (data.length <= 1 ? plotW / 2 : index * plotW / (data.length - 1));
    const y = value => top + (max - value) * plotH / (max - min);
    const points = data.map((row, index) => `${x(index).toFixed(2)},${y(Number(row[key]) || 0).toFixed(2)}`);
    const path = points.map((point, index) => `${index ? 'L' : 'M'}${point}`).join(' ');
    const yTicks = Array.from({ length: 4 }, (_, index) => min + (max - min) * index / 3);
    const grid = yTicks.map(value => {
      const py = y(value).toFixed(2);
      const label = key === 'equity' ? number(value, 2) : percent(value, 0);
      return `<line class="axis-grid" x1="${left}" x2="${width - right}" y1="${py}" y2="${py}"/>${svgText(left - 7, Number(py) + 3, label, 'end')}`;
    }).join('');
    const tickIndices = [...new Set([0, Math.floor((data.length - 1) / 3), Math.floor((data.length - 1) * 2 / 3), data.length - 1])];
    const xLabels = tickIndices.map(index => svgText(x(index), height - 7, dateLabel(data[index].date, true),
      index === 0 ? 'start' : index === data.length - 1 ? 'end' : 'middle')).join('');
    const area = key === 'equity'
      ? `<path class="equity-area" d="${path} L${x(data.length - 1)},${top + plotH} L${x(0)},${top + plotH} Z"/>` : '';
    const cls = key === 'equity' ? 'equity-line' : 'drawdown-line';
    const gradient = key === 'equity' ? '<defs><linearGradient id="equityFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#7eb28a" stop-opacity=".2"/><stop offset="1" stop-color="#7eb28a" stop-opacity="0"/></linearGradient></defs>' : '';
    host.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${key === 'equity' ? '净值曲线' : '回撤曲线'}，${data.length} 个交易日">
      <title>${key === 'equity' ? '策略净值' : '策略回撤'}</title><desc>纵轴为${key === 'equity' ? '净值' : '回撤比例'}，横轴为交易日期。共 ${data.length} 个交易日。</desc>${gradient}${grid}${area}
      <path class="${cls}" d="${path}"/><line class="axis-line" x1="${left}" x2="${width - right}" y1="${top + plotH}" y2="${top + plotH}"/>${xLabels}
      <line class="chart-crosshair" x1="${left}" x2="${left}" y1="${top}" y2="${top + plotH}" style="display:none;stroke:#8b9a8e;stroke-width:1;stroke-dasharray:3 3"/><circle class="chart-marker" cx="${left}" cy="${top}" r="3.5" style="display:none"/>
      <rect class="chart-overlay" x="${left}" y="${top}" width="${plotW}" height="${plotH}" fill="transparent"/></svg><div class="chart-tooltip" hidden></div>`;
    const svg = $('svg', host), overlay = $('.chart-overlay', host), crosshair = $('.chart-crosshair', host), marker = $('.chart-marker', host), tooltip = $('.chart-tooltip', host);
    overlay.addEventListener('pointermove', event => {
      const rect = svg.getBoundingClientRect();
      const px = (event.clientX - rect.left) * width / rect.width;
      const index = Math.max(0, Math.min(data.length - 1, Math.round((px - left) / plotW * Math.max(1, data.length - 1))));
      const row = data[index], cx = x(index), cy = y(Number(row[key]) || 0);
      crosshair.setAttribute('x1', cx); crosshair.setAttribute('x2', cx); crosshair.style.display = '';
      marker.setAttribute('cx', cx); marker.setAttribute('cy', cy); marker.style.display = '';
      tooltip.innerHTML = `<strong>${dateLabel(row.date)}</strong><span>${key === 'equity' ? '净值' : '回撤'}：${key === 'equity' ? number(row[key], 4) : percent(row[key])}</span>`;
      tooltip.hidden = false;
      const hostRect = host.getBoundingClientRect();
      const pointX = (cx / width) * rect.width + rect.left - hostRect.left;
      tooltip.style.left = `${Math.max(4, Math.min(hostRect.width - 150, pointX + 9))}px`;
      tooltip.style.top = '8px';
    });
    overlay.addEventListener('pointerleave', () => { crosshair.style.display = 'none'; marker.style.display = 'none'; tooltip.hidden = true; });
  }

  function drawDailyChart(host, data) {
    if (!data.length) { host.innerHTML = '<div class="empty-state">所选区间没有日收益数据。</div>'; return; }
    const width = Math.max(300, Math.floor(host.clientWidth || 600)), height = 150, left = 8, right = 8, top = 10, bottom = 26;
    const plotW = width - left - right, plotH = height - top - bottom;
    const values = data.map(row => Number(row.return) || 0);
    let limit = Math.max(...values.map(Math.abs), 0.001) * 1.08;
    const zeroY = top + plotH * limit / (2 * limit);
    const step = plotW / data.length, barW = Math.max(1, Math.min(7, step * .72));
    const bars = data.map((row, index) => {
      const value = values[index], barH = Math.max(.7, Math.abs(value) / (2 * limit) * plotH);
      const bx = left + index * step + (step - barW) / 2;
      const by = value >= 0 ? zeroY - barH : zeroY;
      return `<rect class="${value >= 0 ? 'daily-bar-positive' : 'daily-bar-negative'}" x="${bx.toFixed(2)}" y="${by.toFixed(2)}" width="${barW.toFixed(2)}" height="${barH.toFixed(2)}"/>`;
    }).join('');
    const tickIndices = [...new Set([0, Math.floor((data.length - 1) / 3), Math.floor((data.length - 1) * 2 / 3), data.length - 1])];
    const labels = tickIndices.map(index => svgText(left + index * step + step / 2, height - 6, dateLabel(data[index].date, true),
      index === 0 ? 'start' : index === data.length - 1 ? 'end' : 'middle')).join('');
    host.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="每日收益柱状图，${data.length} 个交易日">
      <title>每日收益</title><desc>绿色柱代表正收益，红色柱代表负收益。将指针移到图上查看具体交易日。</desc>${bars}
      <line class="daily-zero" x1="${left}" x2="${width - right}" y1="${zeroY}" y2="${zeroY}"/>${labels}
      <rect class="chart-overlay" x="${left}" y="${top}" width="${plotW}" height="${plotH}" fill="transparent"/></svg><div class="chart-tooltip" hidden></div>`;
    const svg = $('svg', host), overlay = $('.chart-overlay', host), tooltip = $('.chart-tooltip', host);
    overlay.addEventListener('pointermove', event => {
      const rect = svg.getBoundingClientRect();
      const px = (event.clientX - rect.left) * width / rect.width;
      const index = Math.max(0, Math.min(data.length - 1, Math.floor((px - left) / step)));
      const row = data[index];
      tooltip.innerHTML = `<strong>${dateLabel(row.date)}</strong><span>日收益：${percent(row.return)}</span><span>净值：${number(row.equity, 4)}</span>`;
      tooltip.hidden = false;
      const hostRect = host.getBoundingClientRect();
      tooltip.style.left = `${Math.max(4, Math.min(hostRect.width - 150, event.clientX - hostRect.left + 9))}px`;
      tooltip.style.top = '4px';
    });
    overlay.addEventListener('pointerleave', () => { tooltip.hidden = true; });
  }

  function monthlyClass(value) {
    const amount = Number(value) || 0;
    if (amount <= -.08) return 'month-neg-3';
    if (amount <= -.025) return 'month-neg-2';
    if (amount < -.0005) return 'month-neg-1';
    if (amount < .0005) return 'month-zero';
    if (amount < .025) return 'month-pos-1';
    if (amount < .08) return 'month-pos-2';
    return 'month-pos-3';
  }

  function renderMonthly(monthly) {
    const host = $('#monthly-grid');
    if (!monthly.length) { host.innerHTML = '<div class="empty-state">该策略没有可用的月度收益数据。</div>'; return; }
    const years = new Map();
    monthly.forEach(row => {
      const [year, month] = String(row.month).split('-');
      if (!/^\d{4}$/.test(year) || !/^\d{2}$/.test(month)) return;
      if (!years.has(year)) years.set(year, new Map());
      years.get(year).set(month, row);
    });
    host.innerHTML = [...years.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([year, months]) => {
      const cells = Array.from({ length: 12 }, (_, index) => {
        const month = String(index + 1).padStart(2, '0'), row = months.get(month);
        if (!row) return `<div class="month-cell month-zero month-empty" aria-hidden="true"><span class="month-label">${month}月</span><span class="month-return">—</span></div>`;
        const id = `${year}-${month}`;
        return `<button type="button" class="month-cell ${monthlyClass(row.return)} ${state.month === id ? 'selected' : ''}" role="listitem" data-month="${id}" aria-pressed="${state.month === id}" title="${id}：${percent(row.return)}，${row.trading_days} 个交易日"><span class="month-label">${month}月</span><span class="month-return">${percent(row.return)}</span></button>`;
      }).join('');
      return `<div class="month-year-row"><div class="month-year-label">${year}</div><div class="month-year-cells">${cells}</div></div>`;
    }).join('');
    $$('.month-cell[data-month]', host).forEach(button => button.addEventListener('click', () => {
      const selected = button.dataset.month;
      if (state.month === selected) { state.month = ''; }
      else { state.month = selected; state.year = selected.slice(0, 4); }
      state.dailyPage = 1;
      $('#year-filter').value = state.year;
      renderMonthly(monthly);
      renderDetailSlice();
      $('#daily-heading').scrollIntoView({ behavior: 'smooth', block: 'start' });
      showToast(state.month ? `已定位到 ${state.month} 的日度收益` : '已取消月份筛选');
    }));
  }

  function renderDailyRows(rows) {
    const pages = Math.max(1, Math.ceil(rows.length / DAILY_PAGE_SIZE));
    state.dailyPage = Math.min(state.dailyPage, pages);
    const start = (state.dailyPage - 1) * DAILY_PAGE_SIZE;
    const pageRows = rows.slice(start, start + DAILY_PAGE_SIZE);
    $('#daily-rows').innerHTML = pageRows.length ? pageRows.map(row => {
      const result = Number(row.return) || 0;
      return `<tr><td class="period-cell">${dateLabel(row.date)}</td><td class="numeric ${result > 0 ? 'positive' : result < 0 ? 'negative' : ''}">${percent(result)}</td><td class="numeric">${number(row.equity, 4)}</td><td class="numeric ${Number(row.drawdown) < 0 ? 'risk-cell' : ''}">${percent(row.drawdown)}</td><td><span class="daily-status ${row.invested ? 'invested' : ''}">${row.invested ? '有持仓' : '空仓'}</span></td></tr>`;
    }).join('') : '<tr><td colspan="5" class="empty-cell">该筛选条件下没有日度数据。</td></tr>';
    $('#daily-row-count').textContent = `${rows.length} 个交易日${state.month ? ` · ${state.month}` : state.year !== 'all' ? ` · ${state.year}年` : ''}`;
    $('#daily-page-summary').textContent = rows.length
      ? `显示 ${start + 1}–${Math.min(start + DAILY_PAGE_SIZE, rows.length)} 条` : '没有数据';
    $('#daily-page-number').textContent = `${state.dailyPage} / ${pages}`;
    $('#daily-previous').disabled = state.dailyPage <= 1;
    $('#daily-next').disabled = state.dailyPage >= pages;
  }

  function tradeValue(key, raw) {
    if (raw === null || raw === undefined || raw === '') return '—';
    const value = String(raw);
    const numeric = Number(value);
    if (/date$/.test(key)) return dateLabel(value);
    if (/return|probability|stop_loss/.test(key) && Number.isFinite(numeric)) {
      return percent(key.endsWith('_pct') ? numeric / 100 : numeric);
    }
    if (/entry_open|exit_close/.test(key) && Number.isFinite(numeric)) return number(numeric, 3);
    if (/score|momentum|breadth/.test(key) && Number.isFinite(numeric)) return number(numeric, 3);
    return value;
  }

  function renderTrades(payload) {
    const allTrades = Array.isArray(payload.trades) ? payload.trades : [];
    const columns = allTrades.length ? Object.keys(allTrades[0]).filter(key =>
      !['theme_method', 'stock_method'].includes(key)) : [];
    const preferred = ['signal_date', 'entry_date', 'exit_date', 'theme', 'code', 'codes', 'return',
      'net_return', 'net_return_pct', 'probability', 'theme_probability', 'stock_score', 'stop_loss', 'status'];
    const ordered = preferred.filter(key => columns.includes(key));
    columns.forEach(key => { if (!ordered.includes(key)) ordered.push(key); });
    $('#trade-detail-label').textContent = payload.trade_detail_label || '该实验未提供逐笔明细说明。';
    $('#trade-total').textContent = `${number(payload.metrics?.trades ?? allTrades.length, 0)} 笔报告交易`;
    $('#trade-empty').hidden = allTrades.length > 0;
    $('.trades-table').hidden = allTrades.length === 0;
    const pager = $('#trade-pagination');
    if (!allTrades.length) { $('#trade-head').innerHTML = ''; $('#trade-rows').innerHTML = ''; if (pager) pager.remove(); return; }
    $('#trade-head').innerHTML = `<tr>${ordered.map(key => `<th>${escapeHtml(tradeLabels[key] || key.replaceAll('_', ' '))}</th>`).join('')}</tr>`;
    const pages = Math.max(1, Math.ceil(allTrades.length / TRADE_PAGE_SIZE));
    state.tradePage = Math.min(state.tradePage, pages);
    const start = (state.tradePage - 1) * TRADE_PAGE_SIZE;
    $('#trade-rows').innerHTML = allTrades.slice(start, start + TRADE_PAGE_SIZE).map(row =>
      `<tr>${ordered.map(key => `<td class="${/return/.test(key) && Number(row[key]) < 0 ? 'negative' : ''}">${escapeHtml(tradeValue(key, row[key]))}</td>`).join('')}</tr>`
    ).join('');
    const footer = pager || document.createElement('div');
    footer.id = 'trade-pagination'; footer.className = 'table-footer daily-page-footer';
    footer.innerHTML = `<span>显示 ${start + 1}–${Math.min(start + TRADE_PAGE_SIZE, allTrades.length)} 笔</span><div class="pagination"><button id="trade-previous" type="button" aria-label="上一页交易">‹</button><span id="trade-page-number">${state.tradePage} / ${pages}</span><button id="trade-next" type="button" aria-label="下一页交易">›</button></div>`;
    if (!pager) $('.trades-table').after(footer);
    $('#trade-previous').disabled = state.tradePage <= 1;
    $('#trade-next').disabled = state.tradePage >= pages;
    $('#trade-previous').onclick = () => { state.tradePage -= 1; renderTrades(payload); };
    $('#trade-next').onclick = () => { state.tradePage += 1; renderTrades(payload); };
  }

  async function refreshData() {
    const button = $('#refresh-button');
    button.classList.add('busy'); button.disabled = true;
    try {
      const result = await api('/api/refresh', { method: 'POST' });
      showToast(`已重新读取 ${number(result.strategies, 0)} 条策略结果`);
      state.detailId = ''; state.detail = null;
      if (location.hash.startsWith('#/strategy/')) route(); else loadOverview();
    } catch (error) { showToast(`刷新失败：${error.message}`); }
    finally { button.classList.remove('busy'); button.disabled = false; }
  }

  function debounce(fn, delay) {
    let timer = 0;
    return (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), delay); };
  }

  function bindEvents() {
    window.addEventListener('hashchange', route);
    $$('.side-link').forEach(button => button.addEventListener('click', () => {
      state.family = button.dataset.nav || 'all'; state.page = 1;
      if (location.hash !== '#/') location.hash = '#/';
      else route();
    }));
    $('#strategy-search').addEventListener('input', debounce(event => {
      state.search = event.target.value.trim(); state.page = 1; loadOverview();
    }, 220));
    $('#sort-select').addEventListener('change', event => { state.sort = event.target.value; state.page = 1; loadOverview(); });
    $('#sort-direction').addEventListener('click', () => { state.direction = state.direction === 'desc' ? 'asc' : 'desc'; loadOverview(); });
    $$('.th-sort').forEach(button => button.addEventListener('click', () => {
      const sort = button.dataset.sort;
      if (state.sort === sort) state.direction = state.direction === 'desc' ? 'asc' : 'desc';
      else { state.sort = sort; state.direction = sort === 'name' ? 'asc' : 'desc'; }
      state.page = 1; loadOverview();
    }));
    $('#previous-page').addEventListener('click', () => { if (state.page > 1) { state.page -= 1; loadOverview(); } });
    $('#next-page').addEventListener('click', () => { state.page += 1; loadOverview(); });
    $('#refresh-button').addEventListener('click', refreshData);
    $('#year-filter').addEventListener('change', event => {
      state.year = event.target.value; state.month = ''; state.dailyPage = 1;
      renderMonthly(state.detail?.monthly || []); renderDetailSlice();
    });
    $('#daily-previous').addEventListener('click', () => { if (state.dailyPage > 1) { state.dailyPage--; renderDailyRows(selectedDaily()); } });
    $('#daily-next').addEventListener('click', () => { state.dailyPage++; renderDailyRows(selectedDaily()); });
    window.addEventListener('resize', debounce(() => {
      if (!state.detail || $('#detail-view').hidden) return;
      const data = annualDaily();
      drawLineChart($('#equity-chart'), data, 'equity');
      drawLineChart($('#drawdown-chart'), data, 'drawdown');
      drawDailyChart($('#daily-chart'), selectedDaily());
    }, 120));
    document.addEventListener('keydown', event => {
      if (event.key === '/' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) {
        event.preventDefault(); if (!$('#overview-view').hidden) $('#strategy-search').focus();
      }
      if (event.key === 'Escape' && document.activeElement === $('#strategy-search')) {
        $('#strategy-search').value = ''; state.search = ''; state.page = 1; loadOverview();
      }
    });
  }

  bindEvents();
  route();
})();
