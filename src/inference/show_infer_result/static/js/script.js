document.addEventListener('DOMContentLoaded', () => {
    // 主要元素
    const dateInput = document.getElementById('dateInput');
    const stockInput = document.getElementById('stockInput');
    const queryBtn = document.getElementById('queryBtn');
    const loading = document.getElementById('loading');
    const resultContainer = document.getElementById('resultContainer');
    const errorMessage = document.getElementById('errorMessage');
    const errorText = document.getElementById('errorText');
    const compositeScoreEl = document.getElementById('compositeScore');
    const rankEl = document.getElementById('rank');
    const stockDisplay = document.getElementById('stockDisplay');
    const dateDisplay = document.getElementById('dateDisplay');
    const metricsGrid = document.getElementById('metricsGrid');

    // 每日精选元素
    const picksContainer = document.getElementById('picksContainer');
    const picksList = document.getElementById('picksList');
    const picksDateInput = document.getElementById('picksDateInput');
    const refreshPicksBtn = document.getElementById('refreshPicksBtn');

    // 指标元数据
    const targetMeta = [
        { key: 'next_1d_buy_timing', name: '次日买入时机', icon: 'fa-clock', unit: '' },
        { key: 'next_2d_7d_log_return', name: '2-7日对数收益', icon: 'fa-chart-line', unit: '%' },
        { key: 'next_2d_rank_score', name: '2日排名得分', icon: 'fa-trophy', unit: '' },
        { key: 'next_2d_sector_strength', name: '2日板块强度', icon: 'fa-layer-group', unit: '' },
        { key: 'next_2d_log_return_over_sectors', name: '超额收益(板块)', icon: 'fa-rocket', unit: '%' },
        { key: 'next_2d_market_positive_log_return', name: '市场正向收益', icon: 'fa-globe', unit: '%' },
        { key: 'next_2d_7d_max_drawdown', name: '7日最大回撤', icon: 'fa-shield-alt', unit: '%' }
    ];

    // 加载候选列表（股票代码和日期）
    fetch('/api/stocks')
        .then(res => res.json())
        .then(stocks => {
            const stockList = document.getElementById('stockList');
            stocks.forEach(s => {
                const option = document.createElement('option');
                option.value = s;
                stockList.appendChild(option);
            });
        });

// 加载候选列表（日期）
fetch('/api/dates')
    .then(res => res.json())
    .then(dates => {
        const dateList = document.getElementById('dateList');
        // 按日期降序排序（从新到旧）
        const sortedDates = dates.sort((a, b) => b.localeCompare(a));
        sortedDates.forEach(d => {
            const option = document.createElement('option');
            option.value = d;
            dateList.appendChild(option);
        });
        // 自动加载最新日期的每日精选
        if (sortedDates.length > 0) {
            const latestDate = sortedDates[0]; // 排序后第一个即最新
            picksDateInput.value = latestDate;
            dateInput.value = latestDate;
            loadDailyPicks(latestDate);
        }
    });
    // 查询按钮事件
    queryBtn.addEventListener('click', performQuery);
    [dateInput, stockInput].forEach(input => {
        input.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') performQuery();
        });
    });

    // 刷新精选按钮
    refreshPicksBtn.addEventListener('click', () => {
        const date = picksDateInput.value.trim();
        if (date) {
            loadDailyPicks(date);
        } else {
            alert('请输入日期');
        }
    });

    // 个股查询函数
    function performQuery() {
        const date = dateInput.value.trim();
        const stock = stockInput.value.trim();

        if (!date || !stock) {
            showError('请完整填写日期和股票代码');
            return;
        }

        loading.style.display = 'flex';
        resultContainer.style.display = 'none';
        errorMessage.style.display = 'none';

        fetch(`/api/query?date=${encodeURIComponent(date)}&stock=${encodeURIComponent(stock)}`)
            .then(res => res.json())
            .then(data => {
                loading.style.display = 'none';
                if (data.error) {
                    showError(data.error);
                } else {
                    displayResult(data);
                    // 查询成功后，同步精选日期并加载该日精选
                    picksDateInput.value = date;
                    loadDailyPicks(date);
                }
            })
            .catch(err => {
                loading.style.display = 'none';
                showError('网络错误或服务器异常');
                console.error(err);
            });
    }

    function showError(msg) {
        errorText.textContent = msg;
        errorMessage.style.display = 'flex';
        resultContainer.style.display = 'none';
    }

    function displayResult(data) {
        compositeScoreEl.textContent = data.composite_score?.toFixed(2) ?? '--';
        rankEl.textContent = `排名 ${data.rank?.toFixed(0) ?? '--'}`;
        stockDisplay.textContent = data.stock_code;
        dateDisplay.textContent = data.date;

        let html = '';
        targetMeta.forEach(meta => {
            const value = data.predictions[meta.key];
            let displayValue = '--';
            if (value !== null && value !== undefined) {
                if (meta.unit === '%') {
                    displayValue = (value * 100).toFixed(2) + '%';
                } else {
                    displayValue = value.toFixed(4);
                }
            }
            html += `
                <div class="metric-item glass-panel">
                    <div class="metric-title">
                        <i class="fas ${meta.icon}"></i>
                        <span>${meta.name}</span>
                    </div>
                    <div class="metric-value">
                        ${displayValue}
                        <span class="metric-unit">${meta.unit}</span>
                    </div>
                </div>
            `;
        });
        metricsGrid.innerHTML = html;
        resultContainer.style.display = 'block';
    }

 // 加载每日精选（增加加载提示）
function loadDailyPicks(date) {
    if (!date) return;
    // 显示加载状态（可选）
    picksList.innerHTML = '<div class="loading-picks"><i class="fas fa-spinner fa-spin"></i> 加载精选...</div>';
    picksContainer.style.display = 'block'; // 先显示面板，内部会替换内容

    const url = `/api/daily_picks?date=${encodeURIComponent(date)}`;
    fetch(url)
        .then(res => res.json())
        .then(data => {
            if (data.error) {
                picksList.innerHTML = `<div class="picks-empty"><i class="fas fa-exclamation-circle"></i> ${data.error}</div>`;
                return;
            }
            renderPicks(data);
        })
        .catch(err => {
            console.error('精选加载错误:', err);
            picksList.innerHTML = '<div class="picks-empty"><i class="fas fa-exclamation-triangle"></i> 网络错误，请稍后重试</div>';
        });
}

    // 渲染精选列表
    function renderPicks(picks, queryDate) {
        if (!picks || picks.length === 0) {
        picksList.innerHTML = '<div class="picks-empty"><i class="fas fa-info-circle"></i> 当日无股票满足精选条件</div>';
            picksContainer.style.display = 'none';
            return;
        }

        let html = '';
        picks.forEach((item, index) => {
            const score = item.composite_score?.toFixed(2) ?? '--';
            const ret = (item.pred_next_2d_7d_log_return * 100).toFixed(2) + '%';
            const rankScore = item.pred_next_2d_rank_score?.toFixed(4) ?? '--';
            html += `
                <div class="pick-item" data-stock="${item.stock_code}">
                    <span class="pick-rank">#${index+1}</span>
                    <span class="pick-stock">${item.stock_code}</span>
                    <span class="pick-score">${score}</span>
                    <div class="pick-conditions">
                        <span title="2-7日收益">📈 ${ret}</span>
                        <span title="排名得分">🏆 ${rankScore}</span>
                    </div>
                </div>
            `;
        });

        picksList.innerHTML = html;
        picksContainer.style.display = 'block';

        // 为每个精选项添加点击事件：填充主查询并自动查询
        document.querySelectorAll('.pick-item').forEach(el => {
            el.addEventListener('click', () => {
                const stock = el.dataset.stock;
                const date = picksDateInput.value; // 当前精选日期
                if (date) {
                    dateInput.value = date;
                }
                stockInput.value = stock;
                performQuery();
            });
        });
    }
});