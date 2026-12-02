'use strict';

(() => {
  const get = (id) => document.getElementById(id);
  const setText = (id, value) => { get(id).textContent = value; };
  const number = (value, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : '无数据';
  const radios = (name) => [...document.querySelectorAll(`input[name="${name}"]`)];
  const selected = (name) => radios(name).find((input) => input.checked).value;
  const onChange = (name, callback) => radios(name).forEach((input) => input.addEventListener('change', callback));
  const NS = 'http://www.w3.org/2000/svg';
  function vector(tag, attrs, text) {
    const el = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, String(value)));
    if (text !== undefined) el.textContent = text;
    return el;
  }
  function source(id, value) {
    const el = get(id);
    el.hidden = !value;
    if (value) el.textContent = value;
  }

  function calibration(d) {
    const [w, h] = d.size;
    const corner = get('corner');
    function draw() {
      const rectified = selected('calib-mode') === 'rectified';
      const images = rectified ? d.rectified : d.raw;
      const pair = (rectified ? d.after : d.before)[corner.selectedIndex];
      ['left', 'right'].forEach((side, index) => {
        const img = get('cal-' + side);
        if (img.getAttribute('src') !== images[index]) img.src = images[index];
        const overlay = get('cal-mark-' + side);
        overlay.setAttribute('viewBox', `0 0 ${w} ${h}`);
        const x = pair[index * 2], y = pair[index * 2 + 1];
        const line = { x1: 0, y1: pair[1], x2: w, y2: pair[1], 'stroke-dasharray': '5 4' };
        const dot = { cx: x, cy: y, fill: 'none', r: Math.max(w, h) * 0.022 };
        overlay.replaceChildren(
          vector('line', { ...line, stroke: '#15252b', 'stroke-width': 3 }),
          vector('line', { ...line, stroke: '#f2db99', 'stroke-width': 1.3 }),
          vector('circle', { ...dot, stroke: '#15252b', 'stroke-width': 5 }),
          vector('circle', { ...dot, stroke: '#f5da7f', 'stroke-width': 2 }),
          vector('circle', { cx: x, cy: y, r: Math.max(w, h) * 0.004, fill: '#fff2a5' })
        );
      });
      setText('cal-vertical', number(Math.abs(pair[1] - pair[3])));
      setText('corner-coordinate', `左 y ${number(pair[1], 1)} · 右 y ${number(pair[3], 1)} px`);
    }
    d.ids.forEach((id) => corner.add(new Option(String(id), String(id))));
    corner.addEventListener('change', draw);
    onChange('calib-mode', draw);
    setText('cal-base', number(d.baselineMm));
    setText('cal-rms', number(d.rms, 3));
    source('cal-source', d.source);
    draw();
  }

  function cloud(d) {
    const points = d.points;
    const faces = d.faces || [];
    const svg = get('cloud-svg');
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    points.forEach((p) => {
      for (let axis = 0; axis < 3; axis++) {
        min[axis] = Math.min(min[axis], p[axis]);
        max[axis] = Math.max(max[axis], p[axis]);
      }
    });
    const center = min.map((v, i) => (v + max[i]) / 2);
    const centered = points.map((p) => center.map((v, i) => p[i] - v));
    const spanZ = max[2] - min[2] || 1;
    const fixed = (n) => n.toFixed(1);
    const stops = [[244, 202, 118], [105, 191, 173], [73, 129, 184]];
    function color(z) {
      const t = Math.max(0, Math.min(2, 2 * (z - min[2]) / spanZ));
      const k = Math.min(1, Math.floor(t));
      return 'rgb(' + stops[k].map((a, i) => Math.round(a + (t - k) * (stops[k + 1][i] - a))).join(',') + ')';
    }
    const depthColors = points.map((p) => color(p[2]));
    const textureColors = points.map((p) => 'rgb(' + p.slice(3, 6).join(',') + ')');
    function draw() {
      const yaw = Number(get('azimuth').value);
      const pitch = Number(get('elevation').value);
      const rad = Math.PI / 180;
      const ca = Math.cos(yaw * rad), sa = Math.sin(yaw * rad);
      const cb = Math.cos(pitch * rad), sb = Math.sin(pitch * rad);
      const projected = centered.map(([x, y, z]) => {
        const side = x * ca + z * sa, away = -x * sa + z * ca;
        const down = y * cb - away * sb, depth = y * sb + away * cb;
        return [side, down, depth];
      });
      const texture = get('cloud-color').value === 'rgb';
      const colors = texture ? textureColors : depthColors;
      const xs = projected.map((p) => p[0]), ys = projected.map((p) => p[1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
      const scale = Math.min(615 / (x1 - x0 || 1), 324 / (y1 - y0 || 1));
      const screen = projected.map(([x, y]) => [330 + (x - (x0 + x1) / 2) * scale, 180 + (y - (y0 + y1) / 2) * scale]);
      const g = document.createDocumentFragment();
      if (selected('cloud-mode') === 'faces' && faces.length) {
        const depth = ([a, b, c]) => projected[a][2] + projected[b][2] + projected[c][2];
        [...faces].sort((a, b) => depth(b) - depth(a)).forEach((face) => {
          const coords = face.map((i) => screen[i].map(fixed).join(',')).join(' ');
          g.append(vector('polygon', { points: coords, fill: texture ? textureColors[face[0]] : color(face.reduce((s,i) => s + points[i][2], 0) / 3), stroke: '#1e4a4c', 'stroke-width': .4 }));
        });
      } else {
        // Bucket equal depth shades into small SVG paths, keeping DOM work bounded.
        const buckets = new Map();
        points.forEach((_, i) => {
          const shade = colors[i];
          if (!buckets.has(shade)) buckets.set(shade, []);
          buckets.get(shade).push(`M${fixed(screen[i][0])},${fixed(screen[i][1])}h.1`);
        });
        buckets.forEach((commands, shade) => g.append(vector('path', {
          d: commands.join(''), stroke: shade, fill: 'none', 'stroke-width': 2.8, 'stroke-linecap': 'round'
        })));
      }
      svg.replaceChildren(g);
      get('cloud-key').hidden = texture;
      setText('cloud-style-note', texture ? '颜色取自校正左图。每个视角都按相同纵横比缩放至窗口。' : '颜色表示点在原相机坐标系中的深度 Z（米）。每个视角都按相同纵横比缩放至窗口。');
      setText('azimuth-value', yaw + '°');
      setText('elevation-value', pitch + '°');
    }
    if (!faces.length) radios('cloud-mode').find((r) => r.value === 'faces').disabled = true;
    if (d.meshUrl) {
      get('cloud-download').href = d.meshUrl;
      get('cloud-download').hidden = false;
    }
    get('front').addEventListener('click', () => {
      get('azimuth').value = 0; get('elevation').value = 0; draw();
    });
    for (const id of ['azimuth', 'elevation']) get(id).addEventListener('input', draw);
    onChange('cloud-mode', draw);
    get('cloud-color').addEventListener('change', draw);
    setText('cloud-count', points.length.toLocaleString('zh-CN'));
    setText('face-count', faces.length.toLocaleString('zh-CN'));
    setText('cloud-range', number(min[2]) + '–' + number(max[2]));
    source('cloud-source', d.source);
    draw();
  }

  function inference(d) {
    const { width, height } = d.grid;
    const sliderX = get('probe-x'), sliderY = get('probe-y');
    sliderX.max = width; sliderY.max = height;
    sliderX.value = Math.ceil(width / 2); sliderY.value = Math.ceil(height / 2);
    if (d.images.left) get('infer-input').src = d.images.left;
    else get('input-figure').hidden = true;
    function drawMap() {
      const layer = selected('map-mode');
      get('infer-map').src = d.images[layer];
      const unit = layer === 'depth' ? 'mm' : 'px';
      const [lo, hi] = d[layer + 'Range'];
      setText('map-min', number(lo, 1) + ' ' + unit);
      setText('map-max', number(hi, 1) + ' ' + unit);
      setText('map-caption', layer === 'depth' ? '深度图（mm）' : '视差图（px）');
    }
    function drawPoint() {
      const x = Number(sliderX.value) - 1, y = Number(sliderY.value) - 1;
      const i = y * width + x;
      const cx = (x + .5) / width * d.size[0], cy = (y + .5) / height * d.size[1];
      document.querySelectorAll('.target').forEach((plot) => {
        plot.setAttribute('viewBox', '0 0 ' + d.size.join(' '));
        const attrs = { cx, cy, r: d.size[0] * .022, fill: 'none' };
        plot.replaceChildren(vector('circle', { ...attrs, stroke: '#162526', 'stroke-width': 4 }),
          vector('circle', { ...attrs, stroke: '#fff', 'stroke-width': 2 }),
          vector('circle', { cx, cy, r: d.size[0] * .004, fill: '#fff', stroke: '#162526', 'stroke-width': 1 }));
      });
      setText('x-value', x + 1); setText('y-value', y + 1);
      setText('probe-depth', number(d.grid.depth[i], 1));
      setText('probe-disp', number(d.grid.disparity[i], 2));
    }
    document.querySelectorAll('.probe').forEach((plane) => {
      plane.addEventListener('click', (event) => {
        const box = plane.getBoundingClientRect();
        if (!box.width || !box.height) return;
        sliderX.value = Math.floor((event.clientX - box.left) / box.width * width) + 1;
        sliderY.value = Math.floor((event.clientY - box.top) / box.height * height) + 1;
        drawPoint();
      });
    });
    [sliderX, sliderY].forEach((el) => el.addEventListener('input', drawPoint));
    onChange('map-mode', drawMap);
    setText('model-name', d.model + ' 归档回放');
    setText('infer-size', d.size.join(' × ') + ' px');
    source('infer-source', d.source);
    drawMap();
    drawPoint();
  }

  function boardValidation(board) {
    const passed = board.frames.filter(frame => frame.accepted);
    const frameList = get('board-frame-list');
    const buttons = board.frames.map((frame, i) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = frame.accepted ? 'pass' : 'reject';
      button.textContent = (i + 1) + (frame.accepted ? '' : '×');
      button.setAttribute('aria-label', `第 ${i + 1} 帧，${frame.accepted ? '通过' : '拒绝'}`);
      button.addEventListener('click', () => selectFrame(i));
      button.addEventListener('keydown', event => {
        const last = board.frames.length - 1;
        const indices = {ArrowLeft: Math.max(0, i - 1), ArrowRight: Math.min(last, i + 1), Home: 0, End: last};
        if (!Object.hasOwn(indices, event.key)) return;
        event.preventDefault();
        buttons[indices[event.key]].focus();
        selectFrame(indices[event.key]);
      });
      frameList.append(button);
      return button;
    });
    function selectFrame(index) {
      const f = board.frames[index];
      buttons.forEach((button, i) => {
        button.tabIndex = i === index ? 0 : -1;
        button.setAttribute('aria-pressed', String(i === index));
      });
      setText('board-frame-status', `第 ${index + 1} 帧 · ${f.accepted ? '通过' : '拒绝尺寸输出'}`);
      setText('board-frame-id', f.id);
      if (f.accepted) {
        setText('board-frame-reason', `长 × 宽为 ${number(f.length)} × ${number(f.width)} mm，重投影 RMS 为 ${number(f.rms)} px。`);
      } else {
        const residual = /^joint fit residual RMS ([\d.]+) px, maximum ([\d.]+) px$/.exec(f.reason || '');
        setText('board-frame-reason', residual
          ? `联合重投影 RMS 为 ${residual[1]} px（上限 2 px），单角最大残差为 ${residual[2]} px（上限 4 px）。`
          : f.reason || '此帧未通过质量检查。');
      }
    }
    ['length', 'width'].forEach((key, i) => {
      const values = passed.map(f => f[key]).sort((a,b) => a-b);
      const n = values.length, mid = Math.floor(n / 2);
      const median = n % 2 ? values[mid] : (values[mid-1] + values[mid]) / 2;
      const mae = values.reduce((sum, v) => sum + Math.abs(v - board.truth[i]), 0) / n;
      const dim = i === 0 ? 'l' : 'w';
      setText('board-truth-' + dim, number(board.truth[i]));
      setText('board-med-' + dim, number(median));
      setText('board-mae-' + dim, number(mae));
    });
    setText('board-count', `${passed.length} / ${board.frames.length} 帧通过，${board.frames.length - passed.length} 帧被拒绝。`);
    selectFrame(Math.max(0, board.frames.findIndex(f => !f.accepted)));
  }

  function measurement(d) {
    const measured = d.archive.measured_on_median_image;
    const frames = d.archive.per_frame;
    const fields = { scaled: 'width_if_length_is_280_mm', length: 'length_mm', width: 'width_mm' };
    get('measure-overlay').src = d.overlay;
    const frameSelect = get('measure-frame');
    frames.forEach((frame, i) => frameSelect.add(new Option((i + 1) + ' · '+ frame.frame, frame.frame)));
    setText('measure-size', number(measured.length_mm) + ' × ' + number(measured.width_mm));
    setText('measure-rms', number(measured.edge_fit_rms_undistorted_px));
    setText('scale-note', `采用历史长边参照 280 mm 后，中位图换算宽度为 ${number(measured.width_if_length_is_280_mm)} mm。与历史短边参照 115 mm 相差 ${number(measured.width_if_length_is_280_mm - 115)} mm。`);
    source('measure-source', d.source);
    function drawSeries() {
      const field = fields[get('measure-series').value];
      const values = frames.map((frame) => frame[field]);
      const n = values.length;
      const mean = values.reduce((a,b) => a+b, 0) / n;
      const sd = n > 1 ? Math.sqrt(values.reduce((a,b) => a + (b - mean) ** 2, 0) / (n - 1)) : NaN;
      const limitLow = Math.floor((Math.min(...values) - .01) * 20) / 20;
      const limitHigh = Math.ceil((Math.max(...values) + .01) * 20) / 20;
      const loX = 75, hiX = 588, loY = 113, hiY = 19;
      const points = values.map((v, i) => [
        loX + i / Math.max(1, n - 1) * (hiX - loX),
        loY + (v - limitLow) / (limitHigh - limitLow) * (hiY - loY)
      ]);
      const fragment = document.createDocumentFragment();
      const textAttrs = { 'font-family': 'monospace', 'font-size': 14, fill: '#405652' };
      for (let i = 0; i < 3; i++) {
        const y = loY + (hiY - loY) * i / 2;
        fragment.append(vector('line', { x1: loX - 3, x2: hiX, y1: y, y2: y, stroke: '#c7d1cb', 'stroke-dasharray': '3 4' }),
          vector('text', { ...textAttrs, x: loX - 9, y: y + 5, 'text-anchor': 'end' }, number(limitLow + (limitHigh - limitLow) * i / 2)));
      }
      fragment.append(vector('polyline', { points: points.map((p) => p.join(',')).join(' '), stroke: '#207d6b', fill: 'none', 'stroke-width': 2 }));
      points.forEach(([cx, cy], i) => {
        const active = i === frameSelect.selectedIndex;
        fragment.append(vector('circle', { cx, cy, r: active ? 6 : 4, fill: active ? '#c26222' : '#176e5a' }),
          vector('text', { ...textAttrs, x: cx, y: 140, 'text-anchor': 'middle' }, String(i + 1)));
      });
      get('frame-chart').replaceChildren(fragment);
      setText('measure-sd', number(sd));
      setText('frame-result', number(values[frameSelect.selectedIndex], 3) + ' mm');
    }
    frameSelect.addEventListener('change', drawSeries);
    get('measure-series').addEventListener('change', drawSeries);
    if (d.validation) {
      const v = d.validation;
      get('validation-overlay').src = v.overlay;
      ['l', 'w'].forEach((dim, i) => {
        setText('valid-truth-' + dim, number(v.truth[i]));
        setText('valid-est-' + dim, number(v.estimate[i]));
        setText('valid-err-' + dim, number(v.estimate[i] - v.truth[i]));
      });
      setText('valid-frames', `通过质量检查的帧数：${v.accepted} / ${v.total}。`);
    }
    if (d.board) boardValidation(d.board);
    if (d.board || d.validation) {
      const modes = radios('validation-mode');
      modes.find(r => r.value === 'board').disabled = !d.board;
      modes.find(r => r.value === 'synthetic').disabled = !d.validation;
      modes.find(r => r.value === (d.board ? 'board' : 'synthetic')).checked = true;
      function showValidation() {
        const board = selected('validation-mode') === 'board';
        get('board-check').hidden = !board;
        get('synthetic-check').hidden = board;
      }
      onChange('validation-mode', showValidation);
      showValidation();
      get('validation').hidden = false;
    }
    drawSeries();
  }

  const tabs = [...document.querySelectorAll('[role=tab]')];
  const stages = { calibration, cloud, inference, measurement };
  const ready = new Set();
  function show(id, updateHash = true) {
    const active = tabs.find((tab) => tab.getAttribute('aria-controls') === id) || tabs[0];
    id = active.getAttribute('aria-controls');
    tabs.forEach((tab) => {
      const current = tab === active;
      tab.setAttribute('aria-selected', String(current));
      tab.tabIndex = current ? 0 : -1;
      get(tab.getAttribute('aria-controls')).hidden = !current;
    });
    if (!ready.has(id)) {
      try {
        stages[id](window.STEREO_DEMO[id]);
        ready.add(id);
      } catch (error) {
        console.error(id, error);
        get('data-error').hidden = false;
        return;
      }
    }
    get('data-error').hidden = true;
    if (updateHash && location.hash !== '#' + id) {
      try { history.pushState(null, '', '#' + id); } catch { /* Local viewers may restrict history. */ }
    }
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => show(tab.getAttribute('aria-controls')));
    tab.addEventListener('keydown', (event) => {
      const offsets = { ArrowLeft: (i + tabs.length - 1) % tabs.length, ArrowRight: (i + 1) % tabs.length, Home: 0, End: tabs.length - 1 };
      if (!(event.key in offsets)) return;
      event.preventDefault();
      const target = tabs[offsets[event.key]];
      target.focus();
      show(target.getAttribute('aria-controls'));
    });
  });
  window.addEventListener('popstate', () => show(location.hash.slice(1), false));
  window.addEventListener('hashchange', () => show(location.hash.slice(1), false));
  show(location.hash.slice(1), false);
})();
