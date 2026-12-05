'use strict';

(() => {
  const get = (id) => document.getElementById(id);
  const setText = (id, value) => { get(id).textContent = value; };
  const number = (value, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : '无数据';
  const radios = (name) => [...document.querySelectorAll(`input[name="${name}"]`)];
  const selected = (name) => radios(name).find((input) => input.checked).value;
  let stageBindings;
  const listen = (el, event, callback) => el.addEventListener(event, callback, { signal: stageBindings?.signal });
  const onChange = (name, callback) => radios(name).forEach((input) => listen(input, 'change', callback));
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
      const rectified = d.rectified && selected('calib-mode') === 'rectified';
      const images = rectified ? d.rectified : d.raw;
      const pair = (rectified ? d.after : d.before)[corner.selectedIndex];
      ['left', 'right'].forEach((side, index) => {
        const img = get('cal-' + side);
        if (img.getAttribute('src') !== images[index]) img.src = images[index];
        const overlay = get('cal-mark-' + side);
        overlay.setAttribute('viewBox', `0 0 ${w} ${h}`);
        if (!pair) {
          overlay.replaceChildren();
          return;
        }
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
      setText('cal-vertical', pair ? number(Math.abs(pair[1] - pair[3])) : '—');
      setText('corner-coordinate', pair ? `左 y ${number(pair[1], 1)} · 右 y ${number(pair[3], 1)} px` : '当前图像无公共角点');
    }
    const lastCorner = corner.value;
    corner.replaceChildren(...d.ids.map((id) => new Option(String(id), String(id))));
    if (d.ids.includes(Number(lastCorner)) && lastCorner !== '') corner.value = lastCorner;
    corner.disabled = !d.ids.length;
    radios('calib-mode').find(r => r.value === 'rectified').disabled = !d.rectified;
    if (!d.rectified) radios('calib-mode').find(r => r.value === 'raw').checked = true;
    listen(corner, 'change', draw);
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
    const canvas = get('cloud-canvas');
    const context = liveMode ? canvas.getContext('2d') : null;
    canvas.hidden = !context;
    svg.toggleAttribute('hidden', Boolean(context));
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
      const g = context ? null : document.createDocumentFragment();
      if (context) context.clearRect(0, 0, canvas.width, canvas.height);
      if (selected('cloud-mode') === 'faces' && faces.length) {
        const depth = ([a, b, c]) => projected[a][2] + projected[b][2] + projected[c][2];
        [...faces].sort((a, b) => depth(b) - depth(a)).forEach((face) => {
          const faceColor = texture ? textureColors[face[0]] : color(face.reduce((sum, i) => sum + points[i][2], 0) / 3);
          if (context) {
            context.beginPath();
            context.moveTo(...screen[face[0]]);
            context.lineTo(...screen[face[1]]);
            context.lineTo(...screen[face[2]]);
            context.closePath();
            context.fillStyle = faceColor;
            context.fill();
          } else {
            const coords = face.map((i) => screen[i].map(fixed).join(',')).join(' ');
            g.append(vector('polygon', {points: coords, fill: faceColor, stroke: '#1e4a4c', 'stroke-width': .4}));
          }
        });
      } else if (context) {
        screen.forEach(([x, y], i) => {
          context.fillStyle = colors[i];
          context.fillRect(x - 1.3, y - 1.3, 2.6, 2.6);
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
      if (g) svg.replaceChildren(g);
      get('cloud-key').hidden = texture;
      setText('cloud-style-note', texture ? '颜色取自校正左图。每个视角都按相同纵横比缩放至窗口。' : '颜色表示点在原相机坐标系中的深度 Z（米）。每个视角都按相同纵横比缩放至窗口。');
      setText('azimuth-value', yaw + '°');
      setText('elevation-value', pitch + '°');
    }
    radios('cloud-mode').find((r) => r.value === 'faces').disabled = !faces.length;
    get('cloud-download').hidden = !d.meshUrl;
    if (d.meshUrl) get('cloud-download').href = d.meshUrl;
    listen(get('front'), 'click', () => {
      get('azimuth').value = 0; get('elevation').value = 0; draw();
    });
    for (const id of ['azimuth', 'elevation']) listen(get(id), 'input', draw);
    onChange('cloud-mode', draw);
    listen(get('cloud-color'), 'change', draw);
    setText('cloud-count', points.length.toLocaleString('zh-CN'));
    setText('face-count', faces.length.toLocaleString('zh-CN'));
    setText('cloud-range', number(min[2]) + '–' + number(max[2]));
    source('cloud-source', d.source);
    draw();
  }

  function inference(d) {
    const { width, height } = d.grid;
    const sliderX = get('probe-x'), sliderY = get('probe-y');
    if (Number(sliderX.max) !== width) { sliderX.max = width; sliderX.value = Math.ceil(width / 2); }
    if (Number(sliderY.max) !== height) { sliderY.max = height; sliderY.value = Math.ceil(height / 2); }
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
      listen(plane, 'click', (event) => {
        const box = plane.getBoundingClientRect();
        if (!box.width || !box.height) return;
        sliderX.value = Math.floor((event.clientX - box.left) / box.width * width) + 1;
        sliderY.value = Math.floor((event.clientY - box.top) / box.height * height) + 1;
        drawPoint();
      });
    });
    [sliderX, sliderY].forEach((el) => listen(el, 'input', drawPoint));
    onChange('map-mode', drawMap);
    setText('model-name', liveMode ? d.model : d.model + ' 归档回放');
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

  function liveMeasurement(d, previews) {
    const overlay = get('measure-overlay');
    overlay.closest('figure').hidden = Boolean(d.tracking);
    get('tracker-view').hidden = !d.tracking;
    get('tracker-status').hidden = !d.tracking;
    setText('measure-visual-title', d.tracking ? 'YOLO 双目目标追踪' : '双目边缘拟合');
    if (d.tracking) {
      const track = d.tracking;
      const [width, height] = track.size;
      setText('track-id', track.id ? `${track.label} · #${track.id}` : track.label);
      const sourceName = {flow: '光流跟踪', yolo: 'YOLO 检测', yolo_stereo: 'YOLO 双目复核'}[track.source];
      const detectorSize = track.source !== 'flow' && track.detectorSize ? ` ${track.detectorSize.join('×')}` : '';
      setText('track-frame', `#${d.seq} · ${sourceName}${detectorSize} · ${d.timeMs} ms`);
      const states = {tracking: d.accepted ? '测量通过' : d.sizeJump ? '尺寸偏离本组' :
        d.pendingFusion ? '已追踪 · 等待深度' : '已追踪 · 尺寸未通过',
        waiting_calibration: '等待标定', waiting_target: '寻找目标', unpaired: '配对未通过',
        ambiguous: '候选有歧义', appearance_mismatch: '两目外观不一致',
        identity_mismatch: '目标身份待确认', lost: '目标暂时丢失'};
      setText('track-state', states[track.state]);
      source('track-appearance', Number.isFinite(track.appearance) ? `纹理一致性 ${number(track.appearance)}` : '');
      get('tracker-status').dataset.state = d.accepted ? 'accepted' : track.state;
      ['left', 'right'].forEach((side, index) => {
        const image = get(`track-${side}-image`);
        const svg = get(`track-${side}-boxes`);
        if (image === previews[index]) return;
        previews[index].id = image.id;
        previews[index].alt = image.alt;
        previews[index].dataset.frame = String(d.seq);
        image.replaceWith(previews[index]);
        svg.dataset.frame = String(d.seq);
        svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
        const selectedBox = track.boxes[index].find(box => box.tracked);
        const previous = track.source === 'flow' ? ' · 上次检测' : '';
        setText(`track-${side}-conf`, selectedBox ? `#${track.id} · ${Math.round(100 * selectedBox.confidence)}%${previous}` :
          `${track.boxes[index].length} 个候选`);
        const marks = track.boxes[index].map(box => {
          const [x1, y1, x2, y2] = box.xyxy;
          const attrs = {x:x1, y:y1, width:x2-x1, height:y2-y1, fill:'none',
            class:box.tracked ? 'tracked-box' : 'candidate-box', 'vector-effect':'non-scaling-stroke'};
          return vector('rect', attrs);
        });
        if (track.outline) {
          const {projected, observed, accepted} = track.outline;
          marks.push(vector('polygon', {points: projected[index].map(p => p.join(',')).join(' '),
            class: accepted ? 'verified-outline' : 'rejected-outline', 'vector-effect': 'non-scaling-stroke'}));
          marks.push(...observed[index].map(([cx, cy]) => vector('circle', {cx, cy, r: 3, class: 'tracked-corner'})));
        }
        svg.replaceChildren(...marks);
      });
    } else {
      overlay.loading = 'eager';
      if (overlay.getAttribute('src') !== d.overlay) overlay.src = d.overlay;
    }
    setText('measure-size', d.accepted ? number(d.length) + ' × ' + number(d.width) : '—');
    setText('measure-size-label', d.neural ? '深度融合长 × 宽' : '直接拟合的长 × 宽');
    const depthInput = d.modelWindow ? `目标窗口 ${d.modelWindow.join(' × ')} px` :
      d.fullFrameRetry ? '全幅复核' : '全幅输入';
    const depthFrame = d.staticDepth ? '静止目标 · 复用已验证深度' :
      d.modelSequence < d.seq ? '最近通过复核' : '当前帧';
    source('measure-depth-check', d.neural && d.accepted ?
      `${depthFrame} · 模型帧 #${d.modelSequence} · ${depthInput} · ${d.modelTimeMs} ms · ${d.depthSamples} 点 · 最低分区覆盖 ${Math.round(100 * d.worstCoverage)}% · 平面离散 ${number(d.depthScatter)} mm` :
      d.fullFramePending ? '下一次 LAS2-S 将用全幅画面复核。' :
      d.pendingFusion ? '等待下一次 LAS2-S 深度复核。' : '');
    setText('measure-rms', number(d.rms));
    get('measure-uncertainty').hidden = !d.sigma;
    setText('measure-sigma', d.sigma ? d.sigma.map(value => number(value)).join(' / ') : '—');
    const precise = d.precise;
    setText('precise-size', precise ? number(precise.length) + ' × ' + number(precise.width) : '—');
    setText('precise-count', precise ?
      `多帧估计使用 ${precise.frames} 对图${precise.excluded ? `，排除 ${precise.excluded} 对离群观测` : ''}。` :
      d.sizeJump ? '本帧未纳入多帧估计。' : `已采集 ${d.preciseCount} 对通过帧，需要至少 3 对一致观测。`);
    const series = get('measure-series');
    const chart = get('frame-chart');
    const samples = d.frames.filter(f => f.accepted);
    const references = [get('reference-length'), get('reference-width')];
    function drawError() {
      const [length, width] = references.map(input => input.valueAsNumber);
      const signed = value => (value >= 0 ? '+' : '−') + number(Math.abs(value));
      const result = precise || (d.accepted ? d : null);
      setText('reference-error', result && length > 0 && width > 0 ?
        `${precise ? '多帧联合' : '当前帧'}偏差 ${signed(result.length - length)} / ${signed(result.width - width)} mm` :
        '填写参照尺寸以比较长宽偏差。');
    }
    references.forEach((input, index) => {
      const value = d.reference ? String(d.reference[index]) : '';
      input.placeholder = value;
      if (!input.dataset.edited && input.value !== value) input.value = value;
      listen(input, 'input', () => { input.dataset.edited = 'true'; drawError(); });
    });
    drawError();
    function draw() {
      const key = series.value;
      const ys = samples.map(f => f[key]);
      const mean = ys.reduce((a, b) => a + b, 0) / ys.length;
      setText('measure-sd', ys.length > 1 ?
        number(Math.sqrt(ys.reduce((sum, n) => sum + (n - mean) ** 2, 0) / (ys.length - 1))) : '—');
      const nodes = [];
      if (ys.length) {
        const min = Math.min(...ys), max = Math.max(...ys);
        const x = i => 50 + 550 * i / Math.max(1, d.frames.length - 1);
        const y = f => 110 - 90 * (f[key] - min) / Math.max(.01, max - min);
        nodes.push(vector('text', { x: 4, y: 18, class: 'axis-label' }, number(max)),
                   vector('text', { x: 4, y: 114, class: 'axis-label' }, number(min)));
        d.frames.forEach((frame, i) => {
          if (frame.accepted) {
            nodes.push(vector('circle', { cx: x(i), cy: y(frame), r: 4, fill: '#176257' }));
            if (d.frames[i - 1]?.accepted) {
              nodes.push(vector('line', { x1: x(i - 1), y1: y(d.frames[i - 1]), x2: x(i), y2: y(frame), stroke: '#176257' }));
            }
          } else {
            nodes.push(vector('text', { x: x(i) - 4, y: 142, fill: '#91511d' }, '×'));
          }
        });
      } else {
        nodes.push(vector('text', { x: 30, y: 80, class: 'axis-label' }, '目前没有通过质量筛选的尺寸读数'));
      }
      chart.replaceChildren(...nodes);
    }
    listen(series, 'change', draw);
    draw();
    const edges = d.edgeSamples ? ` · 本帧用 ${d.edgeSamples} 个边缘采样点` : '';
    source('measure-source', `${d.method}${edges} · 最近 ${d.frames.length} 帧中 ${samples.length} 帧通过`);
    source('live-measure-quality', d.reason ? '拒绝原因 · ' + d.reason : '');
  }

  const liveMode = location.protocol !== 'file:' && new URLSearchParams(location.search).get('live') === '1';
  let liveFrame, modelFrame, modelError, modelEnabled, trackFrame, trackError, trackingEnabled, neuralMeasurement,
    paused = false, currentStage;
  let newestTrackFrame, attemptedPreview, decodingPreviews = false, trackingGeneration = 0;
  const tabs = [...document.querySelectorAll('[role=tab]')];

  async function decodeTrackingPreview() {
    const candidate = newestTrackFrame;
    if (decodingPreviews || !candidate || candidate === attemptedPreview ||
        currentStage !== 'measurement' || candidate.revision !== liveFrame?.revision) return;
    attemptedPreview = candidate;
    decodingPreviews = true;
    const generation = trackingGeneration;
    const previews = candidate.measurement.tracking.images.map(url => {
      const img = new Image();
      img.src = url;
      return img;
    });
    const timer = setTimeout(() => previews.forEach(img => img.removeAttribute('src')), 2000);
    try {
      await Promise.all(previews.map(img => img.decode()));
      if (generation !== trackingGeneration || candidate.revision !== liveFrame?.revision) return;
      trackFrame = {...candidate, previews};
      if (currentStage === 'measurement') drawLive();
    } catch {
      previews.forEach(img => img.removeAttribute('src'));
      if (!trackFrame && generation === trackingGeneration) {
        trackError = '预览图像暂未就绪，等待后续帧。';
        if (currentStage === 'measurement') drawLive();
      }
    } finally {
      clearTimeout(timer);
      decodingPreviews = false;
      if (newestTrackFrame !== candidate) decodeTrackingPreview();
    }
  }

  function neuralStage() {
    return modelEnabled && (currentStage === 'inference' ||
      (currentStage === 'cloud' && selected('cloud-source-mode') === 'neural'));
  }
  function drawLive() {
    stageBindings?.abort();
    stageBindings = new AbortController();
    const section = get(currentStage);
    const error = section.querySelector('.live-stage-message');
    const neural = neuralStage();
    const tracking = trackingEnabled && currentStage === 'measurement';
    if (tracking) decodeTrackingPreview();
    const hasRectification = liveFrame?.calibrated;
    const matchingModel = hasRectification && modelFrame?.revision === liveFrame.revision;
    const data = tracking ? (liveFrame && trackFrame?.revision === liveFrame.revision ? trackFrame.measurement : null) :
      neural ? (matchingModel ? modelFrame[currentStage] : null) : liveFrame?.stages[currentStage];
    const available = data && (currentStage !== 'cloud' || data.points.length);
    section.classList.toggle('stage-unavailable', !available);
    error.hidden = Boolean(available);
    error.textContent = (tracking ? trackError ?? '等待 YOLO 检测与追踪结果…' :
      neural ? (!hasRectification && liveFrame ? '需要与当前输入分辨率匹配的双目标定。' : modelError) ??
      '等待当前标定下的 LAS2-S 输出…' : liveFrame?.errors[currentStage]) ??
      (data ? '当前帧没有有效的米制三维点。' : '等待后台处理下一对图像…');
    if (available) {
      let payload = neural && currentStage === 'inference' ?
        {...data, source: `模型帧 #${modelFrame.sequence} · ${modelFrame.id} · ${data.source}`} : data;
      const fresh = tracking ? newestTrackFrame?.measurement : null;
      const agrees = fresh?.accepted && fresh.tracking.id === data.tracking?.id &&
        fresh.tracking.verifiedSince === data.tracking?.verifiedSince;
      if (tracking && neuralMeasurement) {
        const validTrack = data.tracking.state === 'tracking' && data.accepted && agrees;
        const depthAfter = Math.max(data.tracking.depthAfter ?? 0, fresh?.tracking.depthAfter ?? 0);
        const fused = validTrack && matchingModel && modelFrame.fused?.trackId === data.tracking.id &&
          modelFrame.fused.verifiedSince === data.tracking.verifiedSince &&
          modelFrame.sequence >= depthAfter && modelFrame.sequence <= data.seq ? modelFrame.fused : null;
        payload = {...data, ...fused, seq: data.seq, neural: true, method: 'YOLOv8n + LAS2-S 深度融合',
          accepted: Boolean(fused?.accepted), length: fused?.length, width: fused?.width,
          sigma: fused?.sigma, rms: fused?.rms, precise: fused?.precise, frames: fused?.frames ?? [],
          edgeSamples: fused?.edgeSamples, preciseCount: fused?.preciseCount ?? 0,
          modelSequence: fused?.seq, modelTimeMs: modelFrame?.timeMs,
          staticDepth: fused?.seq != null && data.tracking.depthReference === fused.seq,
          depthSamples: fused?.samples, depthScatter: fused?.scatterMm,
          pendingFusion: validTrack && !fused && !modelError,
          reason: (!agrees && fresh?.reason) || data.reason || modelError || fused?.reason};
      } else if (tracking && !agrees) {
        payload = {...data, accepted: false, length: null, width: null, rms: null, sigma: null, precise: null,
          reason: fresh?.reason || data.reason};
      }
      if (currentStage === 'measurement') liveMeasurement(payload, tracking ? trackFrame.previews : null);
      else stages[currentStage](payload);
    }
  }

  function startLive() {
    get('live-controls').hidden = false;
    get('live-calibration').hidden = false;
    get('auto-calibration').hidden = false;
    get('live-reference').hidden = false;
    get('live-precise').hidden = false;
    document.body.classList.add('live-mode');
    setText('inference-lead', '对照当前校正左图与同帧深度输出，选择位置可查看视差与毫米深度。');
    setText('measure-title', '当前帧尺寸与测量质量');
    setText('measure-lead', '逐帧拟合双目观测中的同一三维矩形，记录通过的尺寸和被拒绝的帧。');
    setText('measure-readout-title', '当前尺寸与重复性');
    get('measure-series').replaceChildren(new Option('长边', 'length'), new Option('短边', 'width'));
    get('measure-frame').closest('.controls').hidden = true;
    document.querySelectorAll('main > [role=tabpanel]').forEach(section => {
      const p = document.createElement('p');
      p.className = 'notice live-stage-message';
      section.insertBefore(p, section.querySelector('.layout'));
    });
    let version = -1, lastView, packet, squareInitialized = false;
    radios('cloud-source-mode').forEach(input => input.addEventListener('change', drawLive));
    async function poll() {
      try {
        const view = requestedView();
        const sameView = view === lastView;
        const response = await fetch(`/api/frame?view=${view}&since=${sameView ? version : -1}`,
          { signal: AbortSignal.timeout(2500) });
        if (!response.ok) throw new Error(response.statusText);
        if (response.status !== 204) {
          packet = await response.json();
          version = packet.version;
          lastView = view;
          const changed = liveFrame?.sequence !== packet.frame?.sequence;
          const productChanged = Boolean(liveFrame?.stages[view]) !== Boolean(packet.frame?.stages[view]) ||
            liveFrame?.errors[view] !== packet.frame?.errors[view];
          const revised = liveFrame?.revision !== packet.frame?.revision || modelEnabled !== packet.modelEnabled ||
            trackingEnabled !== packet.trackingEnabled || neuralMeasurement !== packet.neuralMeasurement ||
            liveFrame?.calibrated !== packet.frame?.calibrated;
          liveFrame = packet.frame;
          modelEnabled = packet.modelEnabled;
          trackingEnabled = packet.trackingEnabled;
          neuralMeasurement = packet.neuralMeasurement;
          setText('measure-lead', neuralMeasurement ?
            'YOLO 持续追踪目标，LAS2-S 每 5 秒最多复核一次尺寸。' : trackingEnabled ?
            '追踪左右目中的同一目标，并用原图边缘和双目重投影持续估计长宽。' :
            '逐帧拟合双目观测中的同一三维矩形，记录通过的尺寸和被拒绝的帧。');
          paused = packet.paused;
          setText('live-source', packet.source);
          setText('live-pause', paused ? '继续' : '暂停');
          get('live-cal-download').hidden = !packet.hasCalibration;
          get('live-cloud-source').hidden = !modelEnabled;
          const trackingTab = trackingEnabled && currentStage === 'measurement';
          if (requestedView() === view && (revised || !sameView || productChanged || (changed && !neuralStage() && !trackingTab)
              || (currentStage === 'measurement' && !trackingTab && !liveFrame?.stages.measurement))) drawLive();
          source('live-message', packet.message);
          const auto = packet.autoCalibration;
          const busy = auto.phase === 'collecting' || auto.phase === 'solving';
          if (!squareInitialized) {
            get('auto-square-mm').value = auto.squareMm;
            squareInitialized = true;
          }
          get('auto-start').disabled = busy || paused || !liveFrame;
          get('auto-cancel').hidden = !busy;
          get('auto-square-mm').disabled = busy;
          document.querySelector('[data-live-action="capture"]').disabled = busy || !liveFrame;
          document.querySelector('[data-live-action="solve"]').disabled = busy || packet.sampleCount < 8;
          document.querySelector('[data-live-action="clear"]').disabled = busy;
          get('auto-progress').max = Math.max(auto.collected, auto.required);
          get('auto-progress').value = auto.collected;
          setText('auto-count', `${auto.collected} / ${auto.required} 对`);
          setText('auto-hint', auto.hint || '横跨几格量出总长，再除以格数。把标定板放到双目视野内并缓慢移动。');
          get('auto-quality').hidden = !auto.quality;
          setText('auto-rms', number(auto.quality?.heldout_transfer_rms_px, 3));
          setText('auto-vertical', number(auto.quality?.heldout_vertical_p95_px, 3));
        }
        setText('live-frame', liveFrame ?
          `#${liveFrame.sequence} · ${liveFrame.id} · ${liveFrame.timeMs} ms${paused ? ' · 已暂停' : ''}` :
          '等待有效图像');
        setText('live-samples', `已采集 ${packet?.sampleCount ?? 0} 对 · 至少需要 8 对`);
      } catch {
        version = -1;
        setText('live-frame', '后台连接中断 · 显示最后收到的帧');
      }
      setTimeout(poll, document.hidden ? 350 : 90);
    }
    function pollBackground(path, enabled, visible, apply, getView = () => '') {
      let latestVersion = -1, lastView;
      async function pollOutput() {
        if (enabled() && visible()) {
          try {
            const view = getView();
            const query = view ? `&view=${view}` : '';
            const response = await fetch(`${path}?since=${view === lastView ? latestVersion : -1}${query}`,
              {signal: AbortSignal.timeout(2500)});
            if (!response.ok) throw new Error(response.statusText);
            if (response.status !== 204) {
              const packet = await response.json();
              latestVersion = packet.version;
              lastView = view;
              if (view === getView()) {
                apply(packet.frame, packet.error);
                if (visible()) drawLive();
              }
            }
          } catch {
            latestVersion = -1;
            apply(null, '模型后台连接中断');
            if (visible()) drawLive();
          }
        }
        setTimeout(pollOutput, 100);
      }
      pollOutput();
    }
    async function control(action, extra = {}) {
      try {
        const response = await fetch('/api/control', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action, sequence: liveFrame?.sequence, ...extra })
        });
        if (!response.ok) throw new Error((await response.json()).error);
        if (action === 'solve') source('live-message', '正在求解标定…');
      } catch (error) {
        source('live-message', error.message);
      }
    }
    get('live-pause').addEventListener('click', () => control(paused ? 'resume' : 'pause'));
    get('auto-start').addEventListener('click', () => {
      const square = get('auto-square-mm');
      if (square.reportValidity() && Number.isFinite(square.valueAsNumber)) {
        control('auto_start', { squareMm: square.valueAsNumber });
      }
    });
    get('auto-cancel').addEventListener('click', () => control('auto_cancel'));
    document.querySelectorAll('[data-live-action]').forEach(button => {
      button.addEventListener('click', () => control(button.dataset.liveAction));
    });
    poll();
    function modelView() {
      return neuralMeasurement && currentStage === 'measurement' ? 'fused' : neuralStage() ? currentStage : '';
    }
    pollBackground('/api/model', () => modelEnabled, () => Boolean(modelView()),
      (frame, error) => { modelFrame = frame; modelError = error; }, modelView);
    pollBackground('/api/tracking', () => trackingEnabled, () => currentStage === 'measurement',
      (frame, error) => {
        if (!frame || (newestTrackFrame && frame.revision !== newestTrackFrame.revision)) {
          trackingGeneration++;
          trackFrame = null;
        }
        newestTrackFrame = frame;
        trackError = error;
      }, () => 'preview');
  }

  function requestedView() {
    return neuralStage() || (trackingEnabled && currentStage === 'measurement') ? 'status' : currentStage || 'calibration';
  }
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
    if (liveMode) {
      currentStage = id;
      drawLive();
    } else if (!ready.has(id)) {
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
  if (liveMode) startLive();
  show(location.hash.slice(1), false);
})();
